"""Single-owner Camera + AX630C NPU vision pipeline with strict privacy cleanup."""
from __future__ import annotations

import io
import logging
from pathlib import Path
import threading
import time
from typing import Any

from core.alert_dispatcher import AsyncTTSWorker, _call_tts_speak, is_quiet_now
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.tools import HAToolExecutor
from vision.motion import (
    MemoryKeyframeRing,
    MotionDetector,
    apply_privacy_masks,
    extract_gray_grid,
)
from vision.rules import Detection, RuleTrigger, SpatialRuleEngine, audit_leave_home
from vision.vlm_client import VLMClient, VLMDecision, is_cloud_upload_allowed

logger = logging.getLogger(__name__)

TASK_PRIORITIES: dict[str, int] = {
    "qa": 0,
    "alert_verify": 1,
    "change_digest": 2,
    "periodic_digest": 3,
}
VLM_QUEUE_MAXSIZE = 4


class VisionPipeline:
    """Owns camera.Camera exclusively, drives L1->L2->L3 loop, and frees AX_POOL on privacy."""

    def __init__(
        self,
        cfg: dict[str, Any],
        rule_engine: SpatialRuleEngine,
        vlm_client: VLMClient,
        ha_tools: HAToolExecutor,
        tts_router: Any,
        state_store: StateStore,
        event_bus: EventBus,
        event_store: Any = None,
        alert_dispatcher: Any = None,
        scene_trigger: Any = None,
        *,
        async_tts: bool = True,
        tts_queue_maxsize: int = 4,
    ) -> None:
        self.cfg = cfg
        self.rules = rule_engine
        self.vlm = vlm_client
        self.tools = ha_tools
        self.tts = tts_router
        self.store = state_store
        self.bus = event_bus
        self.event_store = event_store
        self.dispatcher = alert_dispatcher
        self.scene_trigger = scene_trigger

        v_cfg = cfg.get("vision", {})
        self.idle_fps = max(1, int(v_cfg.get("idle_fps", 2)))
        self.active_fps = max(1, int(v_cfg.get("active_fps", 10)))
        self.preview_size = tuple(v_cfg.get("preview_size", [320, 240]))
        self.model_candidates = list(v_cfg.get("model_candidates", []))
        self.conf_threshold = float(v_cfg.get("confidence_threshold", 0.45))

        motion_cfg = v_cfg.get("motion", {}) if isinstance(v_cfg, dict) else {}
        grid = motion_cfg.get("grid_size", [32, 24])
        grid_size = (int(grid[0]), int(grid[1])) if isinstance(grid, (list, tuple)) and len(grid) == 2 else (32, 24)
        self.motion_enabled = bool(motion_cfg.get("enabled", True))
        self.motion = MotionDetector(
            grid_size=grid_size,
            sensitivity=float(motion_cfg.get("sensitivity", 0.08)),
            settle_delay_s=float(motion_cfg.get("settle_delay_s", 1.5)),
        )

        ring_cfg = v_cfg.get("frame_ring", {}) if isinstance(v_cfg, dict) else {}
        self.frame_max_width = max(16, int(ring_cfg.get("max_width", 512)))
        self.frame_jpeg_quality = max(1, min(95, int(ring_cfg.get("jpeg_quality", 70))))
        self.frame_ring = MemoryKeyframeRing(
            max_frames=int(ring_cfg.get("max_frames", 3)),
            max_total_bytes=int(ring_cfg.get("max_total_bytes", 153600)),
            ttl_s=float(ring_cfg.get("ttl_s", 60.0)),
        )
        privacy_cfg = v_cfg.get("privacy", {}) if isinstance(v_cfg, dict) else {}
        self.privacy_masks: list[list[float]] = [
            list(m) for m in privacy_cfg.get("privacy_masks", []) if isinstance(m, (list, tuple)) and len(m) == 4
        ]

        self._cam_lock = threading.Lock()
        self._privacy_lock = threading.Lock()
        self._privacy_epoch = 0
        self._last_privacy_mode = bool(
            self.store.is_privacy_mode()
            if hasattr(self.store, "is_privacy_mode")
            else self.store.snapshot().get("privacy_mode", False)
        )
        self._cam = None
        self._detector = None
        self._detector_mode = "init"  # npu | motion | unavailable
        self._latest_frame = None
        self._prev_motion_gray = None
        self._fps = 0.0
        self._last_frame_ts = 0.0
        self._last_ring_push_ts = 0.0
        self._last_eval_mono: float | None = None

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._vlm_tasks: list[dict[str, Any]] = []
        self._vlm_queue_capacity = VLM_QUEUE_MAXSIZE
        self._vlm_queue_lock = threading.Lock()
        self._vlm_queue_cond = threading.Condition(self._vlm_queue_lock)
        self._vlm_worker_lock = threading.Lock()
        self._vlm_worker: threading.Thread | None = None
        self._worker_stop = threading.Event()
        self._vlm_seq = 0
        self._vlm_seq_lock = threading.Lock()
        self._dedup_lock = threading.Lock()
        self._inflight_keys: set[str] = set()
        self._vlm_dropped_count = 0
        self._vlm_evicted_count = 0
        self.async_tts = bool(async_tts)
        self._tts_worker = AsyncTTSWorker(
            lambda: self.tts,
            maxsize=tts_queue_maxsize,
            name="pinea-vision-tts",
        )
        self._summary_lock = threading.Lock()
        self._last_summary_rule_id = ""
        self._summary_version = 0

        self.bus.subscribe("device.privacy_changed", self._on_privacy_event)
        self.bus.subscribe("scene.triggered", self._on_scene_triggered)
        add_privacy_listener = getattr(self.store, "add_privacy_listener", None)
        if callable(add_privacy_listener):
            add_privacy_listener(self._on_privacy_mode_changed)

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload FPS targets, detection threshold, motion, ring, and privacy masks."""
        self.cfg = cfg
        v_cfg = cfg.get("vision", {})
        self.idle_fps = max(1, int(v_cfg.get("idle_fps", 2)))
        self.active_fps = max(1, int(v_cfg.get("active_fps", 10)))
        self.conf_threshold = float(v_cfg.get("confidence_threshold", 0.45))
        self.model_candidates = list(v_cfg.get("model_candidates", []))

        motion_cfg = v_cfg.get("motion", {}) if isinstance(v_cfg, dict) else {}
        grid = motion_cfg.get("grid_size", [32, 24])
        grid_size = (int(grid[0]), int(grid[1])) if isinstance(grid, (list, tuple)) and len(grid) == 2 else (32, 24)
        self.motion_enabled = bool(motion_cfg.get("enabled", True))
        self.motion = MotionDetector(
            grid_size=grid_size,
            sensitivity=float(motion_cfg.get("sensitivity", 0.08)),
            settle_delay_s=float(motion_cfg.get("settle_delay_s", 1.5)),
        )

        ring_cfg = v_cfg.get("frame_ring", {}) if isinstance(v_cfg, dict) else {}
        self.frame_max_width = max(16, int(ring_cfg.get("max_width", 512)))
        self.frame_jpeg_quality = max(1, min(95, int(ring_cfg.get("jpeg_quality", 70))))
        self.frame_ring.apply_config(
            max_frames=int(ring_cfg.get("max_frames", 3)),
            max_total_bytes=int(ring_cfg.get("max_total_bytes", 153600)),
            ttl_s=float(ring_cfg.get("ttl_s", 60.0)),
        )

        privacy_cfg = v_cfg.get("privacy", {}) if isinstance(v_cfg, dict) else {}
        self.privacy_masks = [
            list(m) for m in privacy_cfg.get("privacy_masks", []) if isinstance(m, (list, tuple)) and len(m) == 4
        ]

    def _privacy_transition(self, privacy_mode: bool) -> int:
        with self._privacy_lock:
            mode = bool(privacy_mode)
            if mode != self._last_privacy_mode:
                self._privacy_epoch += 1
                self._last_privacy_mode = mode
            return self._privacy_epoch

    def _bump_privacy_epoch(self, privacy_mode: bool | None = None) -> int:
        with self._privacy_lock:
            self._privacy_epoch += 1
            if privacy_mode is not None:
                self._last_privacy_mode = bool(privacy_mode)
            return self._privacy_epoch

    def _current_privacy_epoch(self) -> int:
        with self._privacy_lock:
            return self._privacy_epoch

    def _privacy_state(self) -> tuple[bool, int]:
        priv = (
            bool(self.store.is_privacy_mode())
            if hasattr(self.store, "is_privacy_mode")
            else bool(self.store.snapshot().get("privacy_mode", False))
        )
        epoch = self._privacy_transition(priv)
        return priv, epoch

    def _dispatch_alert(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self.dispatcher.dispatch(*args, async_tts=self.async_tts, **kwargs)
        except TypeError:
            return self.dispatcher.dispatch(*args, **kwargs)

    def _speak_tts(self, text: str, *, priority: str, prompt_id: str = "") -> None:
        if self.tts is None or not text:
            return
        if self.async_tts:
            self._tts_worker.enqueue(text, priority=priority, prompt_id=prompt_id)
            return
        _call_tts_speak(self.tts, text, priority=priority, prompt_id=prompt_id)

    def wait_tts_idle(self, timeout: float = 5.0) -> bool:
        """Wait for both VisionPipeline fallback TTS and dispatcher async TTS workers."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        local_idle = self._tts_worker.wait_idle(timeout=max(0.0, deadline - time.monotonic()))
        disp_idle = True
        disp_wait = getattr(self.dispatcher, "wait_tts_idle", None)
        if callable(disp_wait):
            disp_idle = bool(disp_wait(timeout=max(0.0, deadline - time.monotonic())))
        return bool(local_idle and disp_idle)

    def _set_last_summary_owner(self, rule_id: str) -> int:
        with self._summary_lock:
            self._last_summary_rule_id = str(rule_id or "").strip()
            self._summary_version += 1
            return self._summary_version

    def _update_vision_summary(self, rule_id: str, **updates: Any) -> int:
        """Atomically record summary owner, version, and StateStore vision summary fields."""
        with self._summary_lock:
            self._last_summary_rule_id = str(rule_id or "").strip()
            self._summary_version += 1
            version = self._summary_version
            self.store.update_vision(**updates)
            return version

    def clear_stale_warning_summary(
        self,
        *,
        reason: str = "",
        expected_version: int | None = None,
    ) -> bool:
        """Clear stale auto_leave_warning text atomically without clobbering newer summaries."""
        with self._summary_lock:
            if expected_version is not None and self._summary_version != expected_version:
                return False
            should_clear = False
            if self._last_summary_rule_id == "auto_leave_warning":
                should_clear = True
            elif self._last_summary_rule_id == "":
                try:
                    cur = str(
                        self.store.get_vision_field("last_summary", "")
                        if hasattr(self.store, "get_vision_field")
                        else (self.store.snapshot().get("vision_status") or {}).get("last_summary")
                        or ""
                    )
                except Exception:
                    cur = ""
                if "将自动切换离家模式" in cur or "即将自动离家" in cur:
                    should_clear = True
            if not should_clear:
                return False
            self._last_summary_rule_id = ""
            self._summary_version += 1
            self.store.update_vision(last_summary="")
        logger.debug("Cleared stale auto_leave_warning summary (reason=%s)", reason or "reset")
        return True

    def _on_privacy_mode_changed(self, enabled: bool) -> None:
        self._bump_privacy_epoch(bool(enabled))
        self.clear_stale_warning_summary(reason="privacy_mode")
        if enabled:
            # Immediately release all in-memory camera frames before closing camera.
            self.frame_ring.clear()
            self.close_camera()
        else:
            now_mono = time.monotonic()
            if hasattr(self.rules, "on_privacy_resumed"):
                self.rules.on_privacy_resumed(now=now_mono)
            self._last_eval_mono = now_mono

    def _on_privacy_event(self, event: Any) -> None:
        self._on_privacy_mode_changed(bool(event.payload.get("enabled")))

    def _on_scene_triggered(self, event: Any) -> None:
        payload = event.payload if isinstance(event.payload, dict) else {}
        scene_id = payload.get("scene_id")
        if scene_id == "scene.leave_home":
            source = str(payload.get("source") or "").strip().lower()
            handled_turn_off = {
                str(act.get("entity_id") or "").strip()
                for act in (payload.get("actions") or [])
                if isinstance(act, dict)
                and bool(act.get("ok"))
                and str(act.get("service") or "").strip().lower() == "turn_off"
                and str(act.get("entity_id") or "").strip()
            }
            self.run_leave_audit(
                exclude_entities=handled_turn_off,
                silent=(source == "vision:auto_leave"),
            )

    def _current_arming_mode(self) -> str:
        try:
            vis = self.store.snapshot().get("vision_status", {})
            mode = str(vis.get("arming_mode", "")).strip().lower()
            if mode in ("home", "away", "night"):
                return mode
        except Exception:
            pass
        monitor = self.cfg.get("vision", {}).get("monitor", {})
        mode = str(monitor.get("arming_mode", "home") or "home").strip().lower()
        return mode if mode in ("home", "away", "night") else "home"

    def run_leave_audit(
        self,
        *,
        exclude_entities: set[str] | None = None,
        silent: bool = False,
    ) -> list[dict[str, str]]:
        """Check configured lights/windows when leaving home."""
        forgotten = audit_leave_home(self.store.snapshot_entities(), self.cfg)
        if exclude_entities:
            forgotten = [
                item for item in forgotten if item.get("entity_id") not in exclude_entities
            ]
        if not forgotten:
            return []
        names = "、".join(item["name"] for item in forgotten[:4])
        msg = f"离家巡检发现尚未关闭：{names}"
        self._update_vision_summary("leave_audit", last_summary=msg, last_event_ts=time.time())
        dispatch_speech = "" if silent else msg
        if self.dispatcher is not None:
            self._dispatch_alert(
                "leave_audit",
                "leave_audit",
                "warning",
                "离家防呆提醒",
                msg,
                speech=dispatch_speech,
                prompt_id="leave_audit",
                arming_mode=self._current_arming_mode(),
            )
        else:
            self.store.push_alert("离家防呆提醒", msg, severity="warning", source="vision")
            if dispatch_speech and self.tts is not None:
                self._speak_tts(dispatch_speech, priority="alert", prompt_id="leave_audit")
        return forgotten

    # ---------------- Camera Lifecycle (AX_POOL Safe) ----------------
    @staticmethod
    def _load_detector_model(nn_mod: Any, model_path: str) -> Any:
        name = Path(model_path).name.lower()
        if "yolo11" in name and hasattr(nn_mod, "YOLO11"):
            return nn_mod.YOLO11(model=model_path)
        if "yolo26" in name and hasattr(nn_mod, "YOLO26"):
            return nn_mod.YOLO26(model=model_path)
        if "yolov8" in name and hasattr(nn_mod, "YOLOv8"):
            return nn_mod.YOLOv8(model=model_path)
        if "yolov5" in name and hasattr(nn_mod, "YOLOv5"):
            return nn_mod.YOLOv5(model=model_path)
        if hasattr(nn_mod, "YOLO11"):
            return nn_mod.YOLO11(model=model_path)
        return nn_mod.YOLOv8(model=model_path)

    def _ensure_detector(self) -> None:
        if self._detector is not None or self._detector_mode != "init":
            return
        try:
            from maix import nn  # type: ignore

            for path in self.model_candidates:
                if Path(path).exists():
                    self._detector = self._load_detector_model(nn, path)
                    self._detector_mode = "npu"
                    logger.info("Loaded NPU detector model: %s", path)
                    return
        except Exception as exc:
            logger.info("NPU detector unavailable (%s); using motion fallback", exc)

        self._detector = None
        self._detector_mode = "motion"

    def _open_camera(self) -> bool:
        with self._cam_lock:
            if self._cam is not None:
                return True
            try:
                from maix import camera  # type: ignore

                self._ensure_detector()
                if self._detector is not None:
                    w = int(self._detector.input_width())
                    h = int(self._detector.input_height())
                    fmt = self._detector.input_format()
                    self._cam = camera.Camera(w, h, fmt)
                else:
                    w, h = int(self.preview_size[0]), int(self.preview_size[1])
                    self._cam = camera.Camera(w, h)
                self._last_frame_ts = time.time()
                self.store.update_vision(active=True, mode=self._detector_mode)
                return True
            except Exception as exc:
                self._cam = None
                self._detector_mode = "unavailable"
                self._update_vision_summary(
                    "",
                    active=False,
                    mode="error",
                    last_summary=f"相机不可用: {exc}",
                )
                return False

    def close_camera(self) -> None:
        with self._cam_lock:
            if self._cam is not None:
                try:
                    self._cam.close()
                except Exception:
                    pass
                self._cam = None
            self._latest_frame = None
            self._prev_motion_gray = None
            self._fps = 0.0
        self.frame_ring.clear()
        self.motion.reset()
        mode = (
            "privacy"
            if (
                self.store.is_privacy_mode()
                if hasattr(self.store, "is_privacy_mode")
                else self.store.snapshot()["privacy_mode"]
            )
            else "idle"
        )
        self.store.update_vision(active=False, mode=mode, fps=0.0, detections=[])

    def get_latest_preview_frame(self) -> Any:
        with self._cam_lock:
            return self._latest_frame

    def _encode_frame_jpeg(
        self,
        frame: Any,
        max_width: int,
        quality: int,
        apply_masks: bool,
    ) -> bytes | None:
        if frame is None:
            return None
        masks = self.privacy_masks if apply_masks else []
        # Pillow path (host tests / preview shim)
        if (
            hasattr(frame, "convert")
            and not callable(getattr(frame, "size", None))
            and hasattr(frame, "mode")
            and hasattr(frame, "save")
        ):
            try:
                img = frame.copy() if hasattr(frame, "copy") else frame
                if getattr(img, "mode", "") != "RGB":
                    img = img.convert("RGB")
                w, h = img.size
                if w > max_width:
                    nh = max(1, int(h * max_width / float(w)))
                    img = img.resize((max_width, nh))
                if masks:
                    apply_privacy_masks(img, masks, strict=True)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality)
                return buf.getvalue()
            except Exception as exc:
                logger.warning("Failed to encode PIL frame JPEG: %s", exc)
                return None

        # maix.image.Image / mock frame path
        try:
            img = frame
            width_val: int | None = None
            height_val: int | None = None
            w_attr = getattr(frame, "width", None)
            h_attr = getattr(frame, "height", None)
            try:
                width_val = int(w_attr() if callable(w_attr) else w_attr)
                height_val = int(h_attr() if callable(h_attr) else h_attr)
            except Exception:
                width_val = None
                height_val = None
            need_resize = width_val is not None and width_val > max_width and hasattr(frame, "resize")
            need_copy_for_mask = bool(masks) and hasattr(frame, "resize")
            if need_resize or need_copy_for_mask:
                if width_val and height_val:
                    if width_val > max_width:
                        tw = max_width
                        th = max(1, int(height_val * max_width / float(width_val)))
                    else:
                        tw, th = width_val, height_val
                    try:
                        img = frame.resize(tw, th)
                    except Exception:
                        img = frame
            if masks:
                apply_privacy_masks(img, masks, strict=True)
            to_jpeg = getattr(img, "to_jpeg", None)
            if not callable(to_jpeg):
                to_bytes = getattr(img, "to_bytes", None)
                if callable(to_bytes):
                    raw = to_bytes()
                    return bytes(raw) if isinstance(raw, (bytes, bytearray)) else None
                return None
            try:
                encoded = to_jpeg(quality=quality)
            except TypeError:
                encoded = to_jpeg(quality)
            if isinstance(encoded, (bytes, bytearray)):
                return bytes(encoded)
            to_bytes = getattr(encoded, "to_bytes", None)
            if callable(to_bytes):
                return bytes(to_bytes())
            return None
        except Exception as exc:
            logger.warning("Failed to encode frame JPEG: %s", exc)
            return None

    def capture_sanitized_jpeg(
        self,
        max_width: int | None = None,
        quality: int | None = None,
        apply_masks: bool = True,
    ) -> bytes | None:
        """Return a resized, privacy-masked in-memory JPEG, or None in privacy mode."""
        priv, start_epoch = self._privacy_state()
        if priv:
            return None
        with self._cam_lock:
            frame = self._latest_frame
            if frame is None and self._cam is not None:
                try:
                    frame = self._cam.read()
                except Exception:
                    return None
        if frame is None:
            return None
        mw = self.frame_max_width if max_width is None else max(16, int(max_width))
        q = self.frame_jpeg_quality if quality is None else max(1, min(95, int(quality)))
        jpeg = self._encode_frame_jpeg(frame, mw, q, apply_masks)
        if not jpeg:
            return None
        # Re-check privacy state and epoch after releasing the camera lock / encoding.
        priv_after, end_epoch = self._privacy_state()
        if priv_after or end_epoch != start_epoch:
            return None
        return jpeg

    def capture_jpeg_bytes(self) -> bytes | None:
        """Backward-compatible sanitized JPEG capture for L2 VLM / voice query."""
        return self.capture_sanitized_jpeg()

    # ---------------- L1 -> L2 -> L3 Execution ----------------
    def _detect_frame(self, frame: Any) -> list[Detection]:
        if self._detector is not None:
            try:
                objs = self._detector.detect(frame, conf_th=self.conf_threshold, iou_th=0.45)
                fw = max(1, frame.width())
                fh = max(1, frame.height())
                out: list[Detection] = []
                for obj in objs:
                    label = self._detector.labels[obj.class_id]
                    out.append(
                        Detection(
                            label=str(label),
                            confidence=float(obj.score),
                            bbox=(
                                float(obj.x) / fw,
                                float(obj.y) / fh,
                                float(obj.x + obj.w) / fw,
                                float(obj.y + obj.h) / fh,
                            ),
                        )
                    )
                return out
            except Exception as exc:
                logger.warning("NPU detection failed: %s", exc)
                return []
        return []

    # ---------------- Bounded Priority VLM Queue ----------------
    def _ensure_worker(self) -> bool:
        with self._vlm_worker_lock:
            if self._worker_stop.is_set():
                return False
            if self._vlm_worker is not None and self._vlm_worker.is_alive():
                return True
            self._vlm_worker = threading.Thread(
                target=self._vlm_worker_loop,
                name="pinea-vlm-worker",
                daemon=True,
            )
            self._vlm_worker.start()
            return True

    def submit_task(
        self,
        task_type: str,
        prompt: str,
        context: dict[str, Any] | None = None,
        *,
        dedup_key: str | None = None,
        arming_mode: str | None = None,
        priority: int | None = None,
        title: str = "",
        fallback_speech: str = "",
        extra: dict[str, Any] | None = None,
    ) -> str:
        """Enqueue an async VLM task; returns queued|duplicate|privacy|queue_full|stopped."""
        task: dict[str, Any] = {
            "task_type": task_type,
            "priority": int(priority if priority is not None else TASK_PRIORITIES.get(task_type, 1)),
            "prompt": prompt,
            "context": dict(context or {}),
            "dedup_key": dedup_key,
            "arming_mode": arming_mode or self._current_arming_mode(),
            "title": title,
            "fallback_speech": fallback_speech,
        }
        if extra:
            task.update(extra)
        return self._submit_vlm_task(task)

    def _enqueue_vlm_task(self, task: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        """Insert task under lock; on overflow evict lowest-priority oldest task if worthwhile."""
        priority = int(task.get("priority", 1))
        with self._vlm_queue_cond:
            if len(self._vlm_tasks) < self._vlm_queue_capacity:
                self._vlm_tasks.append(task)
                self._vlm_queue_cond.notify()
                return "queued", None
            worst_idx = max(
                range(len(self._vlm_tasks)),
                key=lambda i: (
                    int(self._vlm_tasks[i].get("priority", 1)),
                    -int(self._vlm_tasks[i].get("seq", 0)),
                ),
            )
            worst = self._vlm_tasks[worst_idx]
            if priority <= int(worst.get("priority", 1)):
                evicted = self._vlm_tasks.pop(worst_idx)
                self._vlm_tasks.append(task)
                self._vlm_evicted_count += 1
                self._vlm_queue_cond.notify()
                return "queued", evicted
            self._vlm_dropped_count += 1
            return "queue_full", None

    def _pop_vlm_task(self, timeout: float = 0.2) -> dict[str, Any] | None:
        with self._vlm_queue_cond:
            if not self._vlm_tasks and not self._worker_stop.is_set():
                self._vlm_queue_cond.wait(timeout=timeout)
            if self._worker_stop.is_set() or not self._vlm_tasks:
                return None
            best_idx = min(
                range(len(self._vlm_tasks)),
                key=lambda i: (
                    int(self._vlm_tasks[i].get("priority", 1)),
                    int(self._vlm_tasks[i].get("seq", 0)),
                ),
            )
            return self._vlm_tasks.pop(best_idx)

    def _submit_vlm_task(self, task: dict[str, Any]) -> str:
        priv, epoch = self._privacy_state()
        if priv:
            return "privacy"
        if task.get("privacy_epoch") is None:
            task["privacy_epoch"] = epoch
        key = task.get("dedup_key")
        if key:
            with self._dedup_lock:
                if key in self._inflight_keys:
                    return "duplicate"
                self._inflight_keys.add(key)
        with self._vlm_seq_lock:
            self._vlm_seq += 1
            seq = self._vlm_seq
        priority = int(task.get("priority", TASK_PRIORITIES.get(str(task.get("task_type", "")), 1)))
        task["priority"] = priority
        task["seq"] = seq
        if not self._ensure_worker():
            if key:
                with self._dedup_lock:
                    self._inflight_keys.discard(key)
            return "stopped"
        status, evicted = self._enqueue_vlm_task(task)
        if status == "queue_full":
            if key:
                with self._dedup_lock:
                    self._inflight_keys.discard(key)
            logger.warning(
                "VLM queue full; dropping lower-priority new task type=%s priority=%s",
                task.get("task_type"),
                priority,
            )
            return "queue_full"
        if evicted is not None:
            evicted_key = evicted.get("dedup_key")
            if evicted_key and evicted_key != key:
                with self._dedup_lock:
                    self._inflight_keys.discard(evicted_key)
            logger.warning(
                "VLM queue full; evicted lower-priority task type=%s priority=%s for new type=%s priority=%s",
                evicted.get("task_type"),
                evicted.get("priority"),
                task.get("task_type"),
                priority,
            )
        return "queued"

    def _vlm_worker_loop(self) -> None:
        while not self._worker_stop.is_set():
            task = self._pop_vlm_task(timeout=0.2)
            if task is None:
                continue
            key = task.get("dedup_key")
            try:
                priv, cur_epoch = self._privacy_state()
                if priv:
                    continue
                task_epoch = task.get("privacy_epoch")
                if task_epoch is not None and int(task_epoch) != cur_epoch:
                    continue
                self._process_vlm_task(task)
            except Exception:
                logger.exception("VLM worker task failed")
            finally:
                if key:
                    with self._dedup_lock:
                        self._inflight_keys.discard(key)

    def _process_vlm_task(self, task: dict[str, Any]) -> None:
        priv, cur_epoch = self._privacy_state()
        task_epoch = task.get("privacy_epoch")
        if priv or (task_epoch is not None and int(task_epoch) != cur_epoch):
            return
        task_type = str(task.get("task_type", "alert_verify"))
        priority = int(task.get("priority", TASK_PRIORITIES.get(task_type, 1)))
        arming_mode = str(task.get("arming_mode") or self._current_arming_mode())
        prompt = str(task.get("prompt", ""))
        context = task.get("context") if isinstance(task.get("context"), dict) else None
        fallback_speech = str(task.get("fallback_speech", ""))

        max_frames = int(self.vlm.capabilities.get("max_frames", 3) or 3)
        frames = self.frame_ring.snapshot_frames(max_count=max_frames, now=time.time())
        if not frames:
            jpeg = self.capture_sanitized_jpeg(apply_masks=True)
            if jpeg:
                frames = [("live", jpeg)]

        priv, cur_epoch = self._privacy_state()
        if priv or (task_epoch is not None and int(task_epoch) != cur_epoch):
            frames = []
            return

        policy_base = getattr(self.vlm, "policy_url", "") or getattr(self.vlm, "api_base", "")
        allowed, reason = is_cloud_upload_allowed(policy_base, self.cfg, arming_mode, task_type)
        if not allowed:
            decision = VLMDecision(
                confirmed=False,
                summary="出网策略已拦截画面上传，保持本地规则处理",
                speech=fallback_speech,
                degraded=True,
                reason=reason,
            )
        else:
            decision = self.vlm.analyze_scene(
                frames,
                prompt,
                context,
                task_type=task_type,
                priority=priority,
                arming_mode=arming_mode,
                fallback_speech=fallback_speech,
            )
        # Drop temporary frame copies promptly after the async call completes.
        frames = []
        priv_after, epoch_after = self._privacy_state()
        if priv_after or (task_epoch is not None and int(task_epoch) != epoch_after):
            return

        self.store.update_vision(vlm_calls_today=self.vlm.calls_today())
        if task_type in ("qa", "manual", "manual_review"):
            self._finalize_qa(task, decision, arming_mode)
        elif task_type == "alert_verify":
            trig = task.get("trig")
            if not isinstance(trig, RuleTrigger):
                return
            if not decision.degraded and not decision.confirmed:
                self._update_vision_summary(
                    "",
                    last_summary=f"VLM 复核排除: {decision.summary}",
                    last_vlm_summary=decision.summary,
                    last_event_ts=time.time(),
                )
                return
            if not decision.degraded:
                summary = decision.summary
                speech = decision.speech or trig.speech
            else:
                summary = trig.reason
                speech = trig.speech
            self._finalize_trigger(
                trig,
                summary,
                speech,
                vlm_used=not decision.degraded,
                vlm_confirmed=decision.confirmed,
                degraded=decision.degraded,
            )
        else:
            self._finalize_background(task_type, task, decision, arming_mode)

    def _finalize_qa(self, task: dict[str, Any], decision: VLMDecision, arming_mode: str) -> None:
        now = time.time()
        self._update_vision_summary(
            "",
            last_summary=decision.summary,
            last_vlm_summary=decision.summary,
            last_event_ts=now,
            vlm_calls_today=self.vlm.calls_today(),
        )
        title = str(task.get("title") or "客厅画面复核")
        rule_id = str(task.get("rule_id") or "manual_review")
        if self.dispatcher is not None:
            self._dispatch_alert(
                "qa",
                rule_id,
                "info",
                title,
                decision.summary,
                speech=decision.speech,
                arming_mode=arming_mode,
                vlm_used=not decision.degraded,
                vlm_confirmed=decision.confirmed,
                degraded=decision.degraded,
            )
        else:
            self.store.push_alert(title, decision.summary, severity="info", source="vision")

    def _finalize_background(
        self,
        task_type: str,
        task: dict[str, Any],
        decision: VLMDecision,
        arming_mode: str,
    ) -> None:
        now = time.time()
        self._update_vision_summary(
            "",
            last_summary=decision.summary,
            last_vlm_summary=decision.summary,
            last_event_ts=now,
            vlm_calls_today=self.vlm.calls_today(),
        )
        title = str(task.get("title") or ("画面变化摘要" if task_type == "change_digest" else "空间巡检摘要"))
        if self.dispatcher is not None:
            self._dispatch_alert(
                task_type,
                str(task.get("rule_id") or ""),
                "info",
                title,
                decision.summary,
                speech=decision.speech,
                arming_mode=arming_mode,
                vlm_used=not decision.degraded,
                vlm_confirmed=decision.confirmed,
                degraded=decision.degraded,
            )

    def _finalize_trigger(
        self,
        trig: RuleTrigger,
        summary: str,
        speech: str,
        *,
        vlm_used: bool,
        vlm_confirmed: bool,
        degraded: bool,
    ) -> None:
        now = time.time()
        updates: dict[str, Any] = {
            "last_summary": summary,
            "last_event_ts": now,
            "vlm_calls_today": self.vlm.calls_today(),
        }
        if vlm_used:
            updates["last_vlm_summary"] = summary
        self._update_vision_summary(trig.rule_id, **updates)
        arming_mode = self._current_arming_mode()
        prompt_id = str(getattr(trig, "prompt_id", "") or trig.rule_id or "").strip()
        if self.dispatcher is not None:
            self._dispatch_alert(
                "rule_trigger",
                trig.rule_id,
                trig.severity,
                trig.title,
                summary,
                speech=speech,
                prompt_id=prompt_id,
                arming_mode=arming_mode,
                vlm_used=vlm_used,
                vlm_confirmed=vlm_confirmed,
                degraded=degraded,
            )
        else:
            self.store.push_alert(trig.title, summary, severity=trig.severity, source="vision")
            if speech and self.tts is not None:
                priority = "alert" if trig.severity in ("warning", "alert") else "normal"
                self._speak_tts(speech, priority=priority, prompt_id=prompt_id)
        self.bus.publish(
            "vision.rule_triggered",
            {
                "rule_id": trig.rule_id,
                "summary": summary,
                "vlm_used": vlm_used,
                "vlm_confirmed": vlm_confirmed,
                "degraded": degraded,
            },
        )
        skip_scene = (
            trig.rule_id == "welcome_home"
            and isinstance(trig.meta, dict)
            and trig.meta.get("turn_on_light") is False
        )
        if trig.scene_id and not skip_scene:
            if (
                self.store.is_privacy_mode()
                if hasattr(self.store, "is_privacy_mode")
                else self.store.snapshot().get("privacy_mode")
            ):
                logger.info(
                    "Vision rule %s scene %s skipped: privacy_mode active",
                    trig.rule_id,
                    trig.scene_id,
                )
            else:
                source = f"vision:{trig.rule_id}"
                if callable(self.scene_trigger):
                    scene_res = self.scene_trigger(trig.scene_id, source)
                else:
                    scene_res = self.tools.execute(
                        "ha_trigger_scene",
                        {"scene_id": trig.scene_id, "source": source},
                    )
                if not scene_res.get("ok") or scene_res.get("partial"):
                    warn_msg = str(scene_res.get("message") or scene_res.get("error") or "场景联动异常")
                    logger.warning(
                        "Vision rule %s scene %s warning: %s",
                        trig.rule_id,
                        trig.scene_id,
                        warn_msg,
                    )
        if trig.rule_id == "welcome_home":
            self.store.set_screen_awake(True)

    def trigger_manual_review(self) -> None:
        """Allow user on Vision tab to request an on-demand VLM living-room summary."""
        if (
            self.store.is_privacy_mode()
            if hasattr(self.store, "is_privacy_mode")
            else self.store.snapshot()["privacy_mode"]
        ):
            self.store.push_alert("隐私模式中", "请先关闭隐私模式再进行画面复核", severity="warning", source="vision")
            return
        status = self.submit_task(
            "qa",
            "请简要描述当前客厅画面状态（是否有人、宠物或异常情况），返回 JSON。",
            {"room": "客厅"},
            dedup_key="qa:manual_review",
            priority=0,
            title="客厅画面复核",
            fallback_speech="当前未配置云端 VLM，仅启用本地检测",
        )
        if status == "queue_full":
            self.store.push_alert("复核排队已满", "当前视觉复核队列繁忙，请稍后重试", severity="warning", source="vision")

    def _run_manual_review(self) -> None:
        self._process_vlm_task(
            {
                "task_type": "qa",
                "priority": 0,
                "prompt": "请简要描述当前客厅画面状态（是否有人、宠物或异常情况），返回 JSON。",
                "context": {"room": "客厅"},
                "arming_mode": self._current_arming_mode(),
                "title": "客厅画面复核",
                "fallback_speech": "当前未配置云端 VLM，仅启用本地检测",
                "privacy_epoch": self._current_privacy_epoch(),
            }
        )

    def _handle_trigger(self, trig: RuleTrigger) -> None:
        if trig.require_vlm:
            status = self.submit_task(
                "alert_verify",
                trig.vlm_prompt or trig.reason,
                {"rule": trig.rule_id, "title": trig.title},
                dedup_key=f"alert_verify:{trig.rule_id}",
                priority=1,
                title=trig.title,
                fallback_speech=trig.speech,
                extra={"trig": trig, "rule_id": trig.rule_id},
            )
            if status == "queue_full":
                # Never lose a safety alert because the async VLM queue is saturated.
                self._finalize_trigger(
                    trig,
                    trig.reason,
                    trig.speech,
                    vlm_used=False,
                    vlm_confirmed=False,
                    degraded=True,
                )
            return
        self._finalize_trigger(
            trig,
            trig.reason,
            trig.speech,
            vlm_used=False,
            vlm_confirmed=False,
            degraded=False,
        )

    # ---------------- Worker Loop ----------------
    def start(self) -> None:
        self._tts_worker.reopen()
        if self._thread and self._thread.is_alive():
            with self._vlm_worker_lock:
                self._worker_stop.clear()
            self._ensure_worker()
            return
        self._stop.clear()
        with self._vlm_worker_lock:
            self._worker_stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pinea-vision", daemon=True)
        self._thread.start()
        self._ensure_worker()

    def stop(self) -> None:
        self._stop.set()
        with self._vlm_queue_cond:
            self._worker_stop.set()
            self._vlm_tasks.clear()
            self._vlm_queue_cond.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        if self._vlm_worker and self._vlm_worker.is_alive():
            self._vlm_worker.join(timeout=3.0)
        self._tts_worker.stop(timeout=2.0)
        self.close_camera()
        self.frame_ring.clear()
        with self._dedup_lock:
            self._inflight_keys.clear()

    @staticmethod
    def _compute_loop_sleep_s(target_fps: int, elapsed_s: float) -> float:
        """Compute compensated loop wait so processing time is not double-counted."""
        interval_s = 1.0 / max(1, int(target_fps))
        return max(0.01, interval_s - max(0.0, float(elapsed_s)))

    def _loop(self) -> None:
        while not self._stop.is_set():
            loop_start_mono = time.monotonic()
            if hasattr(self.store, "vision_loop_flags"):
                privacy_mode, screen_awake, throttled, voice_open = self.store.vision_loop_flags()
            else:
                snap = self.store.snapshot()
                privacy_mode = bool(snap["privacy_mode"])
                screen_awake = bool(snap["screen_awake"])
                throttled = bool((snap.get("health") or {}).get("throttled", False))
                voice_open = bool((snap.get("voice_status") or {}).get("open", False))
            self._privacy_transition(privacy_mode)
            if privacy_mode:
                self.frame_ring.clear()
                if self._cam is not None:
                    self.close_camera()
                self._stop.wait(0.25)
                continue

            if self._cam is None:
                if not self._open_camera():
                    self._stop.wait(2.0)
                    continue
                if self._last_eval_mono is not None and hasattr(self.rules, "reset_tracking_after_gap"):
                    reconnect_mono = time.monotonic()
                    self.rules.reset_tracking_after_gap(now=reconnect_mono, reason="camera_reconnected")
                    self.clear_stale_warning_summary(reason="camera_reconnected")
                    self._last_eval_mono = reconnect_mono

            try:
                with self._cam_lock:
                    frame = self._cam.read() if self._cam is not None else None
                    self._latest_frame = frame
            except Exception as exc:
                logger.warning("Camera read error: %s", exc)
                self.close_camera()
                self._stop.wait(1.0)
                continue

            if frame is None:
                self._stop.wait(0.1)
                continue

            now = time.time()
            dt = now - self._last_frame_ts
            if dt > 0:
                self._fps = 0.7 * self._fps + 0.3 * (1.0 / dt)
            self._last_frame_ts = now

            detections = self._detect_frame(frame)
            person_present = any(d.label.lower() == "person" for d in detections)
            pet_present = any(d.label.lower() in ("cat", "dog", "pet") for d in detections)

            motion_score = 0.0
            mean_luma = 0.0
            luma_delta = 0.0
            motion_triggered = False
            motion_settled = False
            if self.motion_enabled:
                try:
                    grid = extract_gray_grid(frame, self.motion.grid_size)
                    mres = self.motion.analyze_gray_grid(grid, now=now)
                    motion_score = mres.score
                    mean_luma = mres.mean_luma
                    luma_delta = mres.luma_delta
                    motion_triggered = mres.triggered
                    motion_settled = mres.settled
                except Exception as exc:
                    logger.debug("Motion analysis failed: %s", exc)

            if person_present and self.cfg.get("device", {}).get("auto_wake_on_presence", True):
                if not screen_awake:
                    self.store.set_screen_awake(True)

            self.store.update_vision(
                active=True,
                mode=self._detector_mode,
                fps=round(self._fps, 1),
                person_present=person_present,
                pet_present=pet_present,
                motion_score=motion_score,
                mean_luma=mean_luma,
                luma_delta=luma_delta,
                motion_triggered=motion_triggered,
                motion_settled=motion_settled,
                arming_mode=self._current_arming_mode(),
                detections=[
                    {"label": d.label, "confidence": round(d.confidence, 2), "bbox": d.bbox}
                    for d in detections
                ],
            )

            # Maintain in-memory keyframe ring (throttled, never written to disk).
            push_interval = 0.2 if motion_triggered else 0.5
            if now - self._last_ring_push_ts >= push_interval:
                priv_before, epoch_before = self._privacy_state()
                if not priv_before:
                    jpeg = self.capture_sanitized_jpeg(apply_masks=True)
                    if jpeg:
                        priv_after, epoch_after = self._privacy_state()
                        if not priv_after and epoch_after == epoch_before:
                            self.frame_ring.push(jpeg, tag=f"t{int(now * 1000)}", ts=now)
                self._last_ring_push_ts = now

            now_mono = time.monotonic()
            al_cfg = ((self.cfg.get("vision") or {}).get("rules") or {}).get("auto_leave") or {}
            person_confirm_s = float(al_cfg.get("person_confirm_s", 2.0))
            gap_limit = max(5.0, person_confirm_s * 2.0)
            if (
                self._last_eval_mono is not None
                and (now_mono - self._last_eval_mono) > gap_limit
                and hasattr(self.rules, "reset_tracking_after_gap")
            ):
                self.rules.reset_tracking_after_gap(now=now_mono, reason="stream_gap")
                self.clear_stale_warning_summary(reason="stream_gap")
            arming_mode = self._current_arming_mode()
            schedule_cfg = (self.cfg.get("vision") or {}).get("schedule") or {}
            quiet_now = is_quiet_now(schedule_cfg)
            triggers = self.rules.evaluate(
                detections,
                now=now_mono,
                arming_mode=arming_mode,
                is_quiet_hours=quiet_now,
            )
            self._last_eval_mono = now_mono
            for trig in triggers:
                self._handle_trigger(trig)
            if triggers:
                post_trigger_mono = time.monotonic()
                if self._last_eval_mono is None or post_trigger_mono > self._last_eval_mono:
                    self._last_eval_mono = post_trigger_mono
                snapshot_mono = max(now_mono, post_trigger_mono)
            else:
                snapshot_mono = now_mono

            rule_st = self.rules.status_snapshot(
                now=snapshot_mono,
                arming_mode=self._current_arming_mode(),
                is_quiet_hours=quiet_now,
            )
            pre_off_warn_s = float(al_cfg.get("pre_off_warn_s", 60.0))
            rem_s = rule_st.get("auto_leave_remaining_s")
            left_warn_window = (
                not rule_st.get("pre_off_warned")
                or bool(rule_st.get("auto_leave_paused_reason"))
                or (rem_s is not None and (pre_off_warn_s <= 0.0 or float(rem_s) > pre_off_warn_s + 1.0))
            )
            if left_warn_window:
                self.clear_stale_warning_summary(
                    reason=str(rule_st.get("auto_leave_paused_reason") or "warning_window_exited")
                )
            self.store.update_vision(
                arming_mode=self._current_arming_mode(),
                away_pending=rule_st["away_pending"],
                no_person_elapsed_s=rule_st["no_person_elapsed_s"],
                auto_leave_remaining_s=rule_st["auto_leave_remaining_s"],
                auto_leave_paused_reason=rule_st["auto_leave_paused_reason"],
                post_leave_guard_remaining_s=rule_st["post_leave_guard_remaining_s"],
            )

            # Throttle NPU/camera loop during active voice dialog to preserve audio/WS responsiveness.
            target_fps = (
                1
                if throttled
                else (
                    2
                    if voice_open
                    else (self.active_fps if (person_present or pet_present) else self.idle_fps)
                )
            )
            elapsed_s = time.monotonic() - loop_start_mono
            self._stop.wait(self._compute_loop_sleep_s(target_fps, elapsed_s))

    def context_snapshot(self) -> dict[str, Any]:
        """Return runtime vision context for Web API and diagnostics."""
        snap = self.store.snapshot()
        vis = snap.get("vision_status", {})
        arming = self._current_arming_mode()
        schedule_cfg = (self.cfg.get("vision") or {}).get("schedule") or {}
        rule_st = self.rules.status_snapshot(
            now=time.monotonic(),
            arming_mode=arming,
            is_quiet_hours=is_quiet_now(schedule_cfg),
        )
        return {
            "privacy_mode": bool(snap.get("privacy_mode", False)),
            "arming_mode": arming,
            "away_pending": rule_st["away_pending"],
            "no_person_elapsed_s": rule_st["no_person_elapsed_s"],
            "auto_leave_remaining_s": rule_st["auto_leave_remaining_s"],
            "auto_leave_enabled": rule_st["auto_leave_enabled"],
            "auto_leave_threshold_s": rule_st["auto_leave_threshold_s"],
            "auto_leave_paused_reason": rule_st["auto_leave_paused_reason"],
            "post_leave_guard_remaining_s": rule_st["post_leave_guard_remaining_s"],
            "mode_changed_at": float(vis.get("mode_changed_at", 0.0) or 0.0),
            "active": bool(vis.get("active", False)),
            "mode": str(vis.get("mode", "init")),
            "fps": float(vis.get("fps", 0.0) or 0.0),
            "person_present": bool(vis.get("person_present", False)),
            "pet_present": bool(vis.get("pet_present", False)),
            "motion_score": float(vis.get("motion_score", 0.0) or 0.0),
            "mean_luma": float(vis.get("mean_luma", 0.0) or 0.0),
            "luma_delta": float(vis.get("luma_delta", 0.0) or 0.0),
            "motion_triggered": bool(vis.get("motion_triggered", False)),
            "motion_settled": bool(vis.get("motion_settled", False)),
            "last_summary": str(vis.get("last_summary", "")),
            "last_vlm_summary": str(vis.get("last_vlm_summary") or vis.get("last_summary", "")),
            "last_event_ts": float(vis.get("last_event_ts", 0.0) or 0.0),
            "frame_ring": self.frame_ring.stats(),
            "vlm_calls_today": self.vlm.calls_today(),
            "vlm_budget": self.vlm.daily_budget,
            "budget_remaining": self.vlm.budget_remaining(),
            "budget_reserve_pct": self.vlm.budget_reserve_pct,
            "rules": dict(vis.get("rules", {})),
            "privacy_masks": [list(m) for m in self.privacy_masks],
            "privacy_epoch": self._current_privacy_epoch(),
            "vlm_queue_dropped": self._vlm_dropped_count,
            "vlm_queue_evicted": self._vlm_evicted_count,
        }
