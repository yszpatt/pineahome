"""Single-owner Camera + AX630C NPU vision pipeline with strict privacy cleanup."""
import logging
from pathlib import Path
import threading
import time
from typing import Any

from core.event_bus import EventBus
from core.state_store import StateStore
from ha.tools import HAToolExecutor
from vision.rules import Detection, RuleTrigger, SpatialRuleEngine, audit_leave_home
from vision.vlm_client import VLMClient

logger = logging.getLogger(__name__)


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
    ) -> None:
        self.cfg = cfg
        self.rules = rule_engine
        self.vlm = vlm_client
        self.tools = ha_tools
        self.tts = tts_router
        self.store = state_store
        self.bus = event_bus

        v_cfg = cfg.get("vision", {})
        self.idle_fps = max(1, int(v_cfg.get("idle_fps", 2)))
        self.active_fps = max(1, int(v_cfg.get("active_fps", 10)))
        self.preview_size = tuple(v_cfg.get("preview_size", [320, 240]))
        self.model_candidates = list(v_cfg.get("model_candidates", []))
        self.conf_threshold = float(v_cfg.get("confidence_threshold", 0.45))

        self._cam_lock = threading.Lock()
        self._cam = None
        self._detector = None
        self._detector_mode = "init"  # npu | motion | unavailable
        self._latest_frame = None
        self._prev_motion_gray = None
        self._fps = 0.0
        self._last_frame_ts = 0.0

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.bus.subscribe("device.privacy_changed", self._on_privacy_event)
        self.bus.subscribe("scene.triggered", self._on_scene_triggered)

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload FPS targets, detection threshold, and candidate models."""
        self.cfg = cfg
        v_cfg = cfg.get("vision", {})
        self.idle_fps = max(1, int(v_cfg.get("idle_fps", 2)))
        self.active_fps = max(1, int(v_cfg.get("active_fps", 10)))
        self.conf_threshold = float(v_cfg.get("confidence_threshold", 0.45))
        self.model_candidates = list(v_cfg.get("model_candidates", []))

    def _on_privacy_event(self, event: Any) -> None:
        if event.payload.get("enabled"):
            self.close_camera()

    def _on_scene_triggered(self, event: Any) -> None:
        scene_id = event.payload.get("scene_id")
        if scene_id == "scene.leave_home":
            self.run_leave_audit()

    def run_leave_audit(self) -> list[dict[str, str]]:
        """Check configured lights/windows when leaving home."""
        forgotten = audit_leave_home(self.store.snapshot_entities(), self.cfg)
        if not forgotten:
            return []
        names = "、".join(item["name"] for item in forgotten[:4])
        msg = f"离家巡检发现尚未关闭：{names}"
        self.store.push_alert("离家防呆提醒", msg, severity="warning", source="vision")
        self.store.update_vision(last_summary=msg, last_event_ts=time.time())
        if self.tts is not None:
            self.tts.speak(msg, priority="alert")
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
                self.store.update_vision(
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
        mode = "privacy" if self.store.snapshot()["privacy_mode"] else "idle"
        self.store.update_vision(active=False, mode=mode, fps=0.0, detections=[])

    def get_latest_preview_frame(self) -> Any:
        with self._cam_lock:
            return self._latest_frame

    def capture_jpeg_bytes(self) -> bytes | None:
        """Encode current camera frame to JPEG for L2 VLM or multimodal voice query."""
        if self.store.snapshot()["privacy_mode"]:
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
            try:
                return bytes(frame.to_jpeg(quality=80).to_bytes())
            except Exception as exc:
                logger.warning("Failed to encode frame JPEG: %s", exc)
                return None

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

    def trigger_manual_review(self) -> None:
        """Allow user on Vision tab to request an on-demand VLM living-room summary."""
        if self.store.snapshot()["privacy_mode"]:
            self.store.push_alert("隐私模式中", "请先关闭隐私模式再进行画面复核", severity="warning", source="vision")
            return
        threading.Thread(
            target=self._run_manual_review,
            name="pinea-vlm-manual",
            daemon=True,
        ).start()

    def _run_manual_review(self) -> None:
        jpeg = self.capture_jpeg_bytes()
        decision = self.vlm.verify_frame(
            jpeg_bytes=jpeg,
            prompt="请简要描述当前客厅画面状态（是否有人、宠物或异常情况），返回 JSON。",
            context={"room": "客厅"},
            fallback_speech="当前未配置云端 VLM，仅启用本地检测",
        )
        self.store.update_vision(
            last_summary=decision.summary,
            last_event_ts=time.time(),
            vlm_calls_today=self.vlm.calls_today(),
        )
        self.store.push_alert("客厅画面复核", decision.summary, severity="info", source="vision")

    def _handle_trigger(self, trig: RuleTrigger) -> None:
        speech = trig.speech
        summary = trig.reason

        if trig.require_vlm:
            jpeg = self.capture_jpeg_bytes()
            decision = self.vlm.verify_frame(
                jpeg_bytes=jpeg,
                prompt=trig.vlm_prompt or trig.reason,
                context={"rule": trig.rule_id, "title": trig.title},
                fallback_speech=trig.speech,
            )
            self.store.update_vision(vlm_calls_today=self.vlm.calls_today())
            if not decision.degraded and not decision.confirmed:
                self.store.update_vision(
                    last_summary=f"VLM 复核排除: {decision.summary}",
                    last_event_ts=time.time(),
                )
                return
            if not decision.degraded:
                summary = decision.summary
                speech = decision.speech or trig.speech

        self.store.update_vision(last_summary=summary, last_event_ts=time.time())
        self.store.push_alert(trig.title, summary, severity=trig.severity, source="vision")
        self.bus.publish("vision.rule_triggered", {"rule_id": trig.rule_id, "summary": summary})

        if trig.scene_id:
            self.tools.execute("ha_trigger_scene", {"scene_id": trig.scene_id})
        if trig.rule_id == "welcome_home":
            self.store.set_screen_awake(True)
        if speech and self.tts is not None:
            priority = "alert" if trig.severity in ("warning", "alert") else "normal"
            self.tts.speak(speech, priority=priority)

    # ---------------- Worker Loop ----------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pinea-vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self.close_camera()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = self.store.snapshot()
            if snap["privacy_mode"]:
                if self._cam is not None:
                    self.close_camera()
                self._stop.wait(0.25)
                continue

            if self._cam is None:
                if not self._open_camera():
                    self._stop.wait(2.0)
                    continue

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

            if person_present and self.cfg.get("device", {}).get("auto_wake_on_presence", True):
                if not snap["screen_awake"]:
                    self.store.set_screen_awake(True)

            self.store.update_vision(
                active=True,
                mode=self._detector_mode,
                fps=round(self._fps, 1),
                person_present=person_present,
                pet_present=pet_present,
                detections=[
                    {"label": d.label, "confidence": round(d.confidence, 2), "bbox": d.bbox}
                    for d in detections
                ],
            )

            triggers = self.rules.evaluate(detections, now=time.monotonic())
            for trig in triggers:
                self._handle_trigger(trig)

            throttled = bool(snap["health"].get("throttled", False))
            target_fps = 1 if throttled else (self.active_fps if (person_present or pet_present) else self.idle_fps)
            self._stop.wait(max(0.05, 1.0 / max(1, target_fps)))
