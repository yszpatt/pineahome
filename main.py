"""PineaHome main entrypoint: 640x480 living-room smart home control terminal."""
from datetime import datetime
import logging
from pathlib import Path
import signal
import sys
import threading
import time as pytime
from typing import Any

# Ensure pinea_home directory is importable regardless of working directory
APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config import VALID_ARMING_MODES, load_config
from core.alert_dispatcher import AlertDispatcher, is_quiet_now
from core.event_bus import EventBus
from core.state_store import StateStore, _scene_for_arming_mode
from core.watchdog import SystemWatchdog
from ha.client import HomeAssistantClient
from ha.tools import HAToolExecutor
from hardware import BusyGuard, FillLightController, FuncKeyHandler, StateLedController
from ui.overlays.alert_toast import render_alert_toast, render_confirm_dialog
from ui.overlays.device_sheet import render_device_sheet
from ui.overlays.voice_overlay import render_voice_overlay
from ui.screens.home import render_home
from ui.screens.scenes import render_scenes
from ui.screens.standby import render_standby
from ui.screens.system import render_system
from ui.screens.vision import render_vision
from ui.theme import (
    AssetCache,
    FONT_LG,
    FONT_MD,
    FONT_XS,
    HitMap,
    RGB_AMBER,
    RGB_CANVAS,
    RGB_DANGER,
    RGB_INK,
    RGB_INK_MUTED,
    RGB_INK_SUB,
    RGB_TEAL,
    RGB_WHITE,
    _c,
    _make_color,
    draw_center_text,
    draw_right,
    draw_sprite,
    draw_text,
    load_fonts,
)
from ui.theme import FONT_SM
from vision.event_store import VisionEventStore
from vision.pipeline import VisionPipeline
from vision.rules import SpatialRuleEngine
from vision.vlm_client import VLMClient
from voice.asr_client import SenseVoiceASRClient
from voice.audio_mgr import AudioManager
from voice.intent_agent import VoiceIntentAgent
from voice.o5_realtime_session import O5RealtimeSession
from voice.offline_asr import WakeWordListener
from voice.tts_router import TTSRouter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("pinea_home")

NAV_TABS = ["开关", "场景", "守护", "设置"]
PAGE_TITLES = ["客厅", "场景模式", "空间守护", "终端设置"]
TOP_PRIVACY_RECT = (526, 6, 46, 46)
TOP_VOICE_RECT = (578, 6, 46, 46)


def _room_display_name(snap: dict[str, Any], cfg: dict[str, Any] | None) -> str:
    rid = snap.get("selected_room", "living_room")
    if cfg:
        rooms = cfg.get("rooms") or cfg.get("devices", {}).get("rooms", [])
        for room in rooms:
            if room.get("id") == rid:
                return str(room.get("name", rid))
    return {"living_room": "客厅", "entryway": "玄关", "bedroom": "卧室"}.get(rid, "客厅")


def render_chrome(
    img: Any,
    snap: dict[str, Any],
    hitmap: HitMap,
    assets: AssetCache | None = None,
    cfg: dict[str, Any] | None = None,
) -> None:
    """Render minimal P3 header (room switcher + optional HA alert) and quiet dock."""
    tab_idx = max(0, min(3, int(snap["active_tab"])))
    ha_ok = bool(snap.get("ha_connected", False))

    if tab_idx == 0:
        room_rect = (16, 6, 152, 44)
        room_name = _room_display_name(snap, cfg)
        draw_sprite(img, assets, "header_room_pill", 16, 6, fallback_rect=room_rect)
        draw_center_text(img, (24, 6, 102, 44), room_name, color=RGB_INK, font=FONT_MD, y_offset=-3)
        draw_sprite(img, assets, "ic_chevron_down", 126, 18)
        hitmap.add(room_rect, "cycle_room", None)
        if not ha_ok:
            warn_col = RGB_AMBER if snap.get("ha_mode") == "unconfigured" else RGB_DANGER
            img.draw_rect(178, 23, 10, 10, _make_color(img, warn_col), thickness=-1)
            warn_lbl = "待配令牌" if snap.get("ha_mode") == "unconfigured" else "HA离线"
            draw_text(img, 196, 18, warn_lbl, color=RGB_INK_SUB, font=FONT_XS)
    else:
        draw_text(img, 20, 12, PAGE_TITLES[tab_idx], color=RGB_INK, font=FONT_LG)
        if not ha_ok:
            warn_col = RGB_AMBER if snap.get("ha_mode") == "unconfigured" else RGB_DANGER
            img.draw_rect(152, 23, 10, 10, _make_color(img, warn_col), thickness=-1)

    # Top-right circular global actions
    priv_on = snap["privacy_mode"]
    draw_sprite(img, assets, "circle_privacy" if priv_on else "circle_ceramic", TOP_PRIVACY_RECT[0], TOP_PRIVACY_RECT[1], fallback_rect=TOP_PRIVACY_RECT)
    draw_sprite(img, assets, "ic_privacy_on_white" if priv_on else "ic_privacy_off_ink", TOP_PRIVACY_RECT[0] + 11, TOP_PRIVACY_RECT[1] + 11)
    hitmap.add(TOP_PRIVACY_RECT, "toggle_privacy")

    draw_sprite(img, assets, "circle_ink", TOP_VOICE_RECT[0], TOP_VOICE_RECT[1], fallback_rect=TOP_VOICE_RECT)
    draw_sprite(img, assets, "ic_mic_white", TOP_VOICE_RECT[0] + 11, TOP_VOICE_RECT[1] + 11)
    hitmap.add(TOP_VOICE_RECT, "start_voice")

    # Quiet Bottom Dock (608x48)
    draw_sprite(img, assets, "nav_bar_quiet", 16, 422, fallback_rect=(16, 422, 608, 48))
    for idx, label in enumerate(NAV_TABS):
        tx = 21 + idx * 151
        ty = 427
        t_rect = (tx, ty, 144, 38)
        active = tab_idx == idx
        if active:
            draw_sprite(img, assets, "nav_tab_quiet_on", tx, ty, fallback_rect=t_rect)
        draw_center_text(img, t_rect, label, color=RGB_INK if active else RGB_INK_SUB, font=FONT_SM, y_offset=-4)
        hitmap.add(t_rect, "switch_tab", idx)


def render_app_frame(
    img: Any,
    snap: dict[str, Any],
    cfg: dict[str, Any],
    hitmap: HitMap,
    cam_frame: Any = None,
    assets: AssetCache | None = None,
) -> None:
    """Render current active screen and modal overlays onto `img`."""
    hitmap.clear()
    if not snap["screen_awake"]:
        render_standby(img, snap, cfg, hitmap, assets=assets)
        return

    draw_sprite(img, assets, "bg_ceramic", 0, 0, fallback_rect=(0, 0, img.width(), img.height()), fallback_rgb=RGB_CANVAS)
    render_chrome(img, snap, hitmap, assets=assets, cfg=cfg)

    tab = snap["active_tab"]
    if tab == 0:
        render_home(img, snap, cfg, hitmap, assets=assets)
    elif tab == 1:
        render_scenes(img, snap, cfg, hitmap, assets=assets)
    elif tab == 2:
        render_vision(img, snap, cfg, hitmap, assets=assets, cam_frame=cam_frame)
    elif tab == 3:
        render_system(img, snap, cfg, hitmap, assets=assets)

    # Render overlays last so their hit targets sit at the top of HitMap
    render_alert_toast(img, snap, hitmap, assets=assets)
    render_device_sheet(img, snap, cfg, hitmap, assets=assets)
    render_voice_overlay(img, snap, hitmap, assets=assets)
    render_confirm_dialog(img, snap, hitmap, assets=assets)


def _wake_signature(cfg: dict[str, Any]) -> tuple[Any, ...]:
    v_cfg = cfg.get("voice", {})
    w_cfg = v_cfg.get("wake_word", {}) if isinstance(v_cfg, dict) else {}
    raw_kws = w_cfg.get("keywords") or []
    kws: list[tuple[str, str]] = []
    for item in raw_kws:
        if isinstance(item, dict) and item.get("pinyin") and item.get("text"):
            kws.append((str(item["pinyin"]).strip(), str(item["text"]).strip()))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            kws.append((str(item[0]).strip(), str(item[1]).strip()))
    return (
        bool(w_cfg.get("enabled", False)),
        str(v_cfg.get("offline_model", "")).strip(),
        float(w_cfg.get("threshold", 0.35)),
        float(w_cfg.get("cooldown_s", 3.0)),
        int(v_cfg.get("mic_dig_gain", 0) or 0),
        tuple(kws),
    )


class PineaHomeController:
    """Coordinates touch/key actions, async voice sessions, and service lifecycles."""

    def __init__(self, cfg: dict[str, Any], base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else APP_ROOT
        self.cfg = cfg
        self._reload_lock = threading.Lock()
        self._wake_lock = threading.Lock()
        self._services_started = False

        self.bus = EventBus()
        self.store = StateStore(cfg)
        self.fill_light = FillLightController()
        self.state_led = StateLedController()
        self.audio = AudioManager(cfg)

        self.ha = HomeAssistantClient(cfg, self.bus, self.store)
        self.tools = HAToolExecutor(self.ha, self.store, cfg, self.bus, fill_light=self.fill_light)
        self.rules = SpatialRuleEngine(cfg)
        self.vlm = VLMClient(cfg)
        self.vlm.privacy_check = lambda: bool(
            self.store.status_summary(max_alerts=0)["privacy_mode"]
        )

        v_cfg = cfg.get("vision", {})
        storage_cfg = v_cfg.get("storage", {}) if isinstance(v_cfg, dict) else {}
        db_path = str(storage_cfg.get("db_path", "data/events.db") or "data/events.db")
        if db_path != ":memory:":
            db_file = Path(db_path)
            if not db_file.is_absolute():
                db_file = self.base_dir / db_file
            db_path = str(db_file)
        self.event_store = VisionEventStore(
            db_path=db_path,
            max_events=int(storage_cfg.get("max_events", 500) or 500),
            retention_days=int(storage_cfg.get("retention_days", 7) if storage_cfg.get("retention_days") is not None else 7),
        )
        self._restore_arming_state()

        self.tts = TTSRouter(cfg, self.ha, self.audio, self.store, self.bus, base_dir=self.base_dir)
        self.dispatcher = AlertDispatcher(
            self.store,
            event_store=self.event_store,
            tts_router=self.tts,
            ha_client=self.ha,
            cfg_getter=lambda: self.cfg,
            async_tts=True,
        )
        self.bus.subscribe("device.privacy_changed", self._on_privacy_changed)
        self.bus.subscribe("scene.triggered", self._on_scene_triggered_arming)

        self.vision = VisionPipeline(
            cfg,
            self.rules,
            self.vlm,
            self.tools,
            self.tts,
            self.store,
            self.bus,
            event_store=self.event_store,
            alert_dispatcher=self.dispatcher,
            scene_trigger=self.trigger_scene,
        )
        self.asr = SenseVoiceASRClient(cfg)
        self.agent = VoiceIntentAgent(
            cfg,
            self.tools,
            self.store,
            vision_pipeline=self.vision,
            event_store=self.event_store,
            vlm_client=self.vlm,
            scene_trigger=self.trigger_scene,
        )
        self.wake_listener = WakeWordListener(cfg, on_wake=self._on_wake_word)
        self.watchdog = SystemWatchdog(cfg, self.store, self.bus, vlm_client=self.vlm)

        self._voice_lock = threading.Lock()
        self._voice_running = False
        self._voice_cancel = threading.Event()
        self._realtime_lock = threading.Lock()
        self._realtime_session: Any = None
        self.realtime_state = "idle"
        self._exit_requested = False

        self.standby_timeout_s = float(cfg.get("device", {}).get("standby_timeout_s", 120))
        self.last_interaction_ts = pytime.monotonic()

    def _restore_arming_state(self) -> None:
        """Restore persisted arming_mode and seed hysteresis timer to boot time."""
        boot_mono = pytime.monotonic()
        restored_mode = ""
        restored_ts = 0.0
        try:
            persisted = self.event_store.get_runtime_state("arming_mode")
            if isinstance(persisted, dict):
                raw_val = persisted.get("value")
                if isinstance(raw_val, dict):
                    cand = str(raw_val.get("mode") or "").strip().lower()
                    restored_ts = float(raw_val.get("mode_changed_at") or persisted.get("updated_at") or 0.0)
                else:
                    cand = str(raw_val or "").strip().lower()
                    restored_ts = float(persisted.get("updated_at") or 0.0)
                if cand in VALID_ARMING_MODES:
                    restored_mode = cand
        except Exception as exc:
            logger.warning("Failed restoring persisted arming_mode: %s", exc)

        if restored_mode:
            self.cfg.setdefault("vision", {}).setdefault("monitor", {})["arming_mode"] = restored_mode
            self.store.update_vision(arming_mode=restored_mode, mode_changed_at=restored_ts)
            mapped_scene = _scene_for_arming_mode(self.cfg, restored_mode)
            if mapped_scene:
                self.store.set_active_scene(mapped_scene)
            active_mode = restored_mode
        else:
            active_mode = self.store.arming_mode

        self.rules.on_arming_mode_changed(active_mode, now=boot_mono, source="startup")
        schedule_cfg = (self.cfg.get("vision") or {}).get("schedule") or {}
        rule_st = self.rules.status_snapshot(
            now=boot_mono,
            arming_mode=active_mode,
            is_quiet_hours=is_quiet_now(schedule_cfg),
        )
        self.store.update_vision(
            away_pending=rule_st["away_pending"],
            no_person_elapsed_s=rule_st["no_person_elapsed_s"],
            auto_leave_remaining_s=rule_st["auto_leave_remaining_s"],
            auto_leave_paused_reason=rule_st["auto_leave_paused_reason"],
            post_leave_guard_remaining_s=rule_st["post_leave_guard_remaining_s"],
        )

    def _on_scene_triggered_arming(self, event: Any) -> None:
        scene_id = str(event.payload.get("scene_id") or "").strip()
        source = str(event.payload.get("source") or "scene").strip()
        if scene_id:
            self.store.set_active_scene(scene_id, result=event.payload)
        scene_map = self.cfg.get("vision", {}).get("monitor", {}).get("scene_arming_map", {})
        if isinstance(scene_map, dict) and scene_id in scene_map:
            mode = str(scene_map.get(scene_id) or "").strip().lower()
            if mode in VALID_ARMING_MODES:
                self.set_arming_mode(mode, source=source)

    def set_arming_mode(
        self,
        mode: str,
        source: str = "manual",
        *,
        announce: bool | None = None,
    ) -> str:
        """Validate and hot-switch vision arming mode (home / away / night)."""
        normalized = str(mode or "").strip().lower()
        if normalized not in VALID_ARMING_MODES:
            raise ValueError(f"arming_mode must be one of {sorted(VALID_ARMING_MODES)}")
        prev_mode = self.store.arming_mode
        now_mono = pytime.monotonic()
        now_wall = pytime.time()
        self.cfg.setdefault("vision", {}).setdefault("monitor", {})["arming_mode"] = normalized
        self.store.update_vision(arming_mode=normalized, mode_changed_at=now_wall)
        scene_map = self.cfg.get("vision", {}).get("monitor", {}).get("scene_arming_map", {})
        if isinstance(scene_map, dict):
            cur_scene = str(self.store.snapshot().get("active_scene") or "").strip()
            if str(scene_map.get(cur_scene, "") or "").strip().lower() != normalized:
                for sid, mapped in scene_map.items():
                    if str(mapped or "").strip().lower() == normalized:
                        self.store.set_active_scene(str(sid).strip())
                        break
        self.rules.on_arming_mode_changed(normalized, now=now_mono, source=source)
        schedule_cfg = (self.cfg.get("vision") or {}).get("schedule") or {}
        rule_st = self.rules.status_snapshot(
            now=now_mono,
            arming_mode=normalized,
            is_quiet_hours=is_quiet_now(schedule_cfg),
        )
        self.store.update_vision(
            away_pending=rule_st["away_pending"],
            no_person_elapsed_s=rule_st["no_person_elapsed_s"],
            auto_leave_remaining_s=rule_st["auto_leave_remaining_s"],
            auto_leave_paused_reason=rule_st["auto_leave_paused_reason"],
            post_leave_guard_remaining_s=rule_st["post_leave_guard_remaining_s"],
        )
        if not rule_st.get("pre_off_warned") and getattr(self, "vision", None) is not None:
            self.vision.clear_stale_warning_summary(reason=f"arming_mode:{normalized}")
        if normalized != prev_mode:
            try:
                self.event_store.set_runtime_state(
                    "arming_mode",
                    {"mode": normalized, "mode_changed_at": now_wall, "source": source},
                    updated_at=now_wall,
                )
            except Exception as exc:
                logger.warning("Failed persisting arming_mode=%s: %s", normalized, exc)
            should_announce = (
                announce is True
                or (
                    announce is None
                    and self._services_started
                    and source not in ("startup", "config_reload")
                    and not str(source or "").startswith("vision:")
                )
            )
            if should_announce and self.tts is not None:
                if prev_mode == "home" and normalized in ("away", "night"):
                    pid, prompt_txt = "mode_guard_on", "已开启守护模式"
                elif prev_mode in ("away", "night") and normalized == "home":
                    pid, prompt_txt = "mode_guard_off", "已关闭守护模式"
                else:
                    pid, prompt_txt = "", ""
                if pid:
                    def _speak_mode_change(p: str = pid, t: str = prompt_txt) -> None:
                        try:
                            self.tts.speak(t, priority="normal", prompt_id=p)
                        except TypeError:
                            self.tts.speak(t, priority="normal")
                        except Exception as exc:
                            logger.debug("Arming mode prompt failed: %s", exc)

                    if announce is True and not self._services_started:
                        _speak_mode_change()
                    else:
                        threading.Thread(
                            target=_speak_mode_change,
                            name="pinea-mode-prompt",
                            daemon=True,
                        ).start()
        self.bus.publish("vision.arming_changed", {"arming_mode": normalized, "source": source})
        return normalized

    def trigger_scene(self, scene_id: str, source: str = "manual") -> dict[str, Any]:
        """Trigger a scene with bound local actions, arming sync, and toast feedback."""
        sid = str(scene_id or "").strip()
        if not str(source or "").strip().lower().startswith("vision:") and sid != "scene.leave_home":
            self.rules.record_activity()
            if getattr(self, "vision", None) is not None:
                self.vision.clear_stale_warning_summary(reason="activity")
        prev_toast = self.store.snapshot().get("active_toast")
        prev_toast_id = prev_toast.get("id") if isinstance(prev_toast, dict) else None
        res = self.tools.execute("ha_trigger_scene", {"scene_id": sid, "source": source})
        scene_name = str(res.get("scene_name") or sid)
        if not res.get("ok"):
            title = "场景执行失败"
            msg = str(res.get("message") or res.get("error") or sid)
            sev = "warning"
        elif res.get("partial"):
            title = f"场景提示 · {scene_name}"
            msg = str(res.get("message") or "")
            sev = "warning"
        else:
            title = f"已切换 · {scene_name}"
            msg = str(res.get("message") or "")
            sev = "info"

        cur_toast = self.store.snapshot().get("active_toast")
        fresh_high_toast = (
            isinstance(cur_toast, dict)
            and cur_toast.get("id") != prev_toast_id
            and str(cur_toast.get("severity") or "") in ("warning", "alert")
        )
        sev_rank = {"info": 0, "warning": 1, "alert": 2}
        cur_rank = sev_rank.get(str((cur_toast or {}).get("severity") or ""), -1) if isinstance(cur_toast, dict) else -1
        suppressed_by_fresh_high = fresh_high_toast and sev_rank.get(sev, 0) <= cur_rank
        if not suppressed_by_fresh_high:
            self.store.push_alert(
                title,
                msg,
                severity=sev,
                ttl_s=6.0 if sev == "info" else 8.0,
                source=f"scene:{source}",
            )
        return res

    def close(self) -> None:
        """Gracefully release async TTS workers and event store resources on shutdown."""
        try:
            self.dispatcher.close(timeout=2.0)
        except Exception:
            pass
        try:
            self.vision._tts_worker.stop(timeout=2.0)
        except Exception:
            pass
        try:
            self.event_store.close()
        except Exception:
            pass

    def _reconnect_ha(self) -> None:
        self.ha.stop()
        self.ha.start()

    def _swap_wake_listener(self, new_cfg: dict[str, Any], start_if_active: bool) -> None:
        worker_cmd = getattr(self.wake_listener, "_worker_cmd", None)
        engine_factory = getattr(self.wake_listener, "_engine_factory", None)
        new_wl = WakeWordListener(
            new_cfg,
            on_wake=self._on_wake_word,
            engine_factory=engine_factory,
            worker_cmd=worker_cmd,
        )
        if not start_if_active:
            with self._wake_lock:
                self.wake_listener.stop()
                self.wake_listener = new_wl
            return

        def _do_swap() -> None:
            with self._wake_lock:
                self.wake_listener.stop()
                self.wake_listener = new_wl
                with self._voice_lock:
                    voice_busy = self._voice_running
                privacy = bool(self.store.status_summary(max_alerts=0)["privacy_mode"])
                if not privacy and not voice_busy:
                    new_wl.start()

        threading.Thread(target=_do_swap, name="pinea-wake-reload", daemon=True).start()

    def restart_wake_listener(self) -> bool:
        """Stop and respawn the wake-word subprocess listener cleanly."""
        with self._wake_lock:
            old_wl = self.wake_listener
            old_wl.stop()
            worker_cmd = getattr(old_wl, "_worker_cmd", None)
            engine_factory = getattr(old_wl, "_engine_factory", None)
            self.wake_listener = WakeWordListener(
                self.cfg,
                on_wake=self._on_wake_word,
                engine_factory=engine_factory,
                worker_cmd=worker_cmd,
            )
            privacy = bool(self.store.status_summary(max_alerts=0)["privacy_mode"])
            with self._voice_lock:
                voice_busy = self._voice_running
            if not privacy and not voice_busy:
                return self.wake_listener.start()
            return False

    def reload_config(
        self,
        new_cfg: dict[str, Any],
        *,
        apply_arming_mode: bool = False,
    ) -> dict[str, Any]:
        """Atomically apply a validated config dictionary to all live services."""
        with self._reload_lock:
            old_cfg = self.cfg
            old_w = old_cfg.get("web", {})
            new_w = new_cfg.get("web", {})
            restart_required = (
                bool(old_w.get("enabled", True)) != bool(new_w.get("enabled", True))
                or str(old_w.get("host", "0.0.0.0")) != str(new_w.get("host", "0.0.0.0"))
                or int(old_w.get("port", 8088)) != int(new_w.get("port", 8088))
            )
            wake_changed = _wake_signature(old_cfg) != _wake_signature(new_cfg)

            runtime_arming = self.store.arming_mode
            req_mode = str(
                ((new_cfg.get("vision") or {}).get("monitor") or {}).get("arming_mode") or ""
            ).strip().lower()
            effective_cfg = dict(new_cfg)
            vis_copy = dict(effective_cfg.get("vision") or {})
            mon_copy = dict(vis_copy.get("monitor") or {})
            if not apply_arming_mode:
                mon_copy["arming_mode"] = runtime_arming
                vis_copy["monitor"] = mon_copy
                effective_cfg["vision"] = vis_copy

            self.cfg = effective_cfg
            self.standby_timeout_s = float(effective_cfg.get("device", {}).get("standby_timeout_s", 120))
            self.tools.cfg = effective_cfg
            self.store.sync_config_state(effective_cfg, preserve_runtime_arming=True)

            ha_reconnect = self.ha.apply_config(effective_cfg)
            self.audio.apply_config(effective_cfg)
            self.asr.apply_config(effective_cfg)
            self.tts.apply_config(effective_cfg)
            self.vlm.apply_config(effective_cfg)
            self.agent.apply_config(effective_cfg)
            self.rules.apply_config(effective_cfg)
            self.vision.apply_config(effective_cfg)
            self.watchdog.apply_config(effective_cfg, vlm_client=self.vlm)
            if apply_arming_mode and req_mode in VALID_ARMING_MODES and req_mode != runtime_arming:
                self.set_arming_mode(req_mode, source="config_reload")
            else:
                schedule_cfg = (effective_cfg.get("vision") or {}).get("schedule") or {}
                rule_st = self.rules.status_snapshot(
                    arming_mode=self.store.arming_mode,
                    is_quiet_hours=is_quiet_now(schedule_cfg),
                )
                self.store.update_vision(
                    away_pending=rule_st["away_pending"],
                    no_person_elapsed_s=rule_st["no_person_elapsed_s"],
                    auto_leave_remaining_s=rule_st["auto_leave_remaining_s"],
                    auto_leave_paused_reason=rule_st["auto_leave_paused_reason"],
                    post_leave_guard_remaining_s=rule_st["post_leave_guard_remaining_s"],
                )
            storage_cfg = effective_cfg.get("vision", {}).get("storage", {})
            if isinstance(storage_cfg, dict):
                self.event_store.apply_config(
                    max_events=int(storage_cfg.get("max_events", 500) or 500),
                    retention_days=int(storage_cfg.get("retention_days", 7) if storage_cfg.get("retention_days") is not None else 7),
                )

            applied = [
                "device",
                "home_assistant",
                "audio",
                "asr",
                "tts",
                "ai",
                "vision",
                "alerts",
                "watchdog",
                "rooms_scenes",
            ]

            if ha_reconnect and self._services_started:
                applied.append("ha_reconnect")
                threading.Thread(target=self._reconnect_ha, name="pinea-ha-reload", daemon=True).start()

            if wake_changed:
                applied.append("wake_word")
                self._swap_wake_listener(new_cfg, start_if_active=self._services_started)

            self.store.mark_dirty()
            return {"applied": applied, "restart_required": restart_required}

    def _on_privacy_changed(self, event: Any) -> None:
        enabled = bool(event.payload.get("enabled"))
        self.state_led.set_mode("off" if enabled else "activity")
        self.store.set_led_mode("off" if enabled else "activity")
        with self._realtime_lock:
            active_sess = self._realtime_session
        if enabled:
            if active_sess is not None:
                try:
                    active_sess.stop("privacy")
                except Exception:
                    pass
            self.wake_listener.pause()
        else:
            self.wake_listener.resume()

    def _on_wake_word(self, word: str, score: float) -> None:
        logger.info("Wake word %r triggered voice session (score=%.3f)", word, score)
        self.start_voice_session()

    def toggle_privacy(self) -> None:
        cur = self.store.snapshot()["privacy_mode"]
        self.tools.execute("device_set_privacy_mode", {"enabled": not cur})

    def toggle_standby(self) -> None:
        awake = self.store.snapshot()["screen_awake"]
        self.store.set_screen_awake(not awake)
        if not awake:
            self.last_interaction_ts = pytime.monotonic()

    def start_voice_session(self) -> None:
        with self._voice_lock:
            if self._voice_running:
                return
            self._voice_running = True
            self._voice_cancel.clear()

        self.store.set_screen_awake(True)
        self.last_interaction_ts = pytime.monotonic()
        self.rules.record_activity(self.last_interaction_ts)
        if getattr(self, "vision", None) is not None:
            self.vision.clear_stale_warning_summary(reason="activity")
        mode = "realtime" if self._realtime_enabled() else "legacy"
        self.store.update_voice(
            open=True,
            phase="listening",
            mode=mode,
            degraded=False,
            status="",
            mic_db=-60.0,
            transcript="",
            reply="",
            error="",
        )
        threading.Thread(target=self._run_voice_flow, name="pinea-voice", daemon=True).start()

    def _realtime_enabled(self) -> bool:
        ai_cfg = self.cfg.get("ai", {})
        if not isinstance(ai_cfg, dict):
            return False
        protocol = str(ai_cfg.get("protocol", "o5_realtime") or "o5_realtime").strip().lower()
        if protocol != "o5_realtime":
            return False
        rt_cfg = ai_cfg.get("realtime")
        if not isinstance(rt_cfg, dict):
            return True
        return bool(rt_cfg.get("enabled", True))

    def _create_realtime_session(self) -> Any:
        return O5RealtimeSession(
            self.cfg,
            store=self.store,
            tools=self.tools,
            vision_pipeline=self.vision,
            wake_listener=self.wake_listener,
            vlm_client=self.vlm,
            audio_mgr=self.audio,
            manage_wake=False,
            base_dir=self.base_dir,
            on_state=self._on_realtime_state,
        )

    def _on_realtime_state(self, state: str) -> None:
        self.realtime_state = str(state or "idle")

    def get_realtime_state(self) -> str:
        with self._realtime_lock:
            sess = self._realtime_session
        if sess is not None:
            try:
                return str(getattr(sess, "state", self.realtime_state) or self.realtime_state)
            except Exception:
                pass
        return self.realtime_state

    def _run_o5_realtime_branch(self) -> str:
        """Run o5 realtime session; return 'fallback' when legacy voice should take over."""
        rt_cfg = self.cfg.get("ai", {}).get("realtime", {})
        if not isinstance(rt_cfg, dict):
            rt_cfg = {}
        fallback = bool(rt_cfg.get("fallback_to_legacy_voice", True))
        self.realtime_state = "connecting"
        self.store.update_voice(
            mode="realtime",
            phase="connecting",
            degraded=False,
            status="",
            error="",
            reply="",
        )
        session: Any = None
        try:
            session = self._create_realtime_session()
            with self._realtime_lock:
                self._realtime_session = session
            if self._voice_cancel.is_set():
                return "cancelled"
            session.start()
            while True:
                running = bool(getattr(session, "is_running", False))
                if not running:
                    break
                if self._voice_cancel.is_set():
                    try:
                        session.stop("user_stop")
                    except Exception:
                        pass
                    break
                session.join(timeout=0.05)
            session.join(timeout=1.0)
            outcome = str(getattr(session, "outcome", "") or "")
            was_ready = bool(getattr(session, "was_ready", False))
            if not outcome:
                outcome = "completed" if was_ready else "failed"
            if outcome == "failed":
                if self._voice_cancel.is_set():
                    self.store.update_voice(open=False, phase="idle", error="")
                    return "cancelled"
                err = str(getattr(session, "last_error", "") or "实时对话连接失败")
                logger.info("o5 realtime unavailable (%s); fallback_to_legacy=%s", err, fallback)
                if fallback:
                    self.store.update_voice(
                        open=True,
                        phase="listening",
                        mode="legacy",
                        degraded=True,
                        error="",
                        reply="实时对话暂不可用，已切换本地语音",
                        status="degraded",
                    )
                    return "fallback"
                self.realtime_state = "idle"
                self.store.update_voice(open=True, phase="error", error=err)
                return "failed"
            if outcome in ("privacy", "cancelled"):
                self.store.update_voice(open=False, phase="idle", error="")
                return outcome
            self.store.update_voice(open=False, phase="idle", mic_db=-60.0)
            return outcome
        except Exception as exc:
            logger.warning("o5 realtime session error: %s", exc)
            if self._voice_cancel.is_set():
                self.store.update_voice(open=False, phase="idle", error="")
                return "cancelled"
            if fallback:
                self.store.update_voice(
                    open=True,
                    phase="listening",
                    mode="legacy",
                    degraded=True,
                    error="",
                    reply="实时对话异常，已切换本地语音",
                    status="degraded",
                )
                return "fallback"
            self.store.update_voice(open=True, phase="error", error=f"实时对话失败: {exc}")
            return "failed"
        finally:
            with self._realtime_lock:
                self._realtime_session = None
            self.realtime_state = "idle"

    def _run_voice_flow(self) -> None:
        try:
            self.wake_listener.pause(wait_timeout_s=2.5)
            if self._realtime_enabled():
                branch = self._run_o5_realtime_branch()
                if branch != "fallback":
                    return
                if self._voice_cancel.is_set():
                    return
                self.store.update_voice(
                    open=True,
                    phase="listening", mode="legacy", degraded=True, error="",
                    transcript="", reply="实时对话不可用，已切换本地语音",
                )
            else:
                self.store.update_voice(
                    mode="legacy", phase="listening", degraded=False, status="", error=""
                )
            self.audio.play_tone("start")
            pytime.sleep(0.15)
            pcm = self.audio.record_utterance(
                on_level=lambda db: self.store.update_voice(mic_db=round(db, 1)),
                cancel_event=self._voice_cancel,
            )
            if self._voice_cancel.is_set():
                return
            if not pcm or len(pcm) < 6400:
                self.store.update_voice(open=True, phase="error", error="未检测到有效语音，请靠近麦克风重试")
                return

            self.store.update_voice(open=True, phase="recognizing")
            transcript = self.asr.transcribe_pcm(pcm)
            if not transcript:
                self.store.update_voice(open=True, phase="error", error="未能听清您说的内容，请再说一次")
                return

            self.store.update_voice(open=True, phase="thinking", transcript=transcript)
            result = self.agent.handle_text(transcript)
            self.store.update_voice(open=True, phase="speaking", reply=result.reply)
            self.tts.speak(result.reply, priority="normal")
        except Exception as exc:
            logger.warning("Voice flow error: %s", exc)
            if not self._voice_cancel.is_set():
                self.store.update_voice(open=True, phase="error", error=f"语音处理失败: {exc}")
        finally:
            if not self.store.snapshot()["privacy_mode"]:
                self.wake_listener.resume()
            with self._voice_lock:
                self._voice_running = False

    def handle_action(self, action: str, payload: Any) -> None:
        self.last_interaction_ts = pytime.monotonic()
        if not action or action == "noop":
            return
        if action in (
            "wake",
            "switch_tab",
            "select_room",
            "cycle_room",
            "open_device_sheet",
            "close_device_sheet",
            "toggle_privacy",
            "start_voice",
            "close_voice",
            "dismiss_toast",
            "resolve_confirm",
            "toggle_rule",
            "set_fill_light",
            "manual_vlm_review",
            "refresh_ha",
            "toggle_entity",
            "light_brightness",
            "climate_temp",
            "cover_action",
            "lock_action",
        ):
            self.rules.record_activity(self.last_interaction_ts)
            if getattr(self, "vision", None) is not None:
                self.vision.clear_stale_warning_summary(reason="activity")
        if action == "wake":
            self.store.set_screen_awake(True)
            return
        if action == "switch_tab":
            self.store.set_active_tab(int(payload))
            return
        if action == "select_room":
            self.store.set_selected_room(str(payload))
            return
        if action == "cycle_room":
            rooms = self.cfg.get("rooms") or self.cfg.get("devices", {}).get("rooms", [])
            ids = [r.get("id") for r in rooms if r.get("id")]
            if ids:
                cur = self.store.snapshot().get("selected_room", ids[0])
                nxt = ids[(ids.index(cur) + 1) % len(ids)] if cur in ids else ids[0]
                self.store.set_selected_room(nxt)
            return
        if action == "open_device_sheet":
            self.store.set_active_device_sheet(str(payload))
            return
        if action == "close_device_sheet":
            self.store.set_active_device_sheet(None)
            return
        if action == "toggle_privacy":
            self.toggle_privacy()
            return
        if action == "start_voice":
            self.start_voice_session()
            return
        if action == "close_voice":
            self._voice_cancel.set()
            with self._realtime_lock:
                sess = self._realtime_session
            if sess is not None:
                try:
                    sess.stop("user_stop")
                except Exception:
                    pass
            self.store.update_voice(open=False, phase="idle")
            return
        if action == "dismiss_toast":
            self.store.dismiss_toast()
            return
        if action == "resolve_confirm":
            self.tools.confirm_pending(payload["confirm_id"], bool(payload["approved"]))
            return
        if action == "enter_standby":
            self.store.set_screen_awake(False)
            return
        if action == "exit_app":
            self._exit_requested = True
            return
        if action == "manual_vlm_review":
            self.vision.trigger_manual_review()
            return
        if action == "toggle_rule":
            rid = str(payload)
            new_state = not self.rules.is_rule_enabled(rid)
            self.rules.set_rule_enabled(rid, new_state)
            self.store.set_rule_enabled(rid, new_state)
            return
        if action == "set_arming_mode":
            try:
                self.set_arming_mode(str(payload))
            except ValueError:
                pass
            return
        if action == "set_fill_light":
            self.tools.execute("device_set_fill_light", {"duty": int(payload)})
            return

        # HA network actions run on a short worker thread so touch UI never blocks
        threading.Thread(
            target=self._dispatch_ha_action,
            args=(action, payload),
            name="pinea-ui-ha",
            daemon=True,
        ).start()

    def _dispatch_ha_action(self, action: str, payload: Any) -> None:
        if action == "refresh_ha":
            try:
                self.ha.get_states()
                self.store.set_ha_connection(True, "manual", "")
                self.store.push_alert("同步完成", "已刷新 Home Assistant 实体状态", severity="info")
            except Exception as exc:
                self.store.set_ha_connection(False, "offline", str(exc))
                self.store.push_alert("同步失败", str(exc), severity="warning")
        elif action == "trigger_scene":
            self.trigger_scene(str(payload), source="touch")
        elif action == "toggle_entity":
            res = self.ha.toggle_entity(str(payload))
            if not res.get("ok"):
                self.store.push_alert("控制失败", str(res.get("message") or res.get("error")), severity="warning")
        elif action == "light_brightness":
            res = self.tools.execute(
                "ha_control_light",
                {"entity_id": payload["entity_id"], "on": True, "brightness_pct": int(payload["pct"])},
            )
            if not res.get("ok"):
                self.store.push_alert("调光失败", str(res.get("message") or res.get("error")), severity="warning")
        elif action == "climate_temp":
            res = self.tools.execute(
                "ha_control_climate",
                {"entity_id": payload["entity_id"], "temperature": float(payload["temperature"])},
            )
            if not res.get("ok"):
                self.store.push_alert("调温失败", str(res.get("message") or res.get("error")), severity="warning")
        elif action == "cover_action":
            res = self.tools.execute("ha_control_cover", payload)
            if not res.get("ok"):
                self.store.push_alert("窗帘控制失败", str(res.get("message") or res.get("error")), severity="warning")
        elif action == "lock_action":
            self.tools.execute(
                "ha_call_service",
                {"domain": "lock", "service": payload["service"], "entity_id": payload["entity_id"]},
            )


def run_app() -> None:
    from maix import app, display, image, time, touchscreen  # type: ignore

    cfg = load_config(APP_ROOT)
    disp = display.Display()
    load_fonts()
    assets = AssetCache()
    assets.preload_all()

    boot_img = image.Image(disp.width(), disp.height(), image.Format.FMT_RGBA8888)
    boot_img.draw_rect(0, 0, boot_img.width(), boot_img.height(), _c(RGB_CANVAS), thickness=-1)
    boot_img.draw_string(170, 220, "正在启动 PineaHome 客厅中控...", _c(RGB_INK), scale=1.0, font=FONT_MD)
    disp.show(boot_img)
    del boot_img

    busy = BusyGuard()
    busy.acquire()
    ctrl = PineaHomeController(cfg, base_dir=APP_ROOT)
    ctrl._services_started = True

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        logger.info("Received SIGTERM; requesting graceful shutdown")
        ctrl._exit_requested = True

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    func_key = FuncKeyHandler(
        on_short=ctrl.start_voice_session,
        on_long=ctrl.toggle_privacy,
        on_double=ctrl.toggle_standby,
    )

    ts = touchscreen.TouchScreen()
    hitmap = HitMap()
    frame_img = image.Image(disp.width(), disp.height(), image.Format.FMT_RGBA8888)

    web_server: Any = None
    if cfg.get("web", {}).get("enabled", True):
        try:
            from web.server import WebAdminServer

            web_server = WebAdminServer(ctrl, base_dir=APP_ROOT)
            web_port = web_server.start()
            logger.info("Web configuration portal listening on port %d", web_port)
        except Exception as exc:
            logger.warning("WebAdminServer failed to start: %s", exc)
            web_server = None

    ctrl.ha.start()
    ctrl.vision.start()
    ctrl.watchdog.start()
    func_key.start()
    ctrl.wake_listener.start()

    pressed = False
    click_pos: list[int] | None = None
    last_minute = -1

    try:
        while not app.need_exit() and not ctrl._exit_requested:
            clicked = False
            tp = ts.read()
            if tp[2]:
                pressed = True
                click_pos = list(tp[0:2])
            elif pressed:
                clicked = True
                pressed = False

            if clicked and click_pos is not None:
                target = hitmap.hit_test(click_pos)
                if target is not None:
                    ctrl.handle_action(target.action, target.payload)

            now_mono = pytime.monotonic()
            screen_awake, active_tab, privacy_mode, voice_open, has_confirm = ctrl.store.ui_loop_flags()
            if (
                screen_awake
                and not voice_open
                and not has_confirm
                and ctrl.standby_timeout_s > 0
                and (now_mono - ctrl.last_interaction_ts) >= ctrl.standby_timeout_s
            ):
                ctrl.store.set_screen_awake(False)
                screen_awake = False

            cur_min = datetime.now().minute
            if cur_min != last_minute:
                last_minute = cur_min
                ctrl.store.mark_dirty()

            cam_frame = (
                ctrl.vision.get_latest_preview_frame()
                if (screen_awake and active_tab == 2 and not privacy_mode)
                else None
            )
            if ctrl.store.consume_dirty() or cam_frame is not None:
                snap = ctrl.store.snapshot()
                render_app_frame(frame_img, snap, ctrl.cfg, hitmap, cam_frame=cam_frame, assets=assets)
                disp.show(frame_img)

            time.sleep(0.03 if cam_frame is not None else 0.05)
    finally:
        if web_server is not None:
            web_server.stop()
        ctrl.wake_listener.stop()
        func_key.stop()
        ctrl.watchdog.stop()
        ctrl.vision.stop()
        ctrl.close()
        ctrl.ha.stop()
        ctrl.fill_light.cleanup()
        ctrl.state_led.cleanup()
        busy.release()
        signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    run_app()
