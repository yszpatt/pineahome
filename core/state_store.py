"""Thread-safe single source of truth for PineaHome UI and runtime services."""
from collections import deque
from copy import deepcopy
import threading
import time
from typing import Any, Callable


def _scene_for_arming_mode(cfg: dict[str, Any], arming_mode: str) -> str:
    mode = str(arming_mode or "").strip().lower()
    if not mode:
        return ""
    scene_map = (cfg.get("vision", {}).get("monitor", {}) or {}).get("scene_arming_map", {})
    if isinstance(scene_map, dict):
        for scene_id, mapped in scene_map.items():
            if str(mapped or "").strip().lower() == mode:
                return str(scene_id).strip()
    return ""


class StateStore:
    """Central state container shared across HA sync, vision, voice, watchdog, and UI."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        dev_cfg = cfg.get("device", {})
        vision_rules = cfg.get("vision", {}).get("rules", {})

        self._lock = threading.RLock()
        self.dirty = threading.Event()
        self.dirty.set()

        self.ha_connected: bool = False
        self.ha_mode: str = "unconfigured" if not cfg.get("home_assistant", {}).get("token") else "connecting"
        self.ha_error: str = ""
        self.entities: dict[str, dict[str, Any]] = {}

        self.privacy_mode: bool = False
        self.fill_light_duty: int = 0
        self.led_mode: str = "activity"
        self.screen_awake: bool = True
        self.active_tab: int = 0
        self.selected_room: str = dev_cfg.get("default_room", "living_room")
        self.active_device_sheet: str | None = None
        init_arming = str(
            (cfg.get("vision", {}).get("monitor", {}) or {}).get("arming_mode", "home")
            or "home"
        ).strip().lower()
        self.active_scene: str = _scene_for_arming_mode(cfg, init_arming)
        self.last_scene_result: dict[str, Any] | None = None

        self.vision_status: dict[str, Any] = {
            "active": False,
            "mode": "init",  # init | npu | motion | privacy | error
            "fps": 0.0,
            "person_present": False,
            "pet_present": False,
            "motion_score": 0.0,
            "mean_luma": 0.0,
            "luma_delta": 0.0,
            "motion_triggered": False,
            "motion_settled": False,
            "arming_mode": str(
                (cfg.get("vision", {}).get("monitor", {}) or {}).get("arming_mode", "home")
                or "home"
            ).strip().lower(),
            "away_pending": False,
            "no_person_elapsed_s": 0.0,
            "auto_leave_remaining_s": None,
            "auto_leave_paused_reason": "",
            "post_leave_guard_remaining_s": 0.0,
            "mode_changed_at": 0.0,
            "detections": [],
            "last_summary": "等待客厅画面检测...",
            "last_vlm_summary": "",
            "last_event_ts": 0.0,
            "rules": {
                rid: bool(rcfg.get("enabled", False))
                for rid, rcfg in vision_rules.items()
            },
            "vlm_calls_today": 0,
            "vlm_budget": int(cfg.get("ai", {}).get("daily_vlm_budget", 100)),
        }

        self.voice_status: dict[str, Any] = {
            "open": False,
            "phase": "idle",  # idle | listening | recognizing | thinking | speaking | error
            "mic_db": -60.0,
            "transcript": "",
            "reply": "",
            "error": "",
        }

        self.alerts: deque[dict[str, Any]] = deque(maxlen=20)
        self.active_toast: dict[str, Any] | None = None
        self.pending_confirm: dict[str, Any] | None = None
        self._privacy_listeners: list[Callable[[bool], None]] = []

        self.health: dict[str, Any] = {
            "cpu_pct": 0.0,
            "soc_temp": 0.0,
            "ram_pct": 0.0,
            "ram_str": "-/-",
            "cmm_pct": 0.0,
            "cmm_str": "-/-",
            "disk_pct": 0.0,
            "bat_v": 0.0,
            "bat_pct": "-",
            "wlan_ip": "-",
            "throttled": False,
            "degrade_tier": "lan_only",  # online | lan_only | offline
            "ts": 0.0,
        }

    def mark_dirty(self) -> None:
        self.dirty.set()

    def consume_dirty(self) -> bool:
        if self.dirty.is_set():
            self.dirty.clear()
            return True
        return False

    # ---------------- HA state ----------------
    @property
    def arming_mode(self) -> str:
        with self._lock:
            mode = str(self.vision_status.get("arming_mode", "home") or "home").strip().lower()
            return mode if mode in ("home", "away", "night") else "home"

    def set_ha_connection(self, connected: bool, mode: str, error: str = "") -> None:
        with self._lock:
            self.ha_connected = connected
            self.ha_mode = mode
            self.ha_error = error
        self.mark_dirty()

    def replace_entities(self, states: list[dict[str, Any]]) -> None:
        with self._lock:
            self.entities = {
                s["entity_id"]: deepcopy(s)
                for s in states
                if isinstance(s, dict) and s.get("entity_id")
            }
        self.mark_dirty()

    def upsert_entity(self, state_obj: dict[str, Any]) -> None:
        eid = state_obj.get("entity_id") if isinstance(state_obj, dict) else None
        if not eid:
            return
        with self._lock:
            self.entities[eid] = deepcopy(state_obj)
        self.mark_dirty()

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        with self._lock:
            val = self.entities.get(entity_id)
            return deepcopy(val) if val is not None else None

    def snapshot_entities(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return deepcopy(self.entities)

    def is_ha_connected(self) -> bool:
        with self._lock:
            return bool(self.ha_connected)

    def status_summary(self, max_alerts: int = 10) -> dict[str, Any]:
        """Return lightweight runtime telemetry without deep-copying all HA entities."""
        with self._lock:
            alerts = [dict(a) for a in list(self.alerts)[: max(0, int(max_alerts))]]
            return {
                "ha_connected": self.ha_connected,
                "ha_mode": self.ha_mode,
                "ha_error": self.ha_error,
                "entity_count": len(self.entities),
                "privacy_mode": self.privacy_mode,
                "fill_light_duty": self.fill_light_duty,
                "led_mode": self.led_mode,
                "screen_awake": self.screen_awake,
                "active_tab": self.active_tab,
                "selected_room": self.selected_room,
                "active_scene": self.active_scene,
                "last_scene_result": deepcopy(self.last_scene_result),
                "vision_status": deepcopy(self.vision_status),
                "voice_status": dict(self.voice_status),
                "health": dict(self.health),
                "alerts": alerts,
            }

    def list_entities_compact(
        self,
        domain: str = "",
        query: str = "",
        protected_fn: Callable[[str], str | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Return sorted concise metadata for cached HA entities."""
        dom_filter = domain.strip().lower()
        q_filter = query.strip().lower()
        out: list[dict[str, Any]] = []
        with self._lock:
            for eid, st in self.entities.items():
                dom = eid.split(".", 1)[0].lower() if "." in eid else ""
                if dom_filter and dom != dom_filter:
                    continue
                attrs = st.get("attributes") if isinstance(st, dict) else None
                attrs_dict = attrs if isinstance(attrs, dict) else {}
                fname = str(attrs_dict.get("friendly_name") or eid)
                if q_filter and q_filter not in eid.lower() and q_filter not in fname.lower():
                    continue
                out.append(
                    {
                        "entity_id": eid,
                        "domain": dom,
                        "state": str(st.get("state", "unknown")) if isinstance(st, dict) else "unknown",
                        "friendly_name": fname,
                        "unit": str(attrs_dict.get("unit_of_measurement") or ""),
                        "device_class": str(attrs_dict.get("device_class") or ""),
                        "protected": bool(protected_fn(eid)) if protected_fn is not None else False,
                    }
                )
        out.sort(key=lambda item: item["entity_id"])
        return out

    def sync_config_state(
        self,
        cfg: dict[str, Any],
        *,
        preserve_runtime_arming: bool = True,
    ) -> None:
        """Synchronize store configuration-derived fields after hot reload."""
        dev_cfg = cfg.get("device", {})
        vision_rules = cfg.get("vision", {}).get("rules", {})
        room_ids = [
            str(r.get("id"))
            for r in (cfg.get("rooms") or [])
            if isinstance(r, dict) and r.get("id")
        ]
        with self._lock:
            self.vision_status["vlm_budget"] = int(cfg.get("ai", {}).get("daily_vlm_budget", 100))
            self.vision_status["rules"] = {
                rid: bool(rcfg.get("enabled", False))
                for rid, rcfg in vision_rules.items()
            }
            cur_arming = str(self.vision_status.get("arming_mode") or "").strip().lower()
            if not (preserve_runtime_arming and cur_arming in ("home", "away", "night")):
                monitor_cfg = cfg.get("vision", {}).get("monitor", {})
                arming = str((monitor_cfg or {}).get("arming_mode", "home") or "home").strip().lower()
                if arming in ("home", "away", "night"):
                    self.vision_status["arming_mode"] = arming
            scene_ids = {
                str(s.get("id")).strip()
                for s in (cfg.get("scenes") or [])
                if isinstance(s, dict) and str(s.get("id") or "").strip()
            }
            if not self.active_scene or (scene_ids and self.active_scene not in scene_ids):
                self.active_scene = _scene_for_arming_mode(cfg, self.vision_status["arming_mode"])
            if room_ids and self.selected_room not in room_ids:
                default_rid = str(dev_cfg.get("default_room", "")).strip()
                self.selected_room = default_rid if default_rid in room_ids else room_ids[0]
            if not self.ha_connected and not cfg.get("home_assistant", {}).get("token"):
                self.ha_mode = "unconfigured"
        self.mark_dirty()

    # ---------------- Device & UI state ----------------
    def add_privacy_listener(self, listener: Callable[[bool], None]) -> None:
        with self._lock:
            if listener not in self._privacy_listeners:
                self._privacy_listeners.append(listener)

    def set_privacy_mode(self, enabled: bool) -> None:
        with self._lock:
            self.privacy_mode = bool(enabled)
            if self.privacy_mode:
                self.vision_status["active"] = False
                self.vision_status["mode"] = "privacy"
                self.vision_status["detections"] = []
                self.vision_status["fps"] = 0.0
            listeners = list(self._privacy_listeners)
            mode_val = self.privacy_mode
        self.mark_dirty()
        for listener in listeners:
            try:
                listener(mode_val)
            except Exception:
                pass

    def set_fill_light_duty(self, duty: int) -> None:
        with self._lock:
            self.fill_light_duty = max(0, min(100, int(duty)))
        self.mark_dirty()

    def set_led_mode(self, mode: str) -> None:
        with self._lock:
            self.led_mode = mode
        self.mark_dirty()

    def set_screen_awake(self, awake: bool) -> None:
        with self._lock:
            self.screen_awake = bool(awake)
            if not self.screen_awake:
                self.active_device_sheet = None
        self.mark_dirty()

    def set_active_tab(self, tab_idx: int) -> None:
        with self._lock:
            self.active_tab = int(tab_idx)
            self.active_device_sheet = None
        self.mark_dirty()

    def set_selected_room(self, room_id: str) -> None:
        with self._lock:
            self.selected_room = room_id
            self.active_device_sheet = None
        self.mark_dirty()

    def set_active_device_sheet(self, entity_id: str | None) -> None:
        with self._lock:
            self.active_device_sheet = entity_id
        self.mark_dirty()

    def set_active_scene(self, scene_id: str, result: dict[str, Any] | None = None) -> None:
        with self._lock:
            self.active_scene = str(scene_id or "").strip()
            if result is not None:
                self.last_scene_result = deepcopy(result)
        self.mark_dirty()

    # ---------------- Vision & Voice ----------------
    def is_privacy_mode(self) -> bool:
        with self._lock:
            return bool(self.privacy_mode)

    def is_screen_awake(self) -> bool:
        with self._lock:
            return bool(self.screen_awake)

    def is_voice_open(self) -> bool:
        with self._lock:
            return bool(self.voice_status.get("open"))

    def vision_loop_flags(self) -> tuple[bool, bool, bool, bool]:
        """Fast O(1) read for the vision loop without deep-copying HA entities."""
        with self._lock:
            return (
                bool(self.privacy_mode),
                bool(self.screen_awake),
                bool(self.health.get("throttled", False)),
                bool(self.voice_status.get("open", False)),
            )

    def get_vision_field(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return deepcopy(self.vision_status.get(key, default))

    def update_vision(self, **fields: Any) -> None:
        visible_keys = {
            "arming_mode",
            "mode",
            "active",
            "person_present",
            "pet_present",
            "last_summary",
            "away_pending",
            "auto_leave_paused_reason",
        }
        changed_visible = False
        changed_any = False
        with self._lock:
            for k, v in fields.items():
                if k == "rules" and isinstance(v, dict):
                    if any(self.vision_status["rules"].get(rk) != rv for rk, rv in v.items()):
                        self.vision_status["rules"].update(v)
                        changed_any = True
                        changed_visible = True
                else:
                    if self.vision_status.get(k) != v:
                        self.vision_status[k] = deepcopy(v)
                        changed_any = True
                        if k in visible_keys:
                            changed_visible = True
            should_dirty = changed_any and (
                changed_visible or (self.screen_awake and self.active_tab == 2)
            )
        if should_dirty:
            self.mark_dirty()

    def set_rule_enabled(self, rule_id: str, enabled: bool) -> None:
        with self._lock:
            self.vision_status["rules"][rule_id] = bool(enabled)
        self.mark_dirty()

    def update_voice(self, **fields: Any) -> None:
        with self._lock:
            self.voice_status.update(fields)
        self.mark_dirty()

    # ---------------- Alerts & Confirmations ----------------
    def push_alert(
        self,
        title: str,
        message: str,
        severity: str = "info",
        ttl_s: float = 8.0,
        source: str = "system",
    ) -> dict[str, Any]:
        now = time.time()
        entry = {
            "id": f"al_{time.time_ns()}",
            "title": title,
            "message": message,
            "severity": severity,
            "source": source,
            "ts": now,
            "expires_at": now + max(1.0, float(ttl_s)),
        }
        with self._lock:
            self.alerts.appendleft(entry)
            self.active_toast = dict(entry)
        self.mark_dirty()
        return entry

    def dismiss_toast(self) -> None:
        with self._lock:
            self.active_toast = None
        self.mark_dirty()

    def set_pending_confirm(self, confirm_payload: dict[str, Any] | None) -> None:
        with self._lock:
            self.pending_confirm = deepcopy(confirm_payload) if confirm_payload else None
        self.mark_dirty()

    def get_pending_confirm(self) -> dict[str, Any] | None:
        with self._lock:
            return deepcopy(self.pending_confirm) if self.pending_confirm else None

    # ---------------- Health ----------------
    def update_health(self, health_data: dict[str, Any]) -> None:
        with self._lock:
            self.health.update(health_data)
        self.mark_dirty()

    def ui_loop_flags(self) -> tuple[bool, int, bool, bool, bool]:
        """Fast O(1) lock read for the UI loop without deep-copying all HA entities."""
        toast_expired = False
        with self._lock:
            if self.active_toast and time.time() >= float(self.active_toast.get("expires_at", 0.0)):
                self.active_toast = None
                toast_expired = True
            flags = (
                self.screen_awake,
                self.active_tab,
                self.privacy_mode,
                bool(self.voice_status.get("open")),
                self.pending_confirm is not None,
            )
        if toast_expired:
            self.mark_dirty()
        return flags

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe shallow/deep copy suitable for rendering a UI frame."""
        now = time.time()
        with self._lock:
            toast = self.active_toast
            if toast is not None and now > float(toast.get("expires_at", 0.0)):
                self.active_toast = None
                toast = None
            return {
                "ha_connected": self.ha_connected,
                "ha_mode": self.ha_mode,
                "ha_error": self.ha_error,
                "entities": deepcopy(self.entities),
                "privacy_mode": self.privacy_mode,
                "fill_light_duty": self.fill_light_duty,
                "led_mode": self.led_mode,
                "screen_awake": self.screen_awake,
                "active_tab": self.active_tab,
                "selected_room": self.selected_room,
                "active_device_sheet": self.active_device_sheet,
                "active_scene": self.active_scene,
                "last_scene_result": deepcopy(self.last_scene_result),
                "vision_status": deepcopy(self.vision_status),
                "voice_status": deepcopy(self.voice_status),
                "alerts": list(self.alerts),
                "active_toast": deepcopy(toast) if toast else None,
                "pending_confirm": deepcopy(self.pending_confirm) if self.pending_confirm else None,
                "health": deepcopy(self.health),
            }
