"""Agent tool schemas, execution dispatch, and high-risk action confirmation gate."""
import logging
import re
import time
from typing import Any

from core.alert_dispatcher import is_quiet_now
from core.event_bus import EventBus
from core.state_store import StateStore
from ha.client import HomeAssistantClient

logger = logging.getLogger(__name__)

HIGH_RISK_DOMAINS = frozenset({"lock", "alarm_control_panel"})
HIGH_RISK_SERVICES = frozenset({"unlock", "open", "alarm_disarm"})

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ha_get_states",
            "description": "获取指定房间或实体的最新智能家居状态",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "description": "可选的 HA entity_id"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ha_control_light",
            "description": "控制灯光开关或亮度百分比",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "on": {"type": "boolean"},
                    "brightness_pct": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["entity_id", "on"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ha_control_climate",
            "description": "控制空调模式或设定温度",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "hvac_mode": {"type": "string", "enum": ["off", "cool", "heat", "dry", "fan_only", "auto"]},
                    "temperature": {"type": "number"},
                },
                "required": ["entity_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ha_control_cover",
            "description": "控制电动窗帘开/停/关",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string"},
                    "action": {"type": "string", "enum": ["open", "stop", "close"]},
                },
                "required": ["entity_id", "action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ha_trigger_scene",
            "description": "触发 Home Assistant 场景（回家、离家、观影、睡眠等）",
            "parameters": {
                "type": "object",
                "properties": {
                    "scene_id": {"type": "string"},
                },
                "required": ["scene_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ha_call_service",
            "description": "调用通用 Home Assistant 服务（门锁解锁等高危操作需要二次确认）",
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "service": {"type": "string"},
                    "entity_id": {"type": "string"},
                    "data": {"type": "object"},
                },
                "required": ["domain", "service"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "device_set_privacy_mode",
            "description": "开启或关闭松果CAM硬件级隐私模式（关闭摄像头并释放NPU）",
            "parameters": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                },
                "required": ["enabled"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "device_set_fill_light",
            "description": "调节松果CAM正面补光灯亮度（0关闭，1-100百分比）",
            "parameters": {
                "type": "object",
                "properties": {
                    "duty": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["duty"],
            },
        },
    },
]


def _norm_match_text(text: str) -> str:
    """Normalize text for resilient keyword matching (handles spaces like '沙发  灯')."""
    return re.sub(r"\s+", "", str(text or "")).lower()


def _coerce_bool_param(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("false", "0", "off", "no", "关", "关闭"):
            return False
        if low in ("true", "1", "on", "yes", "开", "打开"):
            return True
    return default


def is_high_risk_action(domain: str, service: str, entity_id: str = "") -> bool:
    dom = (domain or "").strip().lower()
    if not dom and "." in entity_id:
        dom = entity_id.split(".", 1)[0].strip().lower()
    svc = (service or "").strip().lower()
    return dom in HIGH_RISK_DOMAINS and svc in HIGH_RISK_SERVICES


class HAToolExecutor:
    """Executes Home Assistant and terminal hardware tools with safety confirmation."""

    def __init__(
        self,
        ha_client: HomeAssistantClient,
        state_store: StateStore,
        cfg: dict[str, Any],
        event_bus: EventBus,
        fill_light: Any = None,
    ) -> None:
        self.ha = ha_client
        self.store = state_store
        self.cfg = cfg
        self.bus = event_bus
        self.fill_light = fill_light

    def _find_scene_config(self, scene_id: str) -> dict[str, Any] | None:
        target = str(scene_id or "").strip()
        if not target:
            return None
        for sc in self.cfg.get("scenes") or []:
            if isinstance(sc, dict) and str(sc.get("id", "")).strip() == target:
                return sc
        return None

    def _resolve_scene_action_entity(self, action: dict[str, Any]) -> tuple[str, str]:
        explicit_eid = str(action.get("entity_id", "") or "").strip()
        if explicit_eid:
            return explicit_eid, "explicit"

        raw_kws = action.get("match_keywords") or []
        keywords = [_norm_match_text(k) for k in raw_kws if _norm_match_text(k)]
        if not keywords:
            return "", "missing"

        domain = str(action.get("domain", "") or "").strip().lower()
        for room in self.cfg.get("rooms") or []:
            if not isinstance(room, dict):
                continue
            for dev in room.get("devices") or []:
                if not isinstance(dev, dict):
                    continue
                dev_eid = str(dev.get("entity_id", "") or "").strip()
                if not dev_eid:
                    continue
                dev_dom = dev_eid.split(".", 1)[0].lower() if "." in dev_eid else str(dev.get("type", "") or "").lower()
                if domain and dev_dom != domain:
                    continue
                if self.ha.is_protected(dev_eid):
                    continue
                haystacks = [_norm_match_text(dev_eid), _norm_match_text(dev.get("name", ""))]
                haystacks.extend(_norm_match_text(a) for a in (dev.get("aliases") or []))
                if any(kw in hs for kw in keywords for hs in haystacks if hs):
                    return dev_eid, "room_match"

        entities = self.store.snapshot_entities()
        for eid in sorted(entities):
            ent_dom = eid.split(".", 1)[0].lower() if "." in eid else ""
            if domain and ent_dom != domain:
                continue
            if self.ha.is_protected(eid):
                continue
            st = entities[eid] or {}
            attrs = st.get("attributes") if isinstance(st, dict) else {}
            fname = attrs.get("friendly_name", "") if isinstance(attrs, dict) else ""
            haystacks = [_norm_match_text(eid), _norm_match_text(fname)]
            if any(kw in hs for kw in keywords for hs in haystacks if hs):
                return eid, "ha_match"

        return "", "missing"

    def _execute_scene_action(self, action: dict[str, Any]) -> dict[str, Any]:
        domain = str(action.get("domain", "") or "").strip().lower()
        service = str(action.get("service", "") or "").strip().lower()
        label = str(action.get("name") or action.get("entity_id") or "目标设备").strip()
        if service == "turn_on":
            action_verb = "打开"
        elif service == "turn_off":
            action_verb = "关闭"
        else:
            action_verb = f"{domain}.{service}" if domain else service

        target_eid, match_source = self._resolve_scene_action_entity(action)
        if not target_eid:
            return {
                "ok": False,
                "status": "unconfigured",
                "entity_id": "",
                "domain": domain,
                "service": service,
                "name": label,
                "match_source": match_source,
                "error": "target_not_found",
                "message": f"未配置或未匹配到{label}实体",
            }

        target_dom = target_eid.split(".", 1)[0].lower() if "." in target_eid else ""
        if not domain:
            domain = target_dom or "homeassistant"

        blocked = self.ha.is_protected(target_eid)
        if blocked:
            logger.warning("Blocked scene action %s.%s on protected entity %s", domain, service, target_eid)
            return {
                "ok": False,
                "status": "protected",
                "entity_id": target_eid,
                "domain": domain,
                "service": service,
                "name": label,
                "match_source": match_source,
                "error": "protected_entity",
                "message": f"{label}({target_eid})在保护清单中，已拦截{action_verb}",
            }

        if (
            domain in HIGH_RISK_DOMAINS
            or target_dom in HIGH_RISK_DOMAINS
            or is_high_risk_action(domain, service, target_eid)
        ):
            logger.warning("Blocked high-risk scene action %s.%s on %s", domain, service, target_eid)
            return {
                "ok": False,
                "status": "blocked_high_risk",
                "entity_id": target_eid,
                "domain": domain,
                "service": service,
                "name": label,
                "match_source": match_source,
                "error": "high_risk_blocked",
                "message": f"场景规则禁止自动操作高危设备：{target_eid}",
            }

        cached = self.store.get_entity(target_eid)
        cached_state = (
            str(cached.get("state", "")).strip().lower() if isinstance(cached, dict) else ""
        )
        if cached is not None and cached_state in ("unavailable", "unknown"):
            return {
                "ok": False,
                "status": "unavailable",
                "entity_id": target_eid,
                "domain": domain,
                "service": service,
                "name": label,
                "match_source": match_source,
                "error": "entity_unavailable",
                "message": f"{label}({target_eid})当前离线({cached_state})，跳过{action_verb}",
            }

        svc_data = {
            k: v
            for k, v in (action.get("data") or {}).items()
            if k not in ("area_id", "device_id", "entity_id")
        }
        svc_data["entity_id"] = target_eid
        call_res = self.ha.call_service(domain, service, svc_data)
        if call_res.get("ok"):
            return {
                "ok": True,
                "status": "ok",
                "entity_id": target_eid,
                "domain": domain,
                "service": service,
                "name": label,
                "match_source": match_source,
                "message": f"已{action_verb}{label}",
            }

        err = str(call_res.get("error") or "failed")
        status = (
            "protected"
            if err == "protected_entity"
            else ("unconfigured" if err == "unconfigured" else "error")
        )
        return {
            "ok": False,
            "status": status,
            "entity_id": target_eid,
            "domain": domain,
            "service": service,
            "name": label,
            "match_source": match_source,
            "error": err,
            "message": str(call_res.get("message") or f"{action_verb}{label}失败({err})"),
        }

    @staticmethod
    def _is_light_turn_on_action(action: dict[str, Any]) -> bool:
        svc = str(action.get("service", "") or "").strip().lower()
        if svc != "turn_on":
            return False
        domain = str(action.get("domain", "") or "").strip().lower()
        if not domain:
            eid = str(action.get("entity_id", "") or "").strip()
            domain = eid.split(".", 1)[0].lower() if "." in eid else ""
        return domain == "light"

    def _execute_trigger_scene(self, scene_id: str, source: str = "tool") -> dict[str, Any]:
        sc = self._find_scene_config(scene_id)
        scene_name = str((sc or {}).get("name") or scene_id)
        scene_map = (self.cfg.get("vision", {}).get("monitor", {}) or {}).get("scene_arming_map", {})
        mapped_arming = (
            str(scene_map.get(scene_id, "") or "").strip().lower()
            if isinstance(scene_map, dict)
            else ""
        )
        has_configured_actions = any(
            isinstance(a, dict) for a in ((sc or {}).get("actions") or [])
        )
        enabled_actions = [
            a
            for a in ((sc or {}).get("actions") or [])
            if isinstance(a, dict) and a.get("enabled", True)
        ]
        schedule_cfg = (self.cfg.get("vision", {}) or {}).get("schedule", {}) or {}
        monitor_cfg = (self.cfg.get("vision", {}) or {}).get("monitor", {}) or {}
        current_arming = str(monitor_cfg.get("arming_mode", "") or "").strip().lower() or "-"
        is_vision = str(source or "").strip().lower().startswith("vision")
        quiet_skip = is_vision and is_quiet_now(schedule_cfg)

        action_results: list[dict[str, Any]] = []
        for act in enabled_actions:
            if quiet_skip and self._is_light_turn_on_action(act):
                label = str(act.get("name") or act.get("entity_id") or "目标设备").strip()
                domain = str(act.get("domain", "") or "").strip().lower()
                eid = str(act.get("entity_id", "") or "").strip()
                if not domain and "." in eid:
                    domain = eid.split(".", 1)[0].lower()
                action_results.append(
                    {
                        "ok": False,
                        "status": "quiet_skipped",
                        "entity_id": eid,
                        "domain": domain or "light",
                        "service": "turn_on",
                        "name": label,
                        "match_source": "quiet_hours",
                        "error": "quiet_hours_skipped",
                        "message": f"静音时段跳过自动开灯：{label}",
                    }
                )
                continue
            action_results.append(self._execute_scene_action(act))

        ha_scene_exists = self.store.get_entity(scene_id) is not None
        force_ha_scene = bool((sc or {}).get("call_ha_scene", False))
        if has_configured_actions:
            should_call_ha_scene = ha_scene_exists or force_ha_scene
        else:
            should_call_ha_scene = (
                ha_scene_exists
                or force_ha_scene
                or not mapped_arming
                or self.ha.configured
            )

        ha_scene_called = False
        ha_scene_res: dict[str, Any] | None = None
        if should_call_ha_scene:
            ha_scene_called = True
            ha_scene_res = self.ha.trigger_scene(scene_id)

        warnings = [str(r.get("message") or "") for r in action_results if not r.get("ok")]
        actions_ok = all(bool(r.get("ok")) for r in action_results)
        has_local_binding = bool(enabled_actions or mapped_arming)
        if has_local_binding:
            scene_ok = True
            if ha_scene_called and ha_scene_res is not None and not ha_scene_res.get("ok"):
                err_txt = str(ha_scene_res.get("message") or ha_scene_res.get("error") or "ha_scene_failed")
                warnings.append(f"HA场景调用失败：{err_txt}")
        else:
            scene_ok = bool((ha_scene_res or {}).get("ok", False))

        partial = bool(scene_ok and warnings)
        mode_tag = f"{scene_name}({mapped_arming})" if mapped_arming else scene_name
        if not scene_ok:
            err_txt = str(
                (ha_scene_res or {}).get("message")
                or (ha_scene_res or {}).get("error")
                or "scene_failed"
            )
            summary_msg = f"触发{mode_tag}失败：{err_txt}"
        elif warnings:
            summary_msg = f"已切换{mode_tag}，但" + "；".join(warnings)
        elif action_results:
            summary_msg = f"已切换{mode_tag}：" + "、".join(
                str(r.get("message") or "") for r in action_results
            )
        else:
            summary_msg = f"已切换{mode_tag}"

        actions_log = (
            ", ".join(
                f"{r['domain']}.{r['service']}({r['entity_id'] or 'unconfigured'})={r['status']}"
                for r in action_results
            )
            or "none"
        )
        ha_scene_log = (
            "skipped"
            if not ha_scene_called
            else ("ok" if (ha_scene_res or {}).get("ok") else str((ha_scene_res or {}).get("error") or "failed"))
        )
        log_fn = logger.warning if (not scene_ok or warnings) else logger.info
        log_fn(
            "[scene] scene=%s(%s) source=%s quiet_vision=%s arming=%s arming_mode=%s ha_scene=%s actions=[%s] msg=%s",
            scene_id,
            scene_name,
            source,
            "true" if quiet_skip else "false",
            mapped_arming or "-",
            current_arming,
            ha_scene_log,
            actions_log,
            summary_msg,
        )

        result: dict[str, Any] = {
            "ok": scene_ok,
            "scene_id": scene_id,
            "scene_name": scene_name,
            "source": source,
            "arming_mode": mapped_arming,
            "ha_scene_called": ha_scene_called,
            "actions": action_results,
            "actions_ok": actions_ok,
            "partial": partial,
            "warnings": warnings,
            "message": summary_msg,
        }
        if not scene_ok:
            result["error"] = str((ha_scene_res or {}).get("error") or "scene_failed")
        else:
            self.bus.publish("scene.triggered", dict(result))
        return result

    def execute(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        params = dict(args or {})

        if tool_name == "ha_get_states":
            eid = params.get("entity_id")
            if eid:
                st = self.store.get_entity(str(eid))
                if st is None and self.ha.configured:
                    st = self.ha.get_state(str(eid))
                return {"ok": True, "state": st}
            return {"ok": True, "entities": self.store.snapshot_entities()}

        if tool_name == "ha_control_light":
            return self.ha.set_light(
                entity_id=str(params["entity_id"]),
                on=_coerce_bool_param(params.get("on", True), True),
                brightness_pct=params.get("brightness_pct"),
            )

        if tool_name == "ha_control_climate":
            return self.ha.set_climate(
                entity_id=str(params["entity_id"]),
                hvac_mode=params.get("hvac_mode"),
                temperature=params.get("temperature"),
            )

        if tool_name == "ha_control_cover":
            return self.ha.control_cover(
                entity_id=str(params["entity_id"]),
                action=str(params["action"]),
            )

        if tool_name == "ha_trigger_scene":
            scene_id = str(params["scene_id"]).strip()
            source = str(params.get("source") or "tool").strip() or "tool"
            return self._execute_trigger_scene(scene_id, source=source)

        if tool_name == "ha_call_service":
            domain = str(params["domain"])
            service = str(params["service"])
            entity_id = str(params.get("entity_id", ""))
            svc_data = dict(params.get("data") or {})
            if entity_id and "entity_id" not in svc_data:
                svc_data["entity_id"] = entity_id

            if not confirmed and is_high_risk_action(domain, service, entity_id):
                confirm_id = f"cfm_{int(time.time() * 1000)}"
                label = f"{domain}.{service}" + (f" ({entity_id})" if entity_id else "")
                pending = {
                    "confirm_id": confirm_id,
                    "tool_name": tool_name,
                    "args": params,
                    "title": "高危操作确认",
                    "message": f"即将执行高危控制：{label}，请在屏幕点击确认。",
                    "created_at": time.time(),
                }
                self.store.set_pending_confirm(pending)
                self.bus.publish("confirm.request", pending)
                return {
                    "ok": False,
                    "status": "needs_confirmation",
                    "confirm_id": confirm_id,
                    "message": pending["message"],
                }

            return self.ha.call_service(domain, service, svc_data)

        if tool_name == "device_set_privacy_mode":
            enabled = bool(params["enabled"])
            self.store.set_privacy_mode(enabled)
            self.bus.publish("device.privacy_changed", {"enabled": enabled})
            return {"ok": True, "privacy_mode": enabled}

        if tool_name == "device_set_fill_light":
            duty = max(0, min(100, int(params["duty"])))
            if self.fill_light is not None:
                duty = self.fill_light.set_duty(duty)
            self.store.set_fill_light_duty(duty)
            self.bus.publish("device.fill_light_changed", {"duty": duty})
            return {"ok": True, "duty": duty}

        return {"ok": False, "error": f"Unknown tool: {tool_name}"}

    def confirm_pending(self, confirm_id: str, approved: bool) -> dict[str, Any]:
        pending = self.store.get_pending_confirm()
        if not pending or pending.get("confirm_id") != confirm_id:
            return {"ok": False, "error": "confirmation not found or expired"}

        self.store.set_pending_confirm(None)
        if not approved:
            self.bus.publish("confirm.resolved", {"confirm_id": confirm_id, "approved": False})
            return {"ok": False, "status": "cancelled", "message": "已取消高危操作"}

        res = self.execute(
            tool_name=str(pending["tool_name"]),
            args=pending.get("args") or {},
            confirmed=True,
        )
        self.bus.publish("confirm.resolved", {"confirm_id": confirm_id, "approved": True, "result": res})
        return res
