"""Agent tool schemas, execution dispatch, and high-risk action confirmation gate."""
import logging
import time
from typing import Any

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
                on=bool(params.get("on", True)),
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
            scene_id = str(params["scene_id"])
            res = self.ha.trigger_scene(scene_id)
            if res.get("ok"):
                self.bus.publish("scene.triggered", {"scene_id": scene_id})
            return res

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
