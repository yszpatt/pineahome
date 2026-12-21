"""Home Assistant REST + WebSocket client with automatic polling fallback."""
import asyncio
import fnmatch
import json
import logging
import threading
import time as pytime
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests

from core.event_bus import EventBus
from core.state_store import StateStore

logger = logging.getLogger(__name__)


def _to_ws_url(http_url: str) -> str:
    parsed = urlparse(http_url.rstrip("/"))
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    path = f"{parsed.path.rstrip('/')}/api/websocket"
    return urlunparse((ws_scheme, parsed.netloc, path, "", "", ""))


class HomeAssistantClient:
    """Thread-safe Home Assistant client supporting REST controls and WS/polling state sync."""

    def __init__(
        self,
        cfg: dict[str, Any],
        event_bus: EventBus,
        state_store: StateStore,
        session: requests.Session | None = None,
    ) -> None:
        ha_cfg = cfg.get("home_assistant", {})
        self.base_url = str(ha_cfg.get("url", "http://192.168.9.28:8123")).rstrip("/")
        self.token = str(ha_cfg.get("token", "")).strip()
        self.ws_enabled = bool(ha_cfg.get("ws_enabled", True))
        self.poll_interval_s = max(1.0, float(ha_cfg.get("poll_interval_s", 5.0)))
        self.timeout_s = max(0.5, float(ha_cfg.get("timeout_s", 4.0)))
        self.notify_service = str(ha_cfg.get("notify_service", "")).strip()
        self.protected_entities: tuple[str, ...] = tuple(
            str(x).strip().lower()
            for x in ha_cfg.get("protected_entities", [])
            if str(x).strip()
        )

        self.bus = event_bus
        self.store = state_store
        self.session = session or requests.Session()
        if self.token:
            self.session.headers.update(
                {
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                }
            )

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def apply_config(self, cfg: dict[str, Any]) -> bool:
        """Hot-reload HA client settings; return True if URL/token/WS mode changed."""
        ha_cfg = cfg.get("home_assistant", {})
        new_url = str(ha_cfg.get("url", "http://192.168.9.28:8123")).rstrip("/")
        new_token = str(ha_cfg.get("token", "")).strip()
        new_ws = bool(ha_cfg.get("ws_enabled", True))
        reconnect_needed = (
            new_url != self.base_url
            or new_token != self.token
            or new_ws != self.ws_enabled
        )
        self.base_url = new_url
        self.token = new_token
        self.ws_enabled = new_ws
        self.poll_interval_s = max(1.0, float(ha_cfg.get("poll_interval_s", 5.0)))
        self.timeout_s = max(0.5, float(ha_cfg.get("timeout_s", 4.0)))
        self.notify_service = str(ha_cfg.get("notify_service", "")).strip()
        self.protected_entities = tuple(
            str(x).strip().lower()
            for x in ha_cfg.get("protected_entities", [])
            if str(x).strip()
        )
        if self.token:
            self.session.headers.update(
                {
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                }
            )
        else:
            self.session.headers.pop("Authorization", None)
        return reconnect_needed

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.token)

    def is_protected(self, entity_id: str | list[str] | tuple[str, ...] | None) -> str | None:
        if not entity_id or not self.protected_entities:
            return None
        candidates = entity_id if isinstance(entity_id, (list, tuple)) else [entity_id]
        for raw in candidates:
            eid = str(raw or "").strip()
            low = eid.lower()
            if not low:
                continue
            for pat in self.protected_entities:
                if fnmatch.fnmatch(low, pat):
                    return eid
        return None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Connection": "close",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    # ---------------- REST API ----------------
    def ping(self) -> bool:
        if not self.configured:
            self.store.set_ha_connection(False, "unconfigured", "未配置 HA Token")
            return False
        try:
            resp = self.session.get(
                f"{self.base_url}/api/",
                headers=self._headers(),
                timeout=self.timeout_s,
            )
            ok = resp.status_code == 200
            if not ok:
                self.store.set_ha_connection(False, "offline", f"HTTP {resp.status_code}")
            return ok
        except Exception as exc:
            self.store.set_ha_connection(False, "offline", str(exc))
            return False

    def get_states(self) -> list[dict[str, Any]]:
        if not self.configured:
            return []
        resp = self.session.get(
            f"{self.base_url}/api/states",
            headers=self._headers(),
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            self.store.replace_entities(data)
            self.bus.publish("ha.states_refreshed", {"count": len(data)})
            return data
        return []

    def get_state(self, entity_id: str) -> dict[str, Any] | None:
        if not self.configured:
            return self.store.get_entity(entity_id)
        resp = self.session.get(
            f"{self.base_url}/api/states/{entity_id}",
            headers=self._headers(),
            timeout=self.timeout_s,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        obj = resp.json()
        if isinstance(obj, dict):
            self.store.upsert_entity(obj)
            return obj
        return None

    def call_service(
        self,
        domain: str,
        service: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            return {"ok": False, "error": "unconfigured", "message": "未配置 Home Assistant Token"}

        blocked = self.is_protected((data or {}).get("entity_id"))
        if blocked:
            logger.warning("Blocked HA service %s.%s on protected entity %s", domain, service, blocked)
            return {
                "ok": False,
                "error": "protected_entity",
                "message": f"关键设备受保护，已拦截操作：{blocked}",
            }

        url = f"{self.base_url}/api/services/{domain}/{service}"
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = self.session.post(
                    url,
                    headers=self._headers(),
                    json=data or {},
                    timeout=self.timeout_s,
                )
                status = getattr(resp, "status_code", 200)
                if isinstance(status, int) and status >= 500 and attempt == 0:
                    logger.warning("HA service %s.%s returned HTTP %s; retrying once", domain, service, status)
                    pytime.sleep(0.35)
                    continue
                resp.raise_for_status()
                changed = resp.json() if resp.text else []
                if isinstance(changed, list):
                    for st in changed:
                        if isinstance(st, dict) and st.get("entity_id"):
                            self.store.upsert_entity(st)
                self.bus.publish(
                    "ha.service_called",
                    {"domain": domain, "service": service, "data": data or {}},
                )
                return {"ok": True, "changed": changed}
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                if attempt == 0:
                    logger.warning("HA service %s.%s transient error (%s); retrying once", domain, service, exc)
                    pytime.sleep(0.35)
                    continue
            except Exception as exc:
                last_exc = exc
                break
        logger.warning("HA service %s.%s failed: %s", domain, service, last_exc)
        return {"ok": False, "error": str(last_exc)}

    def trigger_scene(self, scene_id: str) -> dict[str, Any]:
        return self.call_service("scene", "turn_on", {"entity_id": scene_id})

    def send_notification(
        self,
        title: str,
        message: str,
        service: str | None = None,
    ) -> dict[str, Any]:
        svc_name = (service or self.notify_service).strip()
        if not svc_name:
            return {"ok": False, "error": "notify_service not configured"}
        if "." in svc_name:
            domain, svc = svc_name.split(".", 1)
        else:
            domain, svc = "notify", svc_name
        return self.call_service(domain, svc, {"title": title, "message": message})

    def fire_webhook(self, webhook_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.base_url or not webhook_id:
            return {"ok": False, "error": "invalid webhook configuration"}
        try:
            resp = self.session.post(
                f"{self.base_url}/api/webhook/{webhook_id}",
                json=payload or {},
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            return {"ok": True, "status_code": resp.status_code}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ---------------- High-level device controls ----------------
    def toggle_entity(self, entity_id: str) -> dict[str, Any]:
        domain = entity_id.split(".", 1)[0] if "." in entity_id else "homeassistant"
        if domain in ("light", "switch", "fan", "input_boolean"):
            return self.call_service(domain, "toggle", {"entity_id": entity_id})
        if domain == "scene":
            return self.trigger_scene(entity_id)
        if domain == "cover":
            cur = self.store.get_entity(entity_id)
            state = (cur or {}).get("state", "closed")
            svc = "close_cover" if state == "open" else "open_cover"
            return self.call_service("cover", svc, {"entity_id": entity_id})
        if domain == "climate":
            cur = self.store.get_entity(entity_id)
            state = (cur or {}).get("state", "off")
            svc = "turn_off" if state != "off" else "turn_on"
            return self.call_service("climate", svc, {"entity_id": entity_id})
        return self.call_service("homeassistant", "toggle", {"entity_id": entity_id})

    def set_light(
        self,
        entity_id: str,
        on: bool = True,
        brightness_pct: int | None = None,
    ) -> dict[str, Any]:
        if not on:
            return self.call_service("light", "turn_off", {"entity_id": entity_id})
        payload: dict[str, Any] = {"entity_id": entity_id}
        if brightness_pct is not None:
            payload["brightness_pct"] = max(1, min(100, int(brightness_pct)))
        return self.call_service("light", "turn_on", payload)

    def set_climate(
        self,
        entity_id: str,
        hvac_mode: str | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        if hvac_mode == "off":
            return self.call_service("climate", "turn_off", {"entity_id": entity_id})
        res: dict[str, Any] = {"ok": True}
        if hvac_mode:
            res = self.call_service(
                "climate",
                "set_hvac_mode",
                {"entity_id": entity_id, "hvac_mode": hvac_mode},
            )
            if not res.get("ok"):
                return res
        if temperature is not None:
            res = self.call_service(
                "climate",
                "set_temperature",
                {"entity_id": entity_id, "temperature": float(temperature)},
            )
        elif not hvac_mode:
            res = self.call_service("climate", "turn_on", {"entity_id": entity_id})
        return res

    def control_cover(self, entity_id: str, action: str) -> dict[str, Any]:
        svc_map = {
            "open": "open_cover",
            "close": "close_cover",
            "stop": "stop_cover",
        }
        svc = svc_map.get(action.lower())
        if not svc:
            return {"ok": False, "error": f"Unsupported cover action: {action}"}
        return self.call_service("cover", svc, {"entity_id": entity_id})

    # ---------------- Background sync (WS + REST polling fallback) ----------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._sync_loop, name="pinea-ha-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)

    def _sync_loop(self) -> None:
        if not self.configured:
            self.store.set_ha_connection(False, "unconfigured", "未配置 HA Token")
            return

        backoff = 1.0
        while not self._stop.is_set():
            ws_mod = None
            if self.ws_enabled:
                try:
                    import websockets  # type: ignore

                    ws_mod = websockets
                except ImportError:
                    ws_mod = None

            if ws_mod is not None:
                try:
                    asyncio.run(self._run_ws_session(ws_mod))
                    backoff = 1.0
                except Exception as exc:
                    logger.warning("HA WebSocket disconnected (%s); falling back to polling", exc)
                    self.store.set_ha_connection(False, "offline", str(exc))

            # Either WS unavailable or disconnected: perform REST refresh cycle
            try:
                self.get_states()
                mode = "polling" if ws_mod is None or not self.ws_enabled else "polling_fallback"
                self.store.set_ha_connection(True, mode, "")
                backoff = 1.0
            except Exception as exc:
                self.store.set_ha_connection(False, "offline", str(exc))
                backoff = min(30.0, backoff * 2.0)

            wait_time = self.poll_interval_s if self.store.is_ha_connected() else backoff
            self._stop.wait(wait_time)

    async def _run_ws_session(self, ws_mod: Any) -> None:
        ws_url = _to_ws_url(self.base_url)
        async with ws_mod.connect(
            ws_url,
            open_timeout=self.timeout_s,
            close_timeout=2.0,
            max_size=4 * 1024 * 1024,
        ) as ws:
            hello = json.loads(await ws.recv())
            if hello.get("type") != "auth_required":
                raise RuntimeError(f"Unexpected HA WS greeting: {hello}")

            await ws.send(json.dumps({"type": "auth", "access_token": self.token}))
            auth_res = json.loads(await ws.recv())
            if auth_res.get("type") != "auth_ok":
                raise PermissionError(f"HA WS auth failed: {auth_res}")

            # Load full snapshot + subscribe to state_changed events
            await ws.send(json.dumps({"id": 1, "type": "get_states"}))
            await ws.send(
                json.dumps({"id": 2, "type": "subscribe_events", "event_type": "state_changed"})
            )
            self.store.set_ha_connection(True, "ws", "")

            while not self._stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "result" and msg.get("id") == 1 and msg.get("success"):
                    res = msg.get("result")
                    if isinstance(res, list):
                        self.store.replace_entities(res)
                elif mtype == "event":
                    ev = msg.get("event", {})
                    if ev.get("event_type") == "state_changed":
                        new_state = ev.get("data", {}).get("new_state")
                        if isinstance(new_state, dict):
                            self.store.upsert_entity(new_state)
                            self.bus.publish("ha.state_changed", new_state)
