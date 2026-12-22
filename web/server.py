"""Zero-bloat stdlib HTTP server for PineaHome Web Configuration Admin."""
from __future__ import annotations

import gzip
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml

from config import (
    APP_DIR,
    DEFAULT_MODELBEST_CFG_DIR,
    DEFAULT_PICOCLAW_DIR,
    SECRET_MASK_SENTINEL,
    VALID_ARMING_MODES,
    get_secret_status,
    load_config,
    sanitize_config_for_api,
    save_local_config,
)
from core.alert_dispatcher import is_quiet_now
from core.watchdog import collect_system_health
from vision.vlm_client import is_cloud_upload_allowed
from voice.tts_router import DEFAULT_PROMPT_TEXTS, VALID_PROMPT_ID_RE
from voice.voxcpm_client import VoxCPMClient, parse_wav_bytes, redact_secret_text
from web.diagnostics import (
    list_available_local_models,
    probe_o5_realtime,
    test_asr_connection,
    test_ha_connection,
    test_llm_connection,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().with_name("static")
MAX_BODY_BYTES = 262_144
MAX_CONCURRENT_REQUESTS = 8
SOCKET_TIMEOUT_S = 10.0

STATIC_ROUTES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

ALLOWED_ACTIONS = frozenset(
    {
        "refresh_ha",
        "toggle_privacy",
        "set_fill_light",
        "enter_standby",
        "wake_screen",
        "manual_vlm_review",
        "toggle_rule",
        "trigger_scene",
        "restart_wake_listener",
        "exit_app",
    }
)


class _StaticAssetCache:
    """Lazy on-demand file reader with mtime-checked gzip + ETag caching."""

    def __init__(self, static_dir: Path) -> None:
        self.static_dir = static_dir
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[int, str, bytes, bytes]] = {}

    def get(self, filename: str) -> tuple[bytes, bytes, str] | None:
        path = (self.static_dir / filename).resolve()
        if self.static_dir.resolve() not in path.parents or not path.is_file():
            return None
        try:
            st = path.stat()
        except OSError:
            return None

        mtime_ns = int(st.st_mtime_ns)
        with self._lock:
            cached = self._cache.get(filename)
            if cached is not None and cached[0] == mtime_ns:
                _, etag, raw, gz = cached
                return raw, gz, etag

        raw = path.read_bytes()
        gz = gzip.compress(raw, compresslevel=6)
        etag = f'"{mtime_ns:x}-{len(raw):x}"'
        with self._lock:
            self._cache[filename] = (mtime_ns, etag, raw, gz)
        return raw, gz, etag


class _BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 16

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], admin: "WebAdminServer") -> None:
        self.admin = admin
        super().__init__(server_address, handler_cls)


class _WebAdminHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 request handler with bounded timeout, closed connections, and auth."""

    protocol_version = "HTTP/1.1"
    timeout = SOCKET_TIMEOUT_S

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("WebAdmin %s - %s", self.client_address[0], format % args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        etag: str | None = None,
        extra_headers: dict[str, str] | None = None,
        use_gzip: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        if etag:
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
        else:
            self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        if "gzip" in accept_enc.lower() and len(raw) > 512:
            gz = gzip.compress(raw, compresslevel=5)
            self._send_bytes(status, "application/json; charset=utf-8", gz, use_gzip=True)
        else:
            self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> tuple[dict[str, Any] | None, tuple[int, str] | None]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}, None
        try:
            length = int(raw_len)
        except ValueError:
            return None, (HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
        if length < 0 or length > MAX_BODY_BYTES:
            return None, (HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"Payload exceeds {MAX_BODY_BYTES} bytes")
        if length == 0:
            return {}, None
        raw = self.rfile.read(length)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return None, (HTTPStatus.BAD_REQUEST, "Malformed JSON payload")
        if not isinstance(obj, dict):
            return None, (HTTPStatus.BAD_REQUEST, "JSON root must be an object")
        return obj, None

    def _require_auth(self) -> bool:
        admin: WebAdminServer = self.server.admin  # type: ignore[attr-defined]
        if admin.is_authorized(self.headers):
            return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"ok": False, "error": "需要访问口令，请先验证后台访问密码"},
        )
        return False

    @staticmethod
    def _origin_matches_host(origin: str, host_header: str) -> bool:
        origin_txt = str(origin or "").strip()
        host_txt = str(host_header or "").strip()
        if not origin_txt or not host_txt:
            return False
        try:
            op = urlparse(origin_txt)
            if op.scheme not in ("http", "https") or not op.hostname:
                return False
            hp = urlparse("//" + host_txt)
            if not hp.hostname:
                return False
            if op.hostname.lower() != hp.hostname.lower():
                return False
            op_port = op.port or (443 if op.scheme == "https" else 80)
            host_port = hp.port
            if host_port is None:
                return True
            return op_port == host_port
        except ValueError:
            return False

    def _check_csrf(self) -> tuple[int, str] | None:
        raw_ctype = str(self.headers.get("Content-Type") or "")
        base_ctype = raw_ctype.split(";", 1)[0].strip().lower()
        if base_ctype != "application/json":
            return (
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                "写请求必须使用 Content-Type: application/json",
            )
        origin = self.headers.get("Origin")
        if origin:
            host = self.headers.get("Host") or ""
            if not self._origin_matches_host(origin, host):
                return (
                    HTTPStatus.FORBIDDEN,
                    "跨站请求已拒绝：Origin 与当前 Host 不一致",
                )
        return None

    def _dispatch(self, method: str) -> None:
        admin: WebAdminServer = self.server.admin  # type: ignore[attr-defined]
        if not admin.req_sem.acquire(timeout=2.0):
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "服务器忙，请稍后重试"})
            return
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if method in ("GET", "HEAD") and path in STATIC_ROUTES:
                fname, ctype = STATIC_ROUTES[path]
                asset = admin.static_cache.get(fname)
                if asset is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Static asset not found"})
                    return
                raw, gz, etag = asset
                if self.headers.get("If-None-Match", "").strip() == etag:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                use_gz = "gzip" in self.headers.get("Accept-Encoding", "").lower()
                self._send_bytes(
                    HTTPStatus.OK,
                    ctype,
                    gz if use_gz else raw,
                    etag=etag,
                    use_gzip=use_gz,
                )
                return

            if method == "GET" and path == "/api/auth/status":
                self._send_json(HTTPStatus.OK, admin.get_auth_status(self.headers))
                return

            if path.startswith("/api/"):
                if not self._require_auth():
                    return

                if method in ("POST", "PUT", "PATCH", "DELETE"):
                    csrf_err = self._check_csrf()
                    if csrf_err is not None:
                        self._send_json(
                            csrf_err[0], {"ok": False, "error": csrf_err[1]}
                        )
                        return

                if method == "GET" and path == "/api/status":
                    self._send_json(HTTPStatus.OK, admin.get_status())
                    return

                if method == "GET" and path == "/api/config":
                    self._send_json(HTTPStatus.OK, admin.get_config_payload())
                    return

                if method in ("POST", "PUT") and path == "/api/config":
                    body, err = self._read_json_body()
                    if err is not None:
                        self._send_json(err[0], {"ok": False, "error": err[1]})
                        return
                    status, payload = admin.handle_save_config(body or {})
                    self._send_json(status, payload)
                    return

                if method == "GET" and path == "/api/config/export":
                    cfg = admin.get_effective_config()
                    yaml_bytes = yaml.safe_dump(
                        sanitize_config_for_api(cfg),
                        allow_unicode=True,
                        sort_keys=False,
                    ).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        "text/yaml; charset=utf-8",
                        yaml_bytes,
                        extra_headers={
                            "Content-Disposition": 'attachment; filename="pinea_home_config.yaml"'
                        },
                    )
                    return

                if method == "GET" and path == "/api/ha/entities":
                    dom = (query.get("domain") or [""])[0]
                    q_str = (query.get("q") or [""])[0]
                    refresh = (query.get("refresh") or ["0"])[0] == "1"
                    status, payload = admin.get_ha_entities(domain=dom, query=q_str, refresh=refresh)
                    self._send_json(status, payload)
                    return

                if method == "GET" and path in ("/api/vision/context", "/api/vision/status"):
                    status, payload = admin.get_vision_context()
                    self._send_json(status, payload)
                    return

                if method == "GET" and path == "/api/vision/events":
                    raw_limit = (query.get("limit") or ["30"])[0]
                    raw_offset = (query.get("offset") or ["0"])[0]
                    try:
                        limit = int(raw_limit)
                        offset = int(raw_offset)
                    except (TypeError, ValueError):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "limit and offset must be integers"},
                        )
                        return
                    severity = (query.get("severity") or [""])[0]
                    rule_id = (query.get("rule_id") or [""])[0]
                    status, payload = admin.get_vision_events(
                        limit=limit,
                        offset=offset,
                        severity=severity,
                        rule_id=rule_id,
                    )
                    self._send_json(status, payload)
                    return

                if method in ("GET", "HEAD") and path == "/api/vision/snapshot":
                    status, payload, ctype = admin.get_vision_snapshot()
                    if ctype == "image/jpeg":
                        self._send_bytes(status, ctype, payload)
                    else:
                        self._send_json(status, payload)
                    return

                if method == "POST" and path == "/api/vision/arm":
                    body, err = self._read_json_body()
                    if err is not None:
                        self._send_json(err[0], {"ok": False, "error": err[1]})
                        return
                    status, payload = admin.handle_vision_arm(body or {})
                    self._send_json(status, payload)
                    return

                if method == "POST" and path == "/api/vision/ask":
                    body, err = self._read_json_body()
                    if err is not None:
                        self._send_json(err[0], {"ok": False, "error": err[1]})
                        return
                    status, payload = admin.handle_vision_ask(body or {})
                    self._send_json(status, payload)
                    return

                if method == "POST" and path in (
                    "/api/test/ha",
                    "/api/test/asr",
                    "/api/test/llm",
                    "/api/test/realtime",
                    "/api/test/tts",
                    "/api/actions",
                ):
                    body, err = self._read_json_body()
                    if err is not None:
                        self._send_json(err[0], {"ok": False, "error": err[1]})
                        return
                    if path == "/api/test/ha":
                        status, payload = admin.handle_test_ha(body or {})
                    elif path == "/api/test/asr":
                        status, payload = admin.handle_test_asr(body or {})
                    elif path == "/api/test/llm":
                        status, payload = admin.handle_test_llm(body or {})
                    elif path == "/api/test/realtime":
                        status, payload = admin.handle_test_realtime(body or {})
                    elif path == "/api/test/tts":
                        status, payload = admin.handle_test_tts(body or {})
                    else:
                        status, payload = admin.handle_action(body or {})
                    self._send_json(status, payload)
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {path}"})
        except Exception as exc:
            logger.exception("Unhandled WebAdmin request error on %s %s", method, self.path)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
        finally:
            admin.req_sem.release()

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")


class WebAdminServer:
    """Embedded low-overhead Web configuration server for PineaHome."""

    def __init__(
        self,
        controller: Any = None,
        base_dir: Path | str | None = None,
        host: str | None = None,
        port: int | None = None,
        picoclaw_dir: Path | str | None = DEFAULT_PICOCLAW_DIR,
        modelbest_dir: Path | str | None = DEFAULT_MODELBEST_CFG_DIR,
        diag_session: Any = None,
        realtime_connect_fn: Any = None,
    ) -> None:
        self.controller = controller
        ctrl_base = getattr(controller, "base_dir", None) if controller is not None else None
        self.base_dir = Path(base_dir or ctrl_base or APP_DIR)
        self.picoclaw_dir = picoclaw_dir
        self.modelbest_dir = modelbest_dir
        self.diag_session = diag_session
        self.realtime_connect_fn = realtime_connect_fn
        if controller is not None and realtime_connect_fn is not None:
            agent = getattr(controller, "agent", None)
            if agent is not None and hasattr(agent, "set_ws_connect"):
                agent.set_ws_connect(realtime_connect_fn)
            vlm = getattr(controller, "vlm", None)
            if vlm is not None:
                try:
                    vlm.realtime_connect_fn = realtime_connect_fn
                except Exception:
                    pass

        if controller is not None:
            init_cfg = controller.cfg
        else:
            init_cfg = load_config(
                self.base_dir,
                picoclaw_dir=self.picoclaw_dir,
                modelbest_dir=self.modelbest_dir,
            )
        self._standalone_cfg = init_cfg
        self._cfg_lock = threading.RLock()
        web_cfg = init_cfg.get("web", {})

        self.host = str(host if host is not None else web_cfg.get("host", "0.0.0.0")).strip() or "0.0.0.0"
        self.port = int(port if port is not None else web_cfg.get("port", 8088))
        self.bound_port = self.port
        self.auth_token = str(web_cfg.get("auth_token", "") or "").strip()

        self.static_cache = _StaticAssetCache(STATIC_DIR)
        self.req_sem = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
        self._httpd: _BoundedThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        """Start the HTTP server daemon thread and return bound TCP port."""
        if self._httpd is not None:
            return self.bound_port
        self._httpd = _BoundedThreadingHTTPServer((self.host, self.port), _WebAdminHandler, admin=self)
        self.bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.5},
            name="pinea-web-admin",
            daemon=True,
        )
        self._thread.start()
        logger.info("WebAdminServer listening on http://%s:%d", self.host, self.bound_port)
        return self.bound_port

    def stop(self, timeout_s: float = 2.0) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)

    def get_effective_config(self) -> dict[str, Any]:
        if self.controller is not None:
            return self.controller.cfg
        with self._cfg_lock:
            return self._standalone_cfg

    def is_authorized(self, headers: Any) -> bool:
        expected = self.auth_token
        if not expected:
            return True
        provided = str(headers.get("X-Pinea-Token") or "").strip()
        if not provided:
            auth_hdr = str(headers.get("Authorization") or "").strip()
            if auth_hdr.lower().startswith("bearer "):
                provided = auth_hdr[7:].strip()
        if not provided:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def get_auth_status(self, headers: Any) -> dict[str, Any]:
        return {
            "auth_required": bool(self.auth_token),
            "authenticated": self.is_authorized(headers),
        }

    def get_status(self) -> dict[str, Any]:
        cfg = self.get_effective_config()
        if self.controller is not None:
            ctrl = self.controller
            summary = ctrl.store.status_summary(max_alerts=10)
            wl = ctrl.wake_listener
            wake_running = bool(wl._thread is not None and wl._thread.is_alive())
            ai_cfg = cfg.get("ai", {})
            schedule_cfg = (cfg.get("vision") or {}).get("schedule") or {}
            vision_out = dict(summary["vision_status"])
            if hasattr(ctrl, "rules") and hasattr(ctrl.rules, "status_snapshot"):
                vision_out.update(
                    ctrl.rules.status_snapshot(
                        arming_mode=ctrl.store.arming_mode,
                        is_quiet_hours=is_quiet_now(schedule_cfg),
                    )
                )
            return {
                "ok": True,
                "standalone": False,
                "health": summary["health"],
                "ha": {
                    "connected": summary["ha_connected"],
                    "mode": summary["ha_mode"],
                    "error": summary["ha_error"],
                    "entity_count": summary["entity_count"],
                    "url": cfg.get("home_assistant", {}).get("url", ""),
                },
                "device": {
                    "name": cfg.get("device", {}).get("name", ""),
                    "placement": cfg.get("device", {}).get("placement", ""),
                    "privacy_mode": summary["privacy_mode"],
                    "fill_light_duty": summary["fill_light_duty"],
                    "led_mode": summary["led_mode"],
                    "screen_awake": summary["screen_awake"],
                    "selected_room": summary["selected_room"],
                    "active_scene": summary.get("active_scene", ""),
                    "last_scene_result": summary.get("last_scene_result"),
                    "standby_timeout_s": ctrl.standby_timeout_s,
                },
                "vision": vision_out,
                "voice": {
                    **summary["voice_status"],
                    "asr_mode": ctrl.asr.asr_mode,
                    "asr_url": ctrl.asr.asr_url,
                    "last_backend": ctrl.asr.last_backend,
                    "last_online": ctrl.asr.last_online,
                    "speaker_entity": ctrl.tts.speaker_entity,
                    "local_speaker_enabled": bool(getattr(ctrl.audio, "local_speaker_enabled", True)),
                    "local_speaker_gain": int(getattr(ctrl.audio, "local_speaker_gain", 45)),
                    "guard_prompt_mode": str(getattr(ctrl.tts, "guard_prompt_mode", "static_wav")),
                    "tts_ref_audio": str((cfg.get("voice") or {}).get("tts_ref_audio", "builtin:zh-female-calm.wav")),
                    "voxcpm_dynamic_fallback": bool(getattr(ctrl.tts, "voxcpm_dynamic_fallback", True)),
                    "audio_assets_dir": str((cfg.get("voice") or {}).get("audio_assets_dir", "assets/audio")),
                    "duplex": dict((cfg.get("voice") or {}).get("duplex") or {"hwref_route": 3, "hwref_play_rate": 48000}),
                    "wake_word": {
                        "enabled": wl.enabled,
                        "available": wl.available,
                        "running": wake_running,
                        "threshold": wl.threshold,
                        "keywords": [{"pinyin": p, "text": t} for p, t in wl.keywords],
                    },
                },
                "ai": {
                    "model": ctrl.vlm.model,
                    "protocol": getattr(ctrl.vlm, "protocol", str(ai_cfg.get("protocol", "o5_realtime"))),
                    "realtime_url": str(ai_cfg.get("realtime_url", "")),
                    "realtime_enabled": bool((ai_cfg.get("realtime") or {}).get("enabled", True)) if isinstance(ai_cfg.get("realtime"), dict) else True,
                    "audio_output_format": str((ai_cfg.get("realtime") or {}).get("audio_output_format", "auto")) if isinstance(ai_cfg.get("realtime"), dict) else "auto",
                    "realtime_state": (
                        ctrl.get_realtime_state()
                        if hasattr(ctrl, "get_realtime_state")
                        else "idle"
                    ),
                    "api_base": ctrl.vlm.api_base,
                    "configured": ctrl.vlm.configured,
                    "auth_mode": ctrl.vlm.auth_mode or ("bearer" if ctrl.vlm.api_key else "unconfigured"),
                    "account": str(ai_cfg.get("account", "")),
                    "calls_today": ctrl.vlm.calls_today(),
                    "daily_budget": ctrl.vlm.daily_budget,
                    "budget_reserve_pct": ctrl.vlm.budget_reserve_pct,
                    "capabilities": dict(ctrl.vlm.capabilities),
                    "last_degraded": ctrl.vlm.last_degraded,
                },
                "web": {
                    "host": self.host,
                    "port": self.bound_port,
                    "auth_required": bool(self.auth_token),
                },
                "alerts": summary["alerts"],
            }

        health = collect_system_health()
        v_cfg = cfg.get("voice", {})
        w_cfg = v_cfg.get("wake_word", {})
        ai_cfg = cfg.get("ai", {})
        return {
            "ok": True,
            "standalone": True,
            "health": health,
            "ha": {
                "connected": False,
                "mode": "standalone",
                "error": "",
                "entity_count": 0,
                "url": cfg.get("home_assistant", {}).get("url", ""),
            },
            "device": {
                "name": cfg.get("device", {}).get("name", ""),
                "placement": cfg.get("device", {}).get("placement", ""),
                "privacy_mode": False,
                "fill_light_duty": 0,
                "led_mode": "activity",
                "screen_awake": True,
                "selected_room": cfg.get("device", {}).get("default_room", "living_room"),
                "active_scene": "",
                "last_scene_result": None,
                "standby_timeout_s": cfg.get("device", {}).get("standby_timeout_s", 120),
            },
            "vision": {
                "active": False,
                "mode": "standalone",
                "fps": 0.0,
                "arming_mode": str(
                    (cfg.get("vision", {}).get("monitor", {}) or {}).get("arming_mode", "home")
                ),
                "away_pending": False,
                "no_person_elapsed_s": 0.0,
                "auto_leave_remaining_s": None,
                "auto_leave_enabled": bool((((cfg.get("vision", {}).get("rules") or {}).get("auto_leave") or {}).get("enabled", True))),
                "auto_leave_threshold_s": float((((cfg.get("vision", {}).get("rules") or {}).get("auto_leave") or {}).get("threshold_s", 300.0))),
                "auto_leave_paused_reason": "standalone",
                "post_leave_guard_remaining_s": 0.0,
                "rules": {
                    rid: bool(rc.get("enabled", False))
                    for rid, rc in cfg.get("vision", {}).get("rules", {}).items()
                },
                "vlm_calls_today": 0,
                "vlm_budget": int(ai_cfg.get("daily_vlm_budget", 100)),
            },
            "voice": {
                "phase": "idle",
                "asr_mode": v_cfg.get("asr_mode", "auto"),
                "asr_url": v_cfg.get("asr_url", ""),
                "speaker_entity": v_cfg.get("speaker_entity", ""),
                "local_speaker_enabled": bool(v_cfg.get("local_speaker_enabled", True)),
                "local_speaker_gain": int(v_cfg.get("local_speaker_gain", 45)),
                "guard_prompt_mode": str(v_cfg.get("guard_prompt_mode", "static_wav")),
                "tts_ref_audio": str(v_cfg.get("tts_ref_audio", "builtin:zh-female-calm.wav")),
                "voxcpm_dynamic_fallback": bool(v_cfg.get("voxcpm_dynamic_fallback", True)),
                "audio_assets_dir": str(v_cfg.get("audio_assets_dir", "assets/audio")),
                "duplex": dict(v_cfg.get("duplex") or {"hwref_route": 3, "hwref_play_rate": 48000}),
                "wake_word": {
                    "enabled": bool(w_cfg.get("enabled", False)),
                    "available": False,
                    "running": False,
                    "threshold": w_cfg.get("threshold", 0.18),
                    "keywords": w_cfg.get("keywords", []),
                },
            },
            "ai": {
                "model": ai_cfg.get("model", ""),
                "protocol": ai_cfg.get("protocol", "o5_realtime"),
                "realtime_url": ai_cfg.get("realtime_url", ""),
                "realtime_enabled": bool(((ai_cfg.get("realtime") or {}).get("enabled", True))),
                "audio_output_format": str(((ai_cfg.get("realtime") or {}).get("audio_output_format", "auto"))),
                "realtime_state": "idle",
                "api_base": ai_cfg.get("api_base", ""),
                "configured": bool(
                    (ai_cfg.get("realtime_url") or ai_cfg.get("api_base"))
                    and (ai_cfg.get("api_key") or ai_cfg.get("auth_mode") == "modelbest_devsig")
                ),
                "auth_mode": ai_cfg.get("auth_mode", ""),
                "account": ai_cfg.get("account", ""),
                "calls_today": 0,
                "daily_budget": int(ai_cfg.get("daily_vlm_budget", 100)),
                "last_degraded": False,
            },
            "web": {
                "host": self.host,
                "port": self.bound_port,
                "auth_required": bool(self.auth_token),
            },
            "alerts": [],
        }

    def get_config_payload(self) -> dict[str, Any]:
        cfg = self.get_effective_config()
        v_cfg = cfg.get("voice", {})
        ai_cfg = cfg.get("ai", {})
        offline_model = str(v_cfg.get("offline_model", "")).strip()
        return {
            "ok": True,
            "config": sanitize_config_for_api(cfg),
            "secret_status": get_secret_status(cfg),
            "meta": {
                "auth_mode": str(ai_cfg.get("auth_mode", "")),
                "account": str(ai_cfg.get("account", "")),
                "local_models": list_available_local_models(),
                "offline_model_exists": bool(offline_model and Path(offline_model).is_file()),
                "config_local_exists": (self.base_dir / "config.local.yaml").is_file(),
                "standalone": self.controller is None,
            },
        }

    def handle_save_config(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "config" in body:
            if not isinstance(body["config"], dict):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "`config` must be a JSON object"}
            new_cfg = body["config"]
            clear_secrets = body.get("clear_secrets", [])
        else:
            new_cfg = body
            clear_secrets = []

        if not isinstance(clear_secrets, list):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "`clear_secrets` must be a list"}

        old_cfg = self.get_effective_config()
        try:
            effective, warnings = save_local_config(
                self.base_dir,
                new_cfg,
                clear_secrets=clear_secrets,
                picoclaw_dir=self.picoclaw_dir,
                modelbest_dir=self.modelbest_dir,
            )
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)}
        except Exception as exc:
            logger.exception("Failed saving config.local.yaml")
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"保存配置失败: {exc}"}

        self.auth_token = str((effective.get("web") or {}).get("auth_token", "") or "").strip()

        if self.controller is not None:
            reload_res = self.controller.reload_config(effective)
        else:
            with self._cfg_lock:
                self._standalone_cfg = effective
            old_w = old_cfg.get("web", {})
            new_w = effective.get("web", {})
            restart_req = (
                bool(old_w.get("enabled", True)) != bool(new_w.get("enabled", True))
                or str(old_w.get("host", "0.0.0.0")) != str(new_w.get("host", "0.0.0.0"))
                or int(old_w.get("port", 8088)) != int(new_w.get("port", 8088))
            )
            reload_res = {"applied": ["config_local_yaml"], "restart_required": restart_req}

        return HTTPStatus.OK, {
            "ok": True,
            "config": sanitize_config_for_api(effective),
            "secret_status": get_secret_status(effective),
            "warnings": warnings,
            "applied": reload_res.get("applied", []),
            "restart_required": bool(reload_res.get("restart_required", False)),
        }

    def get_ha_entities(self, domain: str = "", query: str = "", refresh: bool = False) -> tuple[int, dict[str, Any]]:
        if self.controller is None:
            return HTTPStatus.OK, {
                "ok": True,
                "entities": [],
                "count": 0,
                "ha_connected": False,
                "note": "Standalone mode has no live HA entity cache",
            }
        ctrl = self.controller
        if refresh and ctrl.ha.configured:
            try:
                ctrl.ha.get_states()
                ctrl.store.set_ha_connection(True, "manual", "")
            except Exception as exc:
                return HTTPStatus.BAD_GATEWAY, {"ok": False, "error": f"刷新 HA 实体失败: {exc}"}

        items = ctrl.store.list_entities_compact(
            domain=domain,
            query=query,
            protected_fn=ctrl.ha.is_protected,
        )
        return HTTPStatus.OK, {
            "ok": True,
            "entities": items,
            "count": len(items),
            "ha_connected": ctrl.store.is_ha_connected(),
        }

    def _resolve_draft_secret(self, body: dict[str, Any], key_name: str, section: str, cfg_key: str, clear_flag: str) -> str:
        if body.get(clear_flag):
            return ""
        raw = str(body.get(key_name) or "").strip()
        if raw and raw != SECRET_MASK_SENTINEL:
            return raw
        return str((self.get_effective_config().get(section) or {}).get(cfg_key, "") or "").strip()

    def handle_test_ha(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cfg = self.get_effective_config()
        ha_cfg = cfg.get("home_assistant", {})
        url = str(body.get("url") or ha_cfg.get("url", "")).strip()
        token = self._resolve_draft_secret(body, "token", "home_assistant", "token", "clear_token")
        timeout_s = float(body.get("timeout_s") or ha_cfg.get("timeout_s", 6.0))
        res = test_ha_connection(url=url, token=token, timeout_s=timeout_s, session=self.diag_session)
        return HTTPStatus.OK, res

    def handle_test_asr(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cfg = self.get_effective_config()
        v_cfg = cfg.get("voice", {})
        asr_url = str(body.get("asr_url") or v_cfg.get("asr_url", "")).strip()
        asr_model = str(body.get("asr_model") or v_cfg.get("asr_model", "sensevoice")).strip()
        offline_model = str(body.get("offline_model") or v_cfg.get("offline_model", "")).strip()
        api_key = self._resolve_draft_secret(body, "asr_api_key", "voice", "asr_api_key", "clear_asr_api_key")
        res = test_asr_connection(
            asr_url=asr_url,
            asr_model=asr_model,
            api_key=api_key,
            offline_model=offline_model,
            session=self.diag_session,
        )
        return HTTPStatus.OK, res

    def _probe_o5_fields(self, body: dict[str, Any], ai_cfg: dict[str, Any]) -> dict[str, Any]:
        rt_cfg = ai_cfg.get("realtime") if isinstance(ai_cfg.get("realtime"), dict) else {}
        api_key = self._resolve_draft_secret(body, "api_key", "ai", "api_key", "clear_api_key")
        signer = None
        if self.controller is not None and not api_key:
            signer = getattr(getattr(self.controller, "vlm", None), "device_signer", None)
        raw_timeout = body.get("timeout_s")
        if raw_timeout in (None, ""):
            timeout_s = float(ai_cfg.get("timeout_s", 12.0) or 12.0)
        else:
            try:
                timeout_s = float(raw_timeout)
            except (TypeError, ValueError):
                raise ValueError("timeout_s must be a number")
        return {
            "realtime_url": str(body.get("realtime_url") or ai_cfg.get("realtime_url") or "").strip(),
            "api_base": str(body.get("api_base") or ai_cfg.get("api_base") or "").strip(),
            "model": str(body.get("model") or ai_cfg.get("model") or "MiniCPM-o-5.5").strip(),
            "api_key": api_key,
            "auth_mode": str(ai_cfg.get("auth_mode", "") or "").strip(),
            "device_signer": signer,
            "timeout_s": timeout_s,
            "probe_vision": bool(body.get("probe_vision")),
            "protocol_version": str(
                body.get("protocol_version") or rt_cfg.get("protocol_version", "5") or "5"
            ),
            "omni_mode": str(body.get("omni_mode") or rt_cfg.get("omni_mode", "video") or "video"),
            "voice": str(body.get("voice") or rt_cfg.get("voice", "") or ""),
            "connect_fn": self.realtime_connect_fn,
        }

    def handle_test_realtime(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cfg = self.get_effective_config()
        ai_cfg = cfg.get("ai", {}) if isinstance(cfg, dict) else {}
        try:
            fields = self._probe_o5_fields(body, ai_cfg)
        except (TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid timeout_s: {exc}"}
        res = probe_o5_realtime(**fields)
        return HTTPStatus.OK, res

    def handle_test_llm(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        cfg = self.get_effective_config()
        ai_cfg = cfg.get("ai", {})
        protocol = str(
            body.get("protocol") or ai_cfg.get("protocol", "o5_realtime") or "o5_realtime"
        ).strip().lower()
        if protocol == "o5_realtime":
            try:
                fields = self._probe_o5_fields(body, ai_cfg)
            except (TypeError, ValueError) as exc:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid timeout_s: {exc}"}
            res = probe_o5_realtime(**fields)
            return HTTPStatus.OK, res
        api_base = str(body.get("api_base") or ai_cfg.get("api_base", "")).strip()
        model = str(body.get("model") or ai_cfg.get("model", "MiniCPM-V-4.7-35B-A3B")).strip()
        try:
            timeout_s = float(body.get("timeout_s") or ai_cfg.get("timeout_s", 12.0))
        except (TypeError, ValueError):
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid timeout_s: timeout_s must be a number"}
        api_key = self._resolve_draft_secret(body, "api_key", "ai", "api_key", "clear_api_key")
        auth_mode = str(ai_cfg.get("auth_mode", "")).strip()
        signer = self.controller.vlm.device_signer if (self.controller is not None and not api_key) else None
        caps = body.get("capabilities")
        if not isinstance(caps, dict):
            caps = ai_cfg.get("capabilities") if isinstance(ai_cfg.get("capabilities"), dict) else None
        res = test_llm_connection(
            api_base=api_base,
            api_key=api_key,
            model=model,
            auth_mode=auth_mode,
            device_signer=signer,
            timeout_s=timeout_s,
            session=self.diag_session,
            probe_vision=bool(body.get("probe_vision")),
            capabilities=caps,
        )
        return HTTPStatus.OK, res

    def handle_test_tts(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mode = str(body.get("mode") or "local_tone").strip().lower()
        cfg = self.get_effective_config()
        ctrl = self.controller
        if mode == "static_wav":
            pid = str(body.get("prompt_id") or "welcome_home").strip().lower()
            if not pid or not VALID_PROMPT_ID_RE.match(pid):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"非法 prompt_id: {pid}"}
            dry_run = bool(body.get("dry_run", False))
            raw_dir = str((cfg.get("voice") or {}).get("audio_assets_dir", "assets/audio") or "assets/audio")
            assets_dir = Path(raw_dir)
            if not assets_dir.is_absolute():
                assets_dir = self.base_dir / assets_dir
            try:
                assets_root = assets_dir.resolve()
                wav_path = (assets_root / f"{pid}.wav").resolve()
                if assets_root not in wav_path.parents:
                    return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "非法静态音频路径"}
            except OSError as exc:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)}
            if not wav_path.is_file():
                return HTTPStatus.NOT_FOUND, {"ok": False, "mode": "static_wav", "prompt_id": pid, "error": f"未找到静态提示音: {pid}.wav"}
            try:
                wav_bytes = wav_path.read_bytes()
                pcm, sr, ch, sw = parse_wav_bytes(wav_bytes)
                duration_s = round(len(pcm) / float(max(1, sr * ch * sw)), 3)
            except Exception as exc:
                return HTTPStatus.OK, {"ok": False, "mode": "static_wav", "prompt_id": pid, "error": f"WAV 格式无效: {exc}"}
            if dry_run:
                return HTTPStatus.OK, {
                    "ok": True,
                    "mode": "static_wav",
                    "prompt_id": pid,
                    "sample_rate": sr,
                    "duration_s": duration_s,
                    "bytes": len(wav_bytes),
                    "played": False,
                    "message": f"静态提示音 {pid}.wav 校验正常 ({sr}Hz · {duration_s:.2f}s)",
                }
            if ctrl is None:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "独立预览模式下不支持播放硬件测试音"}
            ok = bool(ctrl.audio.play_wav_file(wav_path, priority="normal"))
            return HTTPStatus.OK, {
                "ok": ok,
                "mode": "static_wav",
                "prompt_id": pid,
                "sample_rate": sr,
                "duration_s": duration_s,
                "bytes": len(wav_bytes),
                "played": ok,
                "message": (
                    f"已播放静态提示音 {pid}.wav ({sr}Hz · {duration_s:.2f}s)"
                    if ok
                    else "本机音频当前忙、被静音或不可用"
                ),
            }
        if mode == "voxcpm2_probe":
            want_play = bool(body.get("play", False))
            if want_play and ctrl is None:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "独立预览模式下不支持播放硬件测试音"}
            msg = str(body.get("message") or DEFAULT_PROMPT_TEXTS.get("welcome_home", "你好，欢迎回家")).strip()
            if len(msg) > 200:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "测试文本长度不能超过 200 字"}
            api_key = self._resolve_draft_secret(body, "api_key", "ai", "api_key", "clear_api_key")
            signer = None
            if ctrl is not None and not api_key:
                signer = getattr(getattr(ctrl, "vlm", None), "device_signer", None)
            client = VoxCPMClient(
                cfg,
                api_key=api_key,
                device_signer=signer,
                session=self.diag_session,
                base_dir=self.base_dir,
            )
            try:
                res = client.synthesize(msg)
            except Exception as exc:
                return HTTPStatus.OK, {
                    "ok": False,
                    "mode": "voxcpm2_probe",
                    "played": False,
                    "error": redact_secret_text(exc, api_key),
                }
            played = False
            if want_play and ctrl is not None:
                played = bool(ctrl.audio.play_wav_bytes(res.wav_bytes, priority="normal"))
            return HTTPStatus.OK, {
                "ok": True,
                "mode": "voxcpm2_probe",
                "latency_ms": res.latency_ms,
                "first_chunk_ms": res.first_chunk_ms,
                "sample_rate": res.sample_rate,
                "duration_s": res.duration_s,
                "bytes": len(res.wav_bytes),
                "played": played,
                "message": (
                    f"VoxCPM2 合成成功 (首包 {res.first_chunk_ms}ms · 总耗时 {res.latency_ms}ms · "
                    f"{res.sample_rate}Hz · {res.duration_s:.2f}s"
                    + (" · 已播报)" if played else ")")
                ),
            }
        if ctrl is None:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "独立预览模式下不支持播放硬件测试音"}
        if mode == "local_tone":
            ok = bool(ctrl.audio.play_tone("ok"))
            return HTTPStatus.OK, {"ok": ok, "message": "本机提示音已播放" if ok else "本机音频当前忙或不可用"}
        if mode == "ha_speaker":
            speaker = str(body.get("speaker_entity") or ctrl.tts.speaker_entity).strip()
            tts_svc = str(body.get("tts_service") or ctrl.tts.tts_service or "tts.cloud_say").strip()
            msg = str(body.get("message") or "松果智能家居中控语音播报测试正常").strip()
            if not speaker:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "请先选择播报音箱实体"}
            if ctrl.ha.is_protected(speaker):
                return HTTPStatus.FORBIDDEN, {"ok": False, "error": f"受保护实体禁止播报调用: {speaker}"}
            domain, service = tts_svc.split(".", 1) if "." in tts_svc else ("tts", tts_svc)
            res = ctrl.ha.call_service(domain, service, {"entity_id": speaker, "message": msg})
            return HTTPStatus.OK, {
                "ok": bool(res.get("ok")),
                "message": "已向音箱发送测试播报" if res.get("ok") else str(res.get("error") or "播报失败"),
            }
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unsupported TTS test mode: {mode}"}

    def get_vision_context(self) -> tuple[int, dict[str, Any]]:
        cfg = self.get_effective_config()
        v_cfg = cfg.get("vision", {})
        privacy_cfg = v_cfg.get("privacy", {}) if isinstance(v_cfg, dict) else {}
        if self.controller is not None:
            ctx = self.controller.vision.context_snapshot()
            ctx["ok"] = True
        else:
            monitor_cfg = v_cfg.get("monitor", {}) if isinstance(v_cfg, dict) else {}
            arming = str((monitor_cfg or {}).get("arming_mode", "home") or "home").strip().lower()
            ai_cfg = cfg.get("ai", {})
            budget = int(ai_cfg.get("daily_vlm_budget", 100))
            ctx = {
                "ok": True,
                "privacy_mode": False,
                "arming_mode": arming,
                "away_pending": False,
                "no_person_elapsed_s": 0.0,
                "auto_leave_remaining_s": None,
                "auto_leave_enabled": bool(((v_cfg.get("rules") or {}).get("auto_leave") or {}).get("enabled", True)),
                "auto_leave_threshold_s": float(((v_cfg.get("rules") or {}).get("auto_leave") or {}).get("threshold_s", 300.0)),
                "auto_leave_paused_reason": "standalone",
                "post_leave_guard_remaining_s": 0.0,
                "mode_changed_at": 0.0,
                "active": False,
                "mode": "standalone",
                "fps": 0.0,
                "person_present": False,
                "pet_present": False,
                "motion_score": 0.0,
                "mean_luma": 0.0,
                "luma_delta": 0.0,
                "motion_triggered": False,
                "motion_settled": False,
                "last_summary": "",
                "last_vlm_summary": "",
                "last_event_ts": 0.0,
                "frame_ring": {"count": 0, "total_bytes": 0},
                "vlm_calls_today": 0,
                "vlm_budget": budget,
                "budget_remaining": budget,
                "budget_reserve_pct": int(ai_cfg.get("budget_reserve_pct", 20)),
                "rules": {
                    rid: bool(rc.get("enabled", False))
                    for rid, rc in v_cfg.get("rules", {}).items()
                },
                "privacy_masks": list((privacy_cfg or {}).get("privacy_masks", [])),
            }
        ctx["privacy"] = {
            "cloud_upload_policy": str((privacy_cfg or {}).get("cloud_upload_policy", "by_mode")),
            "mode_upload_policy": dict((privacy_cfg or {}).get("mode_upload_policy", {})),
            "require_web_auth_for_media": bool((privacy_cfg or {}).get("require_web_auth_for_media", True)),
        }
        ctx["web_auth_configured"] = bool(self.auth_token)
        return HTTPStatus.OK, ctx

    def get_vision_events(
        self,
        limit: int = 30,
        offset: int = 0,
        severity: str = "",
        rule_id: str = "",
    ) -> tuple[int, dict[str, Any]]:
        if self.controller is None or getattr(self.controller, "event_store", None) is None:
            return HTTPStatus.OK, {
                "ok": True,
                "events": [],
                "count": 0,
                "limit": limit,
                "offset": offset,
            }
        events = self.controller.event_store.list_events(
            limit=limit,
            offset=offset,
            severity=severity or None,
            rule_id=rule_id or None,
        )
        return HTTPStatus.OK, {
            "ok": True,
            "events": events,
            "count": len(events),
            "limit": max(1, min(500, int(limit))),
            "offset": max(0, int(offset)),
        }

    def handle_vision_arm(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mode = str(body.get("arming_mode") or body.get("mode") or "").strip().lower()
        if mode not in VALID_ARMING_MODES:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": f"arming_mode must be one of {sorted(VALID_ARMING_MODES)}",
            }
        if self.controller is not None:
            try:
                applied = self.controller.set_arming_mode(mode, source="web")
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)}
            return HTTPStatus.OK, {"ok": True, "arming_mode": applied}
        with self._cfg_lock:
            self._standalone_cfg.setdefault("vision", {}).setdefault("monitor", {})[
                "arming_mode"
            ] = mode
        return HTTPStatus.OK, {"ok": True, "arming_mode": mode, "standalone": True}

    def handle_vision_ask(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        question = str(
            body.get("question")
            or body.get("query")
            or body.get("prompt")
            or body.get("text")
            or ""
        ).strip()
        if not question:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "question is required"}
        if self.controller is None:
            return HTTPStatus.BAD_REQUEST, {
                "ok": False,
                "error": "Standalone mode cannot run vision Q&A",
            }
        ctrl = self.controller
        if hasattr(ctrl, "rules") and hasattr(ctrl.rules, "record_activity"):
            ctrl.rules.record_activity()
        cfg = self.get_effective_config()
        snap = ctrl.store.snapshot()
        arming_mode = str(
            (snap.get("vision_status") or {}).get("arming_mode")
            or (cfg.get("vision", {}).get("monitor", {}) or {}).get("arming_mode", "home")
            or "home"
        ).strip().lower()
        allowed, reason = is_cloud_upload_allowed(
            getattr(ctrl.vlm, "policy_url", "") or ctrl.vlm.api_base,
            cfg,
            arming_mode,
            "qa",
        )
        protocol = str(
            (cfg.get("ai") or {}).get("protocol", "o5_realtime") or "o5_realtime"
        ).strip().lower()
        try:
            res = ctrl.agent.handle_text(question)
        except Exception as exc:
            return HTTPStatus.BAD_GATEWAY, {"ok": False, "error": f"环境问答失败: {exc}"}
        return HTTPStatus.OK, {
            "ok": True,
            "reply": res.reply,
            "handled": bool(res.handled),
            "mode": res.mode,
            "protocol": protocol,
            "cloud_route": "o5_realtime_ws" if protocol == "o5_realtime" else "http_chat_completions",
            "actions": list(res.actions or []),
            "needs_confirmation": bool(res.needs_confirmation),
            "arming_mode": arming_mode,
            "cloud_upload_allowed": allowed,
            "cloud_policy_reason": reason,
            "budget_remaining": ctrl.vlm.budget_remaining(),
        }

    def get_vision_snapshot(self) -> tuple[int, Any, str]:
        cfg = self.get_effective_config()
        privacy_cfg = cfg.get("vision", {}).get("privacy", {})
        require_auth = bool((privacy_cfg or {}).get("require_web_auth_for_media", True))
        if require_auth and not self.auth_token:
            return (
                HTTPStatus.FORBIDDEN,
                {
                    "ok": False,
                    "error": "未配置 web.auth_token，已禁止通过网页读取摄像头画面",
                },
                "application/json",
            )
        if self.controller is None:
            return (
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"ok": False, "error": "独立预览模式无实时摄像头画面"},
                "application/json",
            )
        if bool(self.controller.store.snapshot().get("privacy_mode", False)):
            return (
                HTTPStatus.FORBIDDEN,
                {"ok": False, "error": "隐私模式已开启，摄像头画面不可用"},
                "application/json",
            )
        jpeg = self.controller.vision.capture_sanitized_jpeg(apply_masks=True)
        if not jpeg:
            return (
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"ok": False, "error": "当前无可用的摄像头画面"},
                "application/json",
            )
        return HTTPStatus.OK, jpeg, "image/jpeg"

    def handle_action(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(body.get("action") or "").strip()
        if action not in ALLOWED_ACTIONS:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unsupported action: {action}"}
        if self.controller is None:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Standalone mode cannot execute runtime actions"}

        ctrl = self.controller
        if action == "wake_screen":
            ctrl.handle_action("wake", None)
            return HTTPStatus.OK, {"ok": True, "message": "已唤醒屏幕"}
        if action == "enter_standby":
            ctrl.handle_action("enter_standby", None)
            return HTTPStatus.OK, {"ok": True, "message": "已进入息屏待机"}
        if action == "toggle_privacy":
            ctrl.handle_action("toggle_privacy", None)
            return HTTPStatus.OK, {"ok": True, "privacy_mode": ctrl.store.status_summary()["privacy_mode"]}
        if action == "set_fill_light":
            try:
                duty = max(0, min(100, int(body.get("duty", 0))))
            except (TypeError, ValueError):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid fill light duty"}
            ctrl.handle_action("set_fill_light", duty)
            return HTTPStatus.OK, {"ok": True, "fill_light_duty": duty}
        if action == "manual_vlm_review":
            ctrl.handle_action("manual_vlm_review", None)
            return HTTPStatus.OK, {"ok": True, "message": "已触发 VLM 客厅画面复核"}
        if action == "toggle_rule":
            rid = str(body.get("rule_id") or "").strip()
            if not rid or rid not in ctrl.rules.rules_cfg:
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unknown rule_id: {rid}"}
            ctrl.handle_action("toggle_rule", rid)
            return HTTPStatus.OK, {"ok": True, "rule_id": rid, "enabled": ctrl.rules.is_rule_enabled(rid)}
        if action == "trigger_scene":
            scene_id = str(body.get("scene_id") or "").strip()
            if not scene_id or not scene_id.startswith("scene."):
                return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "scene_id must start with 'scene.'"}
            res = ctrl.trigger_scene(scene_id, source="web")
            return HTTPStatus.OK, res
        if action == "refresh_ha":
            ctrl.handle_action("refresh_ha", None)
            return HTTPStatus.OK, {"ok": True, "message": "已发起 Home Assistant 状态刷新"}
        if action == "restart_wake_listener":
            started = ctrl.restart_wake_listener()
            return HTTPStatus.OK, {"ok": True, "started": started, "message": "已重启语音唤醒监听"}
        if action == "exit_app":
            ctrl.handle_action("exit_app", None)
            return HTTPStatus.OK, {"ok": True, "message": "应用正在退出"}
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Unhandled action: {action}"}


def run_standalone() -> None:
    """Allow running the Web Admin standalone for UI inspection/testing without Maix display."""
    import signal

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    server = WebAdminServer(controller=None, base_dir=APP_DIR)
    port = server.start()
    stop_ev = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_ev.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    logger.info("Standalone WebAdmin ready on http://127.0.0.1:%d", port)
    try:
        stop_ev.wait()
    finally:
        server.stop()


if __name__ == "__main__":
    run_standalone()
