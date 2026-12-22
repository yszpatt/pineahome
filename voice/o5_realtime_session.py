"""Realtime `MiniCPM-o-5.5` WebSocket session and one-shot vision client."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

from core.modelbest_auth import (
    build_realtime_headers,
    build_realtime_ws_url,
    load_modelbest_signer,
)
from core.o5_protocol import (
    AudioDeltaEvent,
    ClosedEvent,
    DEFAULT_VOICE,
    DoneEvent,
    ErrorEvent,
    ListenEvent,
    O5ProtocolCodec,
    PLACEHOLDER_JPEG_BYTES,
    QueuedEvent,
    QueueDoneEvent,
    ReadyEvent,
    SILENT_UNIT_16K,
    SpeakEvent,
    StateEvent,
    TextDeltaEvent,
    ToolCallEvent,
    UNIT_BYTES_16K_PCM16,
    normalize_audio_output_format,
    normalize_o5_mode,
    normalize_protocol_version,
    open_o5_ws,
    pad_audio_unit_16k,
    ws_close_quietly,
    ws_recv,
    ws_send_json,
)
from vision.vlm_client import is_cloud_upload_allowed
from voice.duplex_audio import DuplexAudioPipeline
from voice.voice_ref import load_reference_wav_bytes

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "你是客厅桌面智能家居中控助手 PineaHome。请优先通过工具调用控制设备或查询状态，"
    "用简洁友好的中文自然语音回复（一般不超过40字）。"
    "控制灯光请调用 ha_control_light(entity_id, on=true/false)，不要仅口头承诺而不调用工具。"
    "门锁解锁等高风险操作需要等待用户在屏幕弹窗确认；受保护的关键供电实体严禁控制。"
)
DEFAULT_CONNECT_TIMEOUT_S = 6.5
TOOL_CALL_TIMEOUT_S = 6.0
SHORT_SESSION_TEXT_IDLE_TIMEOUT_S = 2.8
SHORT_SESSION_TICK_INTERVAL_S = 1.0
BARGE_IN_DB_THRESHOLD = -35.0
VIDEO_WIDTH = 512
VIDEO_HEIGHT = 384
DEFAULT_ONE_SHOT_SYSTEM = (
    "你是客厅智能家居空间理解助手。请严格返回 JSON: "
    '{"confirmed": bool, "summary": string, "speech": string, "actions": []}'
)


_REDACT_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_REDACT_SK_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{4,}")
_REDACT_SIGNATURE_RE = re.compile(r"(?i)\b(Signature(?:-Input)?\s*[=:]\s*)[^\s,;]+")


def _redact_secret_text(text: Any, secret: str = "") -> str:
    msg = str(text or "")
    key = str(secret or "").strip()
    if key:
        msg = msg.replace(key, "***")
    msg = _REDACT_BEARER_RE.sub("Bearer ***", msg)
    msg = _REDACT_SK_RE.sub("sk-***", msg)
    msg = _REDACT_SIGNATURE_RE.sub(r"\1***", msg)
    return msg


def _is_transient_ws_error(exc: BaseException | None, error_code: str = "") -> bool:
    code = str(error_code or "").strip().lower()
    if code in ("unauthorized", "unconfigured", "signing_failed", "invalid_url", "budget_exhausted"):
        return False
    if exc is not None:
        msg = str(exc).lower()
        if any(tok in msg for tok in ("401", "403", "unauthorized", "forbidden", "invalid_api_key")):
            return False
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
            return True
        if "ConnectionClosed" in type(exc).__name__:
            return True
    return code in ("handshake_timeout",)


class O5RealtimeError(RuntimeError):
    def __init__(self, message: str, code: str = "error") -> None:
        super().__init__(message)
        self.code = code


class O5AuthError(O5RealtimeError):
    def __init__(self, message: str, code: str = "unconfigured") -> None:
        super().__init__(message, code=code)


class O5BudgetError(O5RealtimeError):
    def __init__(self, message: str = "今日对话预算已用尽") -> None:
        super().__init__(message, code="budget_exhausted")


def _ai_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        return {}
    ai = cfg.get("ai")
    return ai if isinstance(ai, dict) else {}


def _rt_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    ai = _ai_cfg(cfg)
    rt = ai.get("realtime")
    return rt if isinstance(rt, dict) else {}


def _store_privacy(store: Any) -> bool:
    if store is None:
        return False
    try:
        status_fn = getattr(store, "status_summary", None)
        if callable(status_fn):
            return bool(status_fn(max_alerts=0).get("privacy_mode", False))
        snap_fn = getattr(store, "snapshot", None)
        if callable(snap_fn):
            return bool(snap_fn().get("privacy_mode", False))
    except Exception:
        pass
    return False


def _arming_mode(cfg: dict[str, Any], store: Any) -> str:
    try:
        if store is not None:
            status_fn = getattr(store, "status_summary", None)
            if callable(status_fn):
                vis = status_fn(max_alerts=0).get("vision_status") or {}
                mode = str(vis.get("arming_mode", "")).strip().lower()
                if mode in ("home", "away", "night"):
                    return mode
    except Exception:
        pass
    mon = cfg.get("vision", {}).get("monitor", {}) if isinstance(cfg, dict) else {}
    mode = str((mon or {}).get("arming_mode", "home") or "home").strip().lower()
    return mode if mode in ("home", "away", "night") else "home"


def _derive_realtime_url(cfg: dict[str, Any]) -> str:
    ai = _ai_cfg(cfg)
    rt_url = str(ai.get("realtime_url", "") or "").strip()
    if rt_url:
        return rt_url
    api_base = str(ai.get("api_base", "") or "").strip()
    if not api_base:
        raise O5AuthError("未配置 realtime_url 或 api_base", code="unconfigured")
    parts = urlsplit(api_base if "://" in api_base else "https://" + api_base)
    ws_scheme = "ws" if parts.scheme in ("http", "ws") else "wss"
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
    elif path.endswith("/v1"):
        pass
    elif not path.endswith("/realtime"):
        path = (path + "/v1") if path else "/v1"
    if not path.endswith("/realtime"):
        path = path.rstrip("/") + "/realtime"
    return f"{ws_scheme}://{parts.netloc}{path}"


def resolve_o5_ws_target(
    cfg: dict[str, Any],
    *,
    device_signer: Any = None,
    api_key: str | None = None,
    auth_mode: str | None = None,
    model: str | None = None,
    realtime_url: str | None = None,
    omni_mode: str | None = None,
    protocol_version: str | None = None,
    allow_unauthenticated: bool = False,
) -> tuple[str, dict[str, str], str, str]:
    """Resolve (ws_url, headers, auth_mode_label, protocol_version) for a o5 WS session."""
    ai = _ai_cfg(cfg)
    rt = _rt_cfg(cfg)
    key = str(api_key if api_key is not None else ai.get("api_key", "") or "").strip()
    mode = str(auth_mode if auth_mode is not None else ai.get("auth_mode", "") or "").strip()
    raw_url = str(realtime_url if realtime_url is not None else _derive_realtime_url(cfg)).strip()
    if not raw_url:
        raise O5AuthError("未配置 realtime_url", code="unconfigured")
    if raw_url.startswith("http://"):
        raw_url = "ws://" + raw_url[len("http://") :]
    elif raw_url.startswith("https://"):
        raw_url = "wss://" + raw_url[len("https://") :]
    model_id = str(model if model is not None else ai.get("model", "MiniCPM-o-5.5") or "MiniCPM-o-5.5").strip()
    omni = str(omni_mode if omni_mode is not None else rt.get("omni_mode", "video") or "video").strip()
    pv = normalize_protocol_version(
        protocol_version if protocol_version is not None else rt.get("protocol_version", "5"),
        "5",
    )
    if pv == "auto":
        pv = "5"
    try:
        ws_url = build_realtime_ws_url(
            raw_url, model=model_id, omni_mode=omni, protocol_version=pv
        )
    except ValueError as exc:
        raise O5RealtimeError(str(exc), code="invalid_url") from exc
    signer = device_signer
    if key:
        headers = {"Authorization": f"Bearer {key}"}
        label = "bearer"
    else:
        if signer is None and mode in ("", "modelbest_devsig"):
            signer = load_modelbest_signer()
        if signer is None:
            if allow_unauthenticated:
                headers = {}
                label = "none"
            else:
                raise O5AuthError(
                    "未配置 API Key，且未检测到 ModelBest 设备绑定签名",
                    code="unconfigured",
                )
        else:
            try:
                headers = build_realtime_headers(ws_url, device_signer=signer, auth_mode="modelbest_devsig")
            except Exception as exc:
                raise O5AuthError(f"设备握手签名失败: {exc}", code="signing_failed") from exc
            label = "modelbest_devsig"
    return ws_url, headers, label, pv


_COMMIT_ACTION_RE = re.compile(
    r"^(?:好的|好呀|没问题|收到|明白|行|嗯好的|嗯)[，,。！!\s]*"
    r"(?:我)?(?:这就|马上|立刻|正在|现在|已)?(?:为您|帮你|帮您|给您|替你|替您)?"
    r"(打开|开启|关闭|关掉|关上|调暗|调亮)\s*([^，,。！!？?\s]{1,18})"
)
_NEGATION_PREFIX_RE = re.compile(r"(?:不|别|不要|没|未|先不|暂不)(?:帮|给|替|为)?(?:您|你)?(?:打开|开启|关闭|关掉|关上)")


def _parse_committed_device_action(
    reply_text: str,
    cfg: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Extract a conservative (tool_name, args) only from explicit assistant commitments.

    Used only when ``MiniCPM-o-5.5`` in ``full_duplex`` mode verbally confirms a safe
    local smart-home action (e.g. '好的，这就为您关闭沙发灯。') without emitting a
    native ``tool_call`` event. Never triggers high-risk domains like ``lock``.
    """
    text = str(reply_text or "").strip()
    if not text or _NEGATION_PREFIX_RE.search(text):
        return None
    m = _COMMIT_ACTION_RE.search(text)
    if not m:
        return None
    verb, target = m.group(1), m.group(2).strip()
    if not target:
        return None
    # Match configured scenes first
    scenes = cfg.get("scenes") if isinstance(cfg, dict) else []
    for sc in scenes or []:
        if not isinstance(sc, dict):
            continue
        names = [str(sc.get("name", "")).strip()] + [str(a).strip() for a in (sc.get("aliases") or [])]
        if any(n and (n in target or target in n) for n in names if n):
            return "ha_trigger_scene", {"scene_id": str(sc.get("id", "")), "source": "voice:o5_fallback"}
    # Match configured safe devices by longest name/alias
    candidates: list[tuple[str, dict[str, Any]]] = []
    for room in (cfg.get("rooms") if isinstance(cfg, dict) else []) or []:
        if not isinstance(room, dict):
            continue
        for dev in room.get("devices") or []:
            if not isinstance(dev, dict):
                continue
            eid = str(dev.get("entity_id", "")).strip()
            dtype = str(dev.get("type", "")).strip().lower()
            if not eid or dtype not in ("light", "cover", "switch"):
                continue
            names = [str(dev.get("name", "")).strip()] + [str(a).strip() for a in (dev.get("aliases") or [])]
            for nm in names:
                if nm:
                    candidates.append((nm, dev))
    candidates.sort(key=lambda pair: len(pair[0]), reverse=True)
    matched: dict[str, Any] | None = None
    norm_target = re.sub(r"\s+", "", target).lower()
    for nm, dev in candidates:
        norm_nm = re.sub(r"\s+", "", nm).lower()
        if norm_nm and (norm_nm == norm_target or norm_nm in norm_target or norm_target in norm_nm):
            matched = dev
            break
    if matched is None:
        return None
    eid = str(matched["entity_id"]).strip()
    dtype = str(matched.get("type", "")).strip().lower()
    is_on = verb in ("打开", "开启", "调亮", "调暗")
    if dtype == "light":
        args: dict[str, Any] = {"entity_id": eid, "on": is_on}
        if verb == "调暗":
            args["brightness_pct"] = 25
        elif verb == "调亮":
            args["brightness_pct"] = 100
        return "ha_control_light", args
    if dtype == "cover":
        return "ha_control_cover", {"entity_id": eid, "action": "open" if is_on else "close"}
    if dtype == "switch":
        return "ha_call_service", {
            "domain": "switch",
            "service": "turn_on" if is_on else "turn_off",
            "entity_id": eid,
        }
    return None


def _default_system_prompt(cfg: dict[str, Any], store: Any = None) -> str:
    rt = _rt_cfg(cfg)
    override = str(rt.get("system_prompt", "") or "").strip()
    if override:
        return override
    rooms_ctx: list[dict[str, Any]] = []
    for room in cfg.get("rooms", []) if isinstance(cfg, dict) else []:
        if not isinstance(room, dict):
            continue
        rooms_ctx.append(
            {
                "room": room.get("name", room.get("id", "")),
                "devices": [
                    {
                        "name": d.get("name", ""),
                        "aliases": [str(a) for a in (d.get("aliases") or []) if str(a).strip()],
                        "entity_id": d.get("entity_id", ""),
                        "type": d.get("type", ""),
                    }
                    for d in room.get("devices", [])
                    if isinstance(d, dict)
                ],
            }
        )
    scenes_ctx = [
        {"id": s.get("id", ""), "name": s.get("name", "")}
        for s in (cfg.get("scenes", []) if isinstance(cfg, dict) else [])
        if isinstance(s, dict)
    ]
    protected = []
    try:
        ha = cfg.get("home_assistant", {}) if isinstance(cfg, dict) else {}
        protected = list((ha or {}).get("protected_entities", []))
    except Exception:
        protected = []
    return (
        f"{DEFAULT_SYSTEM_PROMPT}\n"
        f"房间与设备: {json.dumps(rooms_ctx, ensure_ascii=False)}\n"
        f"可用场景: {json.dumps(scenes_ctx, ensure_ascii=False)}\n"
        f"受保护禁止控制的实体模式: {json.dumps(protected, ensure_ascii=False)}"
    )


def _vision_epoch(vision: Any) -> int:
    if vision is None:
        return 0
    fn = getattr(vision, "_current_privacy_epoch", None)
    if callable(fn):
        try:
            return int(fn())
        except Exception:
            pass
    try:
        return int(getattr(vision, "_privacy_epoch", 0))
    except Exception:
        return 0


class O5RealtimeSession:
    """Single realtime voice+vision+tool session in an isolated asyncio thread."""

    def __init__(
        self,
        cfg: dict[str, Any],
        store: Any = None,
        tools: Any = None,
        vision_pipeline: Any = None,
        wake_listener: Any = None,
        vlm_client: Any = None,
        *,
        device_signer: Any = None,
        ws_connect: Any = None,
        audio_pipeline: Any = None,
        budget_guard: Callable[[int], bool] | None = None,
        on_state: Callable[[str], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        on_reply: Callable[[str], None] | None = None,
        on_tool_call: Callable[[ToolCallEvent, dict[str, Any]], None] | None = None,
        manage_wake: bool = True,
        unit_interval_s: float | None = None,
        connect_timeout_s: float | None = None,
        connect_retries: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        **kwargs: Any,
    ) -> None:
        if vision_pipeline is None:
            vision_pipeline = kwargs.pop("vision", None)
        if audio_pipeline is None:
            audio_pipeline = kwargs.pop("audio", None) or kwargs.pop("duplex_audio", None)
        self.audio_mgr = kwargs.pop("audio_mgr", None)
        if wake_listener is None:
            wake_listener = kwargs.pop("wake", None)
        if ws_connect is None:
            ws_connect = kwargs.pop("connect_fn", None) or kwargs.pop("ws_connect_fn", None)
        if device_signer is None:
            device_signer = kwargs.pop("signer", None)
        if budget_guard is None:
            budget_guard = kwargs.pop("budget_check", None)
        if on_state is None:
            on_state = kwargs.pop("state_callback", None)
        self.base_dir = kwargs.pop("base_dir", None)

        self.cfg = cfg
        self.store = store
        self.tools = tools
        self.vision = vision_pipeline
        self.wake_listener = wake_listener
        self.vlm_client = vlm_client
        self.device_signer = device_signer
        self._ws_connect = ws_connect
        self._budget_guard = budget_guard
        self._on_state = on_state
        self._on_transcript = on_transcript
        self._on_reply = on_reply
        self._on_tool_call = on_tool_call
        self.manage_wake = bool(manage_wake)
        self._clock = clock
        self._unit_interval_s = float(
            unit_interval_s
            if unit_interval_s is not None
            else _rt_cfg(cfg).get("unit_interval_s", 1.0) or 1.0
        )
        self._unit_interval_s = max(0.01, self._unit_interval_s)
        connect_timeout = (
            connect_timeout_s
            if connect_timeout_s is not None
            else float(_rt_cfg(cfg).get("connect_timeout_s", DEFAULT_CONNECT_TIMEOUT_S) or DEFAULT_CONNECT_TIMEOUT_S)
        )
        self._connect_timeout_s = max(1.0, connect_timeout)

        rt = _rt_cfg(cfg)
        self.protocol_version = normalize_protocol_version(rt.get("protocol_version", "5"), "5")
        self.omni_mode = str(rt.get("omni_mode", "video") or "video").strip().lower()
        self.mode = normalize_o5_mode(rt.get("mode", "full_duplex"), "full_duplex")
        self.input_mode = str(rt.get("input_mode", "fc_duplex") or "fc_duplex").strip().lower()
        self.voice = str(rt.get("voice", DEFAULT_VOICE) or DEFAULT_VOICE)
        self.enable_video = bool(rt.get("enable_video", True))
        self.video_jpeg_quality = int(rt.get("video_jpeg_quality", 60) or 60)
        self.idle_timeout_s = float(rt.get("idle_timeout_s", 25.0) or 25.0)
        self.max_session_s = float(rt.get("max_session_s", 180.0) or 180.0)
        self.allow_barge_in = bool(rt.get("allow_barge_in", True))
        self.fallback_to_legacy_voice = bool(rt.get("fallback_to_legacy_voice", True))
        self.audio_output_format = normalize_audio_output_format(
            rt.get("audio_output_format", "auto")
        )
        retries_raw = (
            connect_retries
            if connect_retries is not None
            else rt.get("connect_retries", 1)
        )
        try:
            self._connect_retries = max(0, min(2, int(retries_raw if retries_raw is not None else 1)))
        except (TypeError, ValueError):
            self._connect_retries = 1

        self._audio = audio_pipeline
        self._owns_audio = audio_pipeline is None
        self.codec = O5ProtocolCodec(
            self.protocol_version,
            audio_output_format=self.audio_output_format,
        )
        self.state = "idle"
        self.last_state = "idle"
        self.outcome: str | None = None
        self.last_error = ""
        self.error_code = ""
        self.session_id = ""
        self.auth_mode = ""
        self.ws_url = ""
        self.latency_ms = 0.0
        self.units_sent = 0
        self.frames_sent = 0
        self.reply_text = ""
        self.transcript = ""
        self.tools_executed: list[dict[str, Any]] = []
        self.frame_log: list[dict[str, Any]] = []
        self.was_ready = False
        self.stop_reason = ""

        self._stop_event = threading.Event()
        self._external_stop = False
        self._last_connect_exc: BaseException | None = None
        self._attempt_can_retry = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_stop: asyncio.Event | None = None
        self._ws: Any = None
        self._ready_ts = 0.0
        self._last_activity_ts = 0.0
        self._privacy_was_on = False
        self._last_barge_flush = -10.0
        self._force_listen_next = False
        self._reset_reply_on_next_text = False
        self._turn_tool_called = False
        self._tool_tasks: set[asyncio.Task[Any]] = set()
        self._started_lock = threading.Lock()

    # ---------------- public lifecycle ----------------

    @property
    def is_running(self) -> bool:
        th = self._thread
        return bool(th is not None and th.is_alive())

    @property
    def result(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "state": self.state,
            "session_id": self.session_id,
            "auth_mode": self.auth_mode,
            "latency_ms": self.latency_ms,
            "error": self.last_error,
            "error_code": self.error_code,
            "units_sent": self.units_sent,
            "frames_sent": self.frames_sent,
        }

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.last_state = state
            cb = self._on_state
            if cb is not None:
                try:
                    cb(state)
                except Exception:
                    pass

    def start(self) -> "O5RealtimeSession":
        with self._started_lock:
            if self.is_running:
                return self
            self._stop_event.clear()
            self._external_stop = False
            self._last_connect_exc = None
            self.outcome = None
            self.last_error = ""
            self.error_code = ""
            self.stop_reason = ""
            self.was_ready = False
            self.units_sent = 0
            self.frames_sent = 0
            self.reply_text = ""
            self._reset_reply_on_next_text = False
            self._turn_tool_called = False
            self.frame_log.clear()
            self.tools_executed.clear()
            self.codec = O5ProtocolCodec(
                self._protocol_version_effective(),
                audio_output_format=self.audio_output_format,
            )
            self._thread = threading.Thread(
                target=self._thread_main, name="pinea-o5-realtime", daemon=True
            )
            self._thread.start()
        return self

    def join(self, timeout: float | None = None) -> bool:
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=timeout)
            return not th.is_alive()
        return True

    def wait(self, timeout: float | None = None) -> dict[str, Any]:
        self.join(timeout=timeout)
        return self.result

    def run(self) -> dict[str, Any]:
        self.start()
        self.join()
        return self.result

    def stop(self, reason: str = "user_stop", timeout: float = 3.0) -> None:
        self._external_stop = True
        if not self.stop_reason:
            self.stop_reason = reason
        self._stop_event.set()
        loop = self._loop
        async_stop = self._async_stop
        if loop is not None and async_stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(async_stop.set)
            except Exception:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=timeout)

    def close(self) -> None:
        self.stop("user_stop")

    # ---------------- internal thread / async ----------------

    def _protocol_version_effective(self) -> str:
        pv = normalize_protocol_version(_rt_cfg(self.cfg).get("protocol_version", self.protocol_version), "5")
        return "5" if pv == "auto" else pv

    def _get_audio(self) -> Any:
        if self._audio is None:
            self._audio = DuplexAudioPipeline(
                self.cfg,
                audio_mgr=self.audio_mgr,
                wake_listener=self.wake_listener,
            )
        return self._audio

    def _check_budget(self) -> bool:
        if self._budget_guard is not None:
            try:
                res = self._budget_guard(0)
                if inspect.isawaitable(res):
                    res = False
                return bool(res)
            except Exception:
                return False
        if self.vlm_client is not None:
            fn = getattr(self.vlm_client, "try_consume_budget", None)
            if not callable(fn):
                fn = getattr(self.vlm_client, "_consume_budget", None)
            if callable(fn):
                try:
                    return bool(fn(0))
                except Exception:
                    return False
        return True

    def _refund_budget(self) -> None:
        """Best-effort rollback of a pre-deducted budget unit when connect/handshake fails."""
        if self._budget_guard is not None:
            for name in ("refund_budget", "refund", "release_budget"):
                fn = getattr(self._budget_guard, name, None)
                if callable(fn):
                    try:
                        fn()
                        return
                    except Exception:
                        pass
            logger.debug("budget_guard refund unavailable; pre-deducted unit kept")
            return
        client = self.vlm_client
        if client is None:
            return
        for name in ("refund_budget", "_refund_budget", "release_budget"):
            fn = getattr(client, name, None)
            if callable(fn):
                try:
                    fn()
                    return
                except Exception:
                    pass
        logger.debug("vlm_client refund unavailable; pre-deducted unit kept")

    def _thread_main(self) -> None:
        wake_paused = False
        try:
            if self.manage_wake and self.wake_listener is not None:
                pause = getattr(self.wake_listener, "pause", None)
                if callable(pause):
                    try:
                        pause(wait_timeout_s=2.5)
                        wake_paused = True
                    except Exception:
                        pass
            asyncio.run(self._async_main())
        except (Exception, asyncio.CancelledError) as exc:
            safe_err = _redact_secret_text(exc, str(_ai_cfg(self.cfg).get("api_key", "") or ""))
            logger.warning("o5 realtime session error: %s", safe_err)
            if not self.outcome:
                self.outcome = "failed"
            if not self.last_error:
                self.last_error = safe_err
            if not self.error_code:
                self.error_code = getattr(exc, "code", "error")
            self._set_state("idle")
        finally:
            # Always release any local audio resources.
            try:
                audio = self._audio
                if audio is not None:
                    try:
                        audio.flush_output()
                    except Exception:
                        pass
                    try:
                        audio.close()
                    except Exception:
                        pass
                if self._owns_audio:
                    self._audio = None
            except Exception:
                pass
            if not self.outcome:
                self.outcome = "failed" if not self.was_ready else "completed"
            if self.outcome in ("idle", "max_session", "privacy", "cancelled", "completed", "failed"):
                self._set_state("idle")
            if self.manage_wake and self.wake_listener is not None and not _store_privacy(self.store):
                resume = getattr(self.wake_listener, "resume", None)
                if callable(resume):
                    try:
                        resume()
                    except Exception:
                        pass
            self._loop = None
            self._async_stop = None
            self._ws = None

    def _privacy_snapshot(self) -> bool:
        return _store_privacy(self.store)

    def _video_allowed(self) -> bool:
        if not self.enable_video or self.omni_mode != "video":
            return False
        if self._privacy_snapshot():
            return False
        try:
            url = str(_ai_cfg(self.cfg).get("realtime_url") or _ai_cfg(self.cfg).get("api_base") or "")
            allowed, _reason = is_cloud_upload_allowed(
                url, self.cfg, _arming_mode(self.cfg, self.store), "qa"
            )
            return bool(allowed)
        except Exception:
            return False

    def _capture_frame_safely(self) -> bytes | None:
        if not self._video_allowed():
            return None
        vision = self.vision
        if vision is None:
            return None
        before_epoch = _vision_epoch(vision)
        try:
            fn = getattr(vision, "capture_sanitized_jpeg", None)
            if not callable(fn):
                return None
            try:
                jpeg = fn(
                    max_width=VIDEO_WIDTH,
                    quality=self.video_jpeg_quality,
                    apply_masks=True,
                )
            except TypeError:
                jpeg = fn(VIDEO_WIDTH, self.video_jpeg_quality, True)
            if not isinstance(jpeg, (bytes, bytearray)) or not jpeg:
                return None
            data = bytes(jpeg)
            if not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
                return None
        except Exception as exc:
            logger.debug("o5 frame capture skipped: %s", exc)
            return None
        if self._privacy_snapshot():
            return None
        after_epoch = _vision_epoch(vision)
        if after_epoch != before_epoch:
            return None
        return data

    def _note_activity(self) -> None:
        self._last_activity_ts = self._clock()

    def _execute_tool_sync(self, ev: ToolCallEvent) -> dict[str, Any]:
        if self.tools is None:
            return {"ok": False, "error": "tools_unavailable"}
        try:
            res = self.tools.execute(ev.name, dict(ev.arguments or {}))
            if not isinstance(res, dict):
                res = {"ok": bool(res)}
            return res
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    async def _send_tool_result(self, ws: Any, ev: ToolCallEvent, res: dict[str, Any]) -> None:
        try:
            content = json.dumps(res, ensure_ascii=False)
        except Exception:
            content = str(res)
        msg = self.codec.build_tool_result_done(ev.tool_call_id, content)
        try:
            await ws_send_json(ws, msg)
        except Exception as exc:
            logger.debug("o5 tool result send failed: %s", exc)

    def _schedule_tool_call(self, ws: Any, ev: ToolCallEvent) -> None:
        task = asyncio.create_task(self._handle_tool_call(ws, ev))
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _handle_tool_call(self, ws: Any, ev: ToolCallEvent) -> None:
        self._turn_tool_called = True
        logger.info("o5 tool_call received: name=%s args=%s", ev.name, ev.arguments)
        try:
            res = await asyncio.wait_for(
                asyncio.to_thread(self._execute_tool_sync, ev),
                timeout=TOOL_CALL_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning("o5 tool call timeout after %.1fs: %s", TOOL_CALL_TIMEOUT_S, ev.name)
            res = {"ok": False, "error": "tool_timeout"}
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        logger.info("o5 tool_call result: name=%s ok=%s error=%s", ev.name, res.get("ok"), res.get("error", ""))
        self.tools_executed.append(
            {"tool_call_id": ev.tool_call_id, "name": ev.name, "arguments": ev.arguments, "result": res}
        )
        if self._on_tool_call is not None:
            try:
                self._on_tool_call(ev, res)
            except Exception:
                pass
        await self._send_tool_result(ws, ev, res)
        if self.state == "thinking":
            self._set_state("listening")
        self._note_activity()

    async def _receiver_loop(self, ws: Any, ready_evt: asyncio.Event) -> None:
        recv_task: asyncio.Task[Any] | None = None
        try:
            while not self._stop_complete():
                if recv_task is None or recv_task.done():
                    try:
                        recv_task = asyncio.ensure_future(ws_recv(ws))
                    except Exception as exc:
                        if not self.was_ready:
                            self._last_connect_exc = exc
                            if (
                                self._attempt_can_retry
                                and not self._external_stop
                                and _is_transient_ws_error(exc, "")
                            ):
                                safe_err = _redact_secret_text(exc, str(_ai_cfg(self.cfg).get("api_key", "") or ""))
                                logger.warning("o5 realtime transient recv setup failure: %s; will retry", safe_err)
                            else:
                                self._mark_failure("connection_lost", str(exc))
                        self._request_async_stop("connection_closed")
                        return
                stop_waiter = asyncio.ensure_future(self._async_stop.wait()) if self._async_stop else None
                wait_set = [recv_task] + ([stop_waiter] if stop_waiter else [])
                done, _pending = await asyncio.wait(
                    wait_set, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
                )
                if stop_waiter is not None and stop_waiter in done:
                    # leave recv task for outer cleanup; wait briefly for result if already done
                    try:
                        pass
                    finally:
                        pass
                elif stop_waiter is not None and not stop_waiter.done():
                    stop_waiter.cancel()
                if recv_task in done:
                    try:
                        raw = recv_task.result()
                    except Exception as exc:
                        recv_task = None
                        if not self.was_ready:
                            self._last_connect_exc = exc
                            if (
                                self._attempt_can_retry
                                and not self._external_stop
                                and _is_transient_ws_error(exc, "")
                            ):
                                safe_err = _redact_secret_text(exc, str(_ai_cfg(self.cfg).get("api_key", "") or ""))
                                logger.warning("o5 realtime transient handshake disconnect: %s; will retry", safe_err)
                            else:
                                self._mark_failure("handshake_failed", str(exc))
                        self._request_async_stop("connection_closed")
                        return
                    recv_task = None
                    if raw is None:
                        continue
                    await self._handle_server_message(ws, raw, ready_evt)
                    if self._stop_requested_async():
                        return
                elif self._stop_requested_async():
                    return
        finally:
            if recv_task is not None and not recv_task.done():
                recv_task.cancel()
                try:
                    await recv_task
                except BaseException:
                    pass

    def _request_async_stop(self, reason: str) -> None:
        if not self.stop_reason:
            self.stop_reason = reason
        try:
            self._stop_event.set()
        except Exception:
            pass
        if self._async_stop is not None:
            try:
                self._async_stop.set()
            except Exception:
                pass

    def _stop_requested_async(self) -> bool:
        try:
            if self._stop_event.is_set():
                return True
            if self._async_stop is not None and self._async_stop.is_set():
                return True
        except Exception:
            pass
        return False

    def _stop_complete(self) -> bool:
        return self._stop_requested_async() or bool(self.stop_reason)

    def _mark_failure(self, code: str, message: str) -> None:
        safe_msg = _redact_secret_text(message, str(_ai_cfg(self.cfg).get("api_key", "") or ""))
        self.outcome = "failed"
        self.error_code = code
        self.last_error = safe_msg
        if self.store is not None:
            try:
                self.store.update_voice(phase="error", error=safe_msg)
            except Exception:
                pass

    async def _run_committed_fallback_async(
        self,
        tool_name: str,
        args: dict[str, Any],
        reply_snapshot: str,
    ) -> None:
        def _exec() -> dict[str, Any]:
            if self.tools is None:
                return {"ok": False, "error": "tools_unavailable"}
            try:
                res = self.tools.execute(tool_name, args)
                return res if isinstance(res, dict) else {"ok": bool(res)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        try:
            res = await asyncio.wait_for(asyncio.to_thread(_exec), timeout=TOOL_CALL_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning("o5 fallback action timeout after %.1fs: %s", TOOL_CALL_TIMEOUT_S, tool_name)
            res = {"ok": False, "error": "tool_timeout"}
        logger.info(
            "o5 fallback local action (no native tool_call): tool=%s args=%s ok=%s error=%s reply=%r",
            tool_name,
            args,
            res.get("ok"),
            res.get("error", ""),
            reply_snapshot,
        )
        self.tools_executed.append(
            {"tool_call_id": "o5_fallback", "name": tool_name, "arguments": args, "result": res}
        )
        if self._on_tool_call is not None:
            try:
                ev = ToolCallEvent(tool_call_id="o5_fallback", name=tool_name, arguments=args)
                self._on_tool_call(ev, res)
            except Exception:
                pass

    async def _handle_server_message(self, ws: Any, raw: Any, ready_evt: asyncio.Event) -> None:
        ev = self.codec.parse_server_event(raw)
        if isinstance(ev, ReadyEvent):
            self.session_id = ev.session_id
            self.was_ready = True
            if not ready_evt.is_set():
                ready_evt.set()
            logger.info("o5 realtime ready: session_id=%s url=%s", self.session_id, self.ws_url)
            self._set_state("listening")
            self._note_activity()
            return
        if isinstance(ev, QueuedEvent):
            self._set_state("connecting")
            return
        if isinstance(ev, QueueDoneEvent):
            return
        if isinstance(ev, TextDeltaEvent):
            if not ev.text:
                return
            if self._reset_reply_on_next_text:
                self.reply_text = ""
                self._reset_reply_on_next_text = False
                self._turn_tool_called = False
            self.reply_text += ev.text
            if self.store is not None:
                try:
                    self.store.update_voice(reply=self.reply_text, phase="speaking")
                except Exception:
                    pass
            if self._on_reply is not None:
                try:
                    self._on_reply(self.reply_text)
                except Exception:
                    pass
            self._note_activity()
            return
        if isinstance(ev, AudioDeltaEvent):
            if self._reset_reply_on_next_text:
                self.reply_text = ""
                self._reset_reply_on_next_text = False
                if self.store is not None:
                    try:
                        self.store.update_voice(reply="", phase="speaking")
                    except Exception:
                        pass
                if self._on_reply is not None:
                    try:
                        self._on_reply("")
                    except Exception:
                        pass
            audio = self._get_audio()
            try:
                audio.write_pcm_24k(ev.pcm16)
            except Exception as exc:
                logger.debug("o5 audio write error: %s", exc)
            self._set_state("speaking")
            if self.store is not None:
                try:
                    self.store.update_voice(phase="speaking")
                except Exception:
                    pass
            self._note_activity()
            return
        if isinstance(ev, ListenEvent):
            if not self._turn_tool_called and self.tools is not None and self.reply_text:
                reply_snapshot = self.reply_text
                parsed = _parse_committed_device_action(reply_snapshot, self.cfg)
                if parsed is not None:
                    self._turn_tool_called = True
                    tool_name, args = parsed
                    fb_task = asyncio.create_task(
                        self._run_committed_fallback_async(tool_name, args, reply_snapshot)
                    )
                    self._tool_tasks.add(fb_task)
                    fb_task.add_done_callback(self._tool_tasks.discard)
            self._reset_reply_on_next_text = True
            self._turn_tool_called = False
            self._set_state("listening")
            if self.store is not None:
                try:
                    self.store.update_voice(phase="listening")
                except Exception:
                    pass
            self._note_activity()
            return
        if isinstance(ev, SpeakEvent):
            self._set_state("speaking")
            self._note_activity()
            return
        if isinstance(ev, StateEvent):
            if ev.state in ("listen", "listening"):
                self._reset_reply_on_next_text = True
                self._set_state("listening")
                self._note_activity()
            elif ev.state in ("speak", "speaking"):
                self._set_state("speaking")
            return
        if isinstance(ev, DoneEvent):
            if self.state == "speaking":
                self._set_state("listening")
                self._note_activity()
            return
        if isinstance(ev, ToolCallEvent):
            self._set_state("thinking")
            if self.store is not None:
                try:
                    self.store.update_voice(phase="thinking")
                except Exception:
                    pass
            self._note_activity()
            self._schedule_tool_call(ws, ev)
            return
        if isinstance(ev, ErrorEvent):
            self._mark_failure(ev.code or "server_error", ev.message or "服务端返回错误")
            self._request_async_stop("error")
            return
        if isinstance(ev, ClosedEvent):
            if not self.was_ready:
                self._mark_failure("closed_before_ready", ev.reason or "会话在建连前被关闭")
                self._request_async_stop("failed")
            else:
                self._request_async_stop("server_closed")
            return

    async def _sender_loop(self, ws: Any) -> None:
        start = self._clock()
        index = 0
        while not self._stop_complete():
            target = start + index * self._unit_interval_s
            delay = target - self._clock()
            if delay > 0:
                await self._interruptible_sleep(delay)
                if self._stop_complete():
                    break
            audio = self._get_audio()
            try:
                pcm = await asyncio.to_thread(audio.read_unit_16k)
            except Exception:
                pcm = b""
            if not isinstance(pcm, (bytes, bytearray)):
                pcm = b""
            unit = pad_audio_unit_16k(bytes(pcm), UNIT_BYTES_16K_PCM16)
            frames: list[bytes] = []
            frame_metric: dict[str, Any] = {"unit": index, "sent": False}
            if self.enable_video and self.omni_mode == "video":
                jpeg = await asyncio.to_thread(self._capture_frame_safely)
                if jpeg:
                    frames.append(jpeg)
                    frame_metric["sent"] = True
                    frame_metric["bytes"] = len(jpeg)
                    self.frames_sent += 1
            self.frame_log.append(frame_metric)
            force_listen = False
            if self._force_listen_next:
                force_listen = True
                self._force_listen_next = False
            msg = self.codec.build_input_append(unit, frames, force_listen=force_listen)
            try:
                await ws_send_json(ws, msg)
            except Exception as exc:
                logger.debug("o5 input.append failed: %s", exc)
                if not self.was_ready:
                    self._mark_failure("send_failed", str(exc))
                self._request_async_stop("connection_closed")
                return
            self.units_sent += 1
            # Clear temporary frame bytes promptly.
            frames.clear()
            jpeg = None
            index += 1
            if self._stop_complete():
                break
            next_target = start + index * self._unit_interval_s
            wait_s = next_target - self._clock()
            if wait_s > 0:
                await self._interruptible_sleep(wait_s)

    async def _interruptible_sleep(self, delay_s: float) -> None:
        if delay_s <= 0:
            return
        if self._async_stop is None:
            await asyncio.sleep(delay_s)
            return
        try:
            await asyncio.wait_for(self._async_stop.wait(), timeout=delay_s)
        except asyncio.TimeoutError:
            pass

    def _handle_barge_in(self) -> None:
        audio = self._get_audio()
        try:
            audio.flush_output()
        except Exception:
            pass
        self.reply_text = ""
        self._reset_reply_on_next_text = False
        self._turn_tool_called = False
        self._set_state("listening")
        self._force_listen_next = True
        self._last_barge_flush = self._clock()
        self._note_activity()
        if self.store is not None:
            try:
                self.store.update_voice(phase="listening", reply="")
            except Exception:
                pass
        if self._on_reply is not None:
            try:
                self._on_reply("")
            except Exception:
                pass

    async def _monitor_loop(self) -> None:
        while not self._stop_complete():
            now = self._clock()
            privacy = self._privacy_snapshot()
            if privacy and not self._privacy_was_on:
                self.outcome = "privacy"
                self._get_audio().flush_output()
                self._request_async_stop("privacy")
                return
            self._privacy_was_on = privacy
            audio = self._audio
            playing = False
            mic_db = -60.0
            if audio is not None:
                try:
                    playing = bool(audio.is_playing())
                except Exception:
                    playing = False
                try:
                    mic_db = float(getattr(audio, "mic_db", -60.0))
                except Exception:
                    mic_db = -60.0
            if self.allow_barge_in and playing and mic_db > BARGE_IN_DB_THRESHOLD:
                if (now - self._last_barge_flush) > 0.3:
                    self._handle_barge_in()
                    now = self._clock()
            if self.max_session_s > 0 and (now - self._ready_ts) >= self.max_session_s:
                self.outcome = "max_session"
                self._request_async_stop("max_session_s")
                return
            if (
                self.state == "speaking"
                and not playing
                and self.idle_timeout_s > 0
                and (now - self._last_activity_ts) >= self.idle_timeout_s
            ):
                logger.debug("speaking state stalled without playback; falling back to listening")
                self._set_state("listening")
                self._force_listen_next = True
                if self.store is not None:
                    try:
                        self.store.update_voice(phase="listening")
                    except Exception:
                        pass
                now = self._clock()
            if (
                self.idle_timeout_s > 0
                and self.state in ("listening", "ready", "thinking")
                and not playing
                and (now - self._last_activity_ts) >= self.idle_timeout_s
            ):
                self.outcome = "idle"
                self._request_async_stop("idle_timeout")
                return
            try:
                await asyncio.wait_for(self._async_stop.wait(), timeout=0.08)
            except asyncio.TimeoutError:
                pass
            except Exception:
                await asyncio.sleep(0.08)

    async def _async_main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._async_stop = asyncio.Event()
        if self._stop_event.is_set():
            self._async_stop.set()
            self.outcome = self.outcome or "cancelled"
            return
        self._set_state("connecting")
        if self.store is not None:
            try:
                self.store.update_voice(open=True, phase="connecting", error="", reply="")
            except Exception:
                pass
        if not self._check_budget():
            self._mark_failure("budget_exhausted", "今日对话预算已用尽")
            self.outcome = "failed"
            return
        budget_charged = True
        max_attempts = 1 + self._connect_retries
        secret_key = str(_ai_cfg(self.cfg).get("api_key", "") or "")
        tts_ref_wav = load_reference_wav_bytes(self.voice, base_dir=self.base_dir)
        ws: Any = None
        receiver_task: asyncio.Task[Any] | None = None
        sender_task: asyncio.Task[Any] | None = None
        monitor_task: asyncio.Task[Any] | None = None
        try:
            for attempt in range(max_attempts):
                self._last_connect_exc = None
                self._attempt_can_retry = (attempt + 1 < max_attempts)
                try:
                    ws_url, headers, auth_label, pv = resolve_o5_ws_target(
                        self.cfg, device_signer=self.device_signer
                    )
                except Exception as exc:
                    safe_err = _redact_secret_text(exc, secret_key)
                    self.outcome = "failed"
                    self.error_code = getattr(exc, "code", "unconfigured")
                    self.last_error = safe_err
                    if self.store is not None:
                        try:
                            self.store.update_voice(phase="error", error=safe_err)
                        except Exception:
                            pass
                    return
                self.ws_url = ws_url
                self.auth_mode = auth_label
                self.protocol_version = pv
                self.codec = O5ProtocolCodec(
                    pv, audio_output_format=self.audio_output_format
                )
                ready_evt = asyncio.Event()
                connect_started = self._clock()
                ws = None
                receiver_task = None
                sender_task = None
                monitor_task = None
                stream_ctx = open_o5_ws(
                    ws_url,
                    headers,
                    connect_fn=self._ws_connect,
                    timeout_s=self._connect_timeout_s,
                )
                retry_next = False
                try:
                    ws = await stream_ctx.__aenter__()
                    self._ws = ws
                    init_msg = self.codec.build_session_init(
                        _default_system_prompt(self.cfg, self.store),
                        tools=self._available_tools(),
                        generate_audio=True,
                        voice=self.voice,
                        tts_prompt_audio_wav=tts_ref_wav,
                        mode=self.mode,
                        omni_mode=self.omni_mode,
                        input_mode=self.input_mode,
                        protocol_version=pv,
                    )
                    await ws_send_json(ws, init_msg)
                    receiver_task = asyncio.create_task(self._receiver_loop(ws, ready_evt))
                    ready_wait = asyncio.create_task(ready_evt.wait())
                    stop_wait = asyncio.create_task(self._async_stop.wait())
                    try:
                        done_r, _pending_r = await asyncio.wait(
                            [ready_wait, stop_wait],
                            timeout=self._connect_timeout_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        for w in (ready_wait, stop_wait):
                            if not w.done():
                                w.cancel()
                    if ready_wait not in done_r:
                        if stop_wait in done_r:
                            if (
                                not self._external_stop
                                and not self.was_ready
                                and attempt + 1 < max_attempts
                                and _is_transient_ws_error(self._last_connect_exc, self.error_code)
                            ):
                                retry_next = True
                            elif self.outcome == "failed":
                                return
                            elif not self.was_ready:
                                self._mark_failure("handshake_failed", self.last_error or "建连握手失败")
                                self.outcome = "failed"
                                return
                            else:
                                return
                        else:
                            if not self._external_stop and attempt + 1 < max_attempts:
                                logger.warning(
                                    "o5 realtime handshake timeout (attempt %d/%d); retrying once",
                                    attempt + 1,
                                    max_attempts,
                                )
                                retry_next = True
                            else:
                                self._mark_failure("handshake_timeout", "等待 session.created 超时")
                                self.outcome = "failed"
                                self._request_async_stop("handshake_timeout")
                                return
                    if not retry_next:
                        self._attempt_can_retry = False
                        if self.outcome == "failed" or self._stop_requested_async():
                            if not self.outcome:
                                self.outcome = "failed"
                            return
                        self.latency_ms = round((self._clock() - connect_started) * 1000.0, 1)
                        audio = self._get_audio()
                        open_fn = getattr(audio, "open", None) or getattr(audio, "start", None)
                        if callable(open_fn):
                            try:
                                await asyncio.to_thread(open_fn)
                            except Exception as exc:
                                logger.debug("duplex audio open failed: %s", exc)
                        if self.store is not None and getattr(audio, "on_mic_level", None) is None:
                            mic_state = {"ts": 0.0, "db": -999.0}

                            def _push_mic_db(db: float) -> None:
                                now_m = time.monotonic()
                                rounded = round(float(db), 1)
                                if (now_m - mic_state["ts"]) < 0.15 and abs(rounded - mic_state["db"]) < 3.0:
                                    return
                                mic_state["ts"] = now_m
                                mic_state["db"] = rounded
                                try:
                                    self.store.update_voice(mic_db=rounded)
                                except Exception:
                                    pass
                            try:
                                audio.on_mic_level = _push_mic_db
                            except Exception:
                                pass
                        self._ready_ts = self._clock()
                        self._last_activity_ts = self._ready_ts
                        self._privacy_was_on = self._privacy_snapshot()
                        self._set_state("listening")
                        if self.store is not None:
                            try:
                                self.store.update_voice(open=True, phase="listening")
                            except Exception:
                                pass
                        sender_task = asyncio.create_task(self._sender_loop(ws))
                        monitor_task = asyncio.create_task(self._monitor_loop())
                        stop_task = asyncio.create_task(self._async_stop.wait())
                        tasks: list[asyncio.Task[Any]] = [
                            t for t in (receiver_task, sender_task, monitor_task, stop_task) if t is not None
                        ]
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        if receiver_task in done and receiver_task.exception() is not None:
                            exc = receiver_task.exception()
                            logger.warning("o5 realtime receiver crashed: %s", exc)
                            if not self.was_ready:
                                self._mark_failure("connection_failed", str(exc))
                            if not self.stop_reason:
                                self.stop_reason = "connection_closed"
                        if not self.stop_reason:
                            if self.outcome == "privacy":
                                self.stop_reason = "privacy"
                            elif monitor_task in done:
                                self.stop_reason = self.stop_reason or "closed"
                            else:
                                self.stop_reason = "closed"
                        logger.info(
                            "o5 realtime session ended: outcome=%s stop_reason=%s units=%d frames=%d tools=%d err=%s",
                            self.outcome,
                            self.stop_reason,
                            self.units_sent,
                            self.frames_sent,
                            len(self.tools_executed),
                            self.last_error,
                        )
                        for task in pending:
                            task.cancel()
                        if pending:
                            try:
                                await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=1.0)
                            except Exception:
                                pass
                        return
                except Exception as exc:
                    safe_err = _redact_secret_text(exc, secret_key)
                    if (
                        not self._external_stop
                        and not self.was_ready
                        and attempt + 1 < max_attempts
                        and _is_transient_ws_error(exc, getattr(exc, "code", ""))
                    ):
                        logger.warning(
                            "o5 realtime transient connect failure (attempt %d/%d): %s; retrying once",
                            attempt + 1,
                            max_attempts,
                            safe_err,
                        )
                        retry_next = True
                    else:
                        logger.warning("o5 realtime connect/session failed: %s", safe_err)
                        if not self.outcome:
                            self.outcome = "failed"
                        if not self.error_code:
                            self.error_code = getattr(exc, "code", "connect_failed")
                        if not self.last_error:
                            self.last_error = safe_err
                        if self.store is not None:
                            try:
                                self.store.update_voice(phase="error", error=safe_err)
                            except Exception:
                                pass
                        return
                finally:
                    # Best-effort graceful session.close before closing socket.
                    if ws is not None and self.was_ready:
                        try:
                            close_reason = self.stop_reason or ("idle_timeout" if self.outcome == "idle" else "user_stop")
                            if close_reason == "max_session_s":
                                close_reason = "max_session"
                            await asyncio.wait_for(
                                ws_send_json(ws, self.codec.build_session_close(close_reason)), timeout=0.8
                            )
                        except Exception:
                            pass
                    if ws is not None:
                        try:
                            await asyncio.wait_for(
                                stream_ctx.__aexit__(None, None, None), timeout=1.0
                            )
                        except Exception:
                            pass
                        try:
                            await ws_close_quietly(ws, timeout_s=1.0)
                        except Exception:
                            pass
                    self._ws = None
                    for task in list(self._tool_tasks):
                        if not task.done():
                            task.cancel()
                    for task in list(self._tool_tasks):
                        try:
                            await task
                        except BaseException:
                            pass
                    self._tool_tasks.clear()
                    for task in (receiver_task, sender_task, monitor_task):
                        if task is not None and not task.done():
                            task.cancel()
                    for task in (receiver_task, sender_task, monitor_task):
                        if task is not None:
                            try:
                                await task
                            except BaseException:
                                pass
                    receiver_task = None
                    sender_task = None
                    monitor_task = None
                    ws = None
                if retry_next:
                    self.outcome = None
                    self.error_code = ""
                    self.last_error = ""
                    self.stop_reason = ""
                    self._stop_event.clear()
                    self._async_stop.clear()
                    if self.store is not None:
                        try:
                            self.store.update_voice(
                                open=True,
                                phase="connecting",
                                reply="连接较慢，正在重试...",
                            )
                        except Exception:
                            pass
                    await self._interruptible_sleep(0.15)
                    if self._external_stop or self._stop_event.is_set():
                        self.outcome = "cancelled"
                        return
                    continue
        finally:
            if budget_charged and not self.was_ready:
                self._refund_budget()
            if self._audio is not None:
                try:
                    self._audio.flush_output()
                except Exception:
                    pass
                try:
                    close_fn = getattr(self._audio, "close", None) or getattr(self._audio, "stop", None)
                    if callable(close_fn):
                        close_fn()
                except Exception:
                    pass
            if self.outcome is None:
                if self.was_ready:
                    self.outcome = {
                        "idle": "idle",
                        "max_session_s": "max_session",
                        "privacy": "privacy",
                        "user_stop": "cancelled",
                    }.get(self.stop_reason, "completed")
                else:
                    self.outcome = "failed"
            if self.store is not None and self.outcome != "failed":
                try:
                    self.store.update_voice(open=False, phase="idle", mic_db=-60.0)
                except Exception:
                    pass
            self.last_state = self.state
            self._set_state("idle")

    def _available_tools(self) -> list[dict[str, Any]] | None:
        if self.input_mode != "fc_duplex":
            return None
        try:
            from ha.tools import TOOL_SCHEMAS

            return TOOL_SCHEMAS
        except Exception:
            return None


class O5OneShotVisionClient:
    """Short-lived o5 realtime WS session for single-frame/multi-frame JSON decisions."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        device_signer: Any = None,
        connect_fn: Any = None,
        privacy_guard: Callable[[], bool] | None = None,
        model: str | None = None,
        realtime_url: str | None = None,
        api_key: str | None = None,
        auth_mode: str | None = None,
        protocol_version: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.device_signer = device_signer
        self._connect_fn = connect_fn
        self._privacy_guard = privacy_guard
        self.model = model
        self.realtime_url = realtime_url
        self.api_key = api_key
        self.auth_mode = auth_mode
        self.protocol_version = protocol_version
        self.last_meta: dict[str, Any] = {}

    def run(
        self,
        prompt: str,
        frames: list[bytes] | list[tuple[str, bytes]] | None = None,
        *,
        context: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        timeout_s: float | None = None,
        generate_audio: bool = False,
    ) -> dict[str, Any]:
        clean_frames: list[bytes] = []
        for item in frames or []:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                data = item[1]
            else:
                data = item
            if isinstance(data, (bytes, bytearray)) and data:
                clean_frames.append(bytes(data))
        try:
            return asyncio.run(
                self._async_run(
                    prompt,
                    clean_frames,
                    context=context,
                    system_prompt=system_prompt,
                    timeout_s=timeout_s,
                    generate_audio=generate_audio,
                )
            )
        finally:
            clean_frames.clear()

    def query(
        self,
        prompt: str,
        frames: list[bytes] | list[tuple[str, bytes]] | None = None,
        **kwargs: Any,
    ) -> str:
        return str(self.run(prompt, frames, **kwargs).get("text", ""))

    analyze_scene = query

    async def _async_run(
        self,
        prompt: str,
        frames: list[bytes],
        *,
        context: dict[str, Any] | None,
        system_prompt: str | None,
        timeout_s: float | None,
        generate_audio: bool,
    ) -> dict[str, Any]:
        if self._privacy_guard is not None:
            try:
                if bool(self._privacy_guard()):
                    raise O5RealtimeError("privacy_mode_blocked", code="privacy")
            except O5RealtimeError:
                raise
            except Exception as exc:
                raise O5RealtimeError("privacy_check_failed", code="privacy") from exc
        ai = _ai_cfg(self.cfg)
        rt = _rt_cfg(self.cfg)
        total_timeout = float(
            timeout_s if timeout_s is not None else ai.get("timeout_s", 12.0) or 12.0
        )
        total_timeout = max(2.0, total_timeout)
        omni_mode = "video" if frames else "audio"
        ws_url, headers, auth_label, pv = resolve_o5_ws_target(
            self.cfg,
            device_signer=self.device_signer,
            api_key=self.api_key,
            auth_mode=self.auth_mode,
            model=self.model,
            realtime_url=self.realtime_url,
            omni_mode=omni_mode,
            protocol_version=self.protocol_version,
        )
        codec = O5ProtocolCodec(
            pv,
            audio_output_format=normalize_audio_output_format(rt.get("audio_output_format", "auto")),
        )
        ctx_text = (
            f"\n当前家居状态上下文: {json.dumps(context, ensure_ascii=False)}" if context else ""
        )
        sys_text = str(system_prompt or DEFAULT_ONE_SHOT_SYSTEM)
        combined_system = f"{sys_text}{ctx_text}\n用户问题: {prompt}"
        self.last_meta = {
            "auth_mode": auth_label,
            "protocol_version": pv,
            "ws_url": ws_url,
            "omni_mode": omni_mode,
            "generate_audio": bool(generate_audio),
            "frames": len(frames),
        }
        started = time.monotonic()
        text_parts: list[str] = []
        session_id = ""
        stream_ctx = open_o5_ws(
            ws_url,
            headers,
            connect_fn=self._connect_fn,
            timeout_s=min(8.0, total_timeout),
        )
        ws = None
        try:
            ws = await asyncio.wait_for(stream_ctx.__aenter__(), timeout=min(8.0, total_timeout))
            voice_spec = str(rt.get("voice", DEFAULT_VOICE) or DEFAULT_VOICE)
            tts_ref_wav = load_reference_wav_bytes(voice_spec) if generate_audio else None
            init_msg = codec.build_session_init(
                combined_system,
                tools=None,
                generate_audio=bool(generate_audio),
                voice=voice_spec,
                tts_prompt_audio_wav=tts_ref_wav,
                mode="full_duplex",
                omni_mode=omni_mode,
                input_mode="full_duplex",
                protocol_version=pv,
            )
            await ws_send_json(ws, init_msg)

            async def _wait_ready() -> str:
                deadline = time.monotonic() + min(10.0, total_timeout)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError()
                    raw = await asyncio.wait_for(ws_recv(ws), timeout=remaining)
                    ev = codec.parse_server_event(raw)
                    if isinstance(ev, ReadyEvent):
                        return ev.session_id
                    if isinstance(ev, ErrorEvent):
                        raise O5RealtimeError(ev.message or ev.code, code=ev.code or "server_error")
                    if isinstance(ev, ClosedEvent):
                        raise O5RealtimeError(ev.reason or "closed_before_ready", code="closed")

            session_id = await _wait_ready()
            media = codec.build_input_append(
                SILENT_UNIT_16K,
                frames,
                force_listen=False,
            )
            if prompt:
                # Prompt is carried by session.init system_prompt; some gateways also accept text hint.
                media["input"]["text"] = str(prompt)
            await ws_send_json(ws, media)

            deadline = time.monotonic() + total_timeout
            last_text_ts: float | None = None
            next_tick_ts = time.monotonic() + SHORT_SESSION_TICK_INTERVAL_S
            unit_index = 1
            while True:
                now = time.monotonic()
                if now >= deadline:
                    break
                wait_for = deadline - now
                if last_text_ts is not None:
                    idle_remaining = (last_text_ts + SHORT_SESSION_TEXT_IDLE_TIMEOUT_S) - now
                    if idle_remaining <= 0:
                        # Fallback for gateways that stream text deltas without a final event.
                        break
                    wait_for = min(wait_for, max(0.05, idle_remaining))
                tick_remaining = next_tick_ts - now
                if tick_remaining <= 0:
                    try:
                        tick = codec.build_input_append(
                            SILENT_UNIT_16K,
                            None,
                            force_listen=False,
                        )
                        await ws_send_json(ws, tick)
                        unit_index += 1
                    except Exception as exc:
                        if text_parts:
                            break
                        raise O5RealtimeError(str(exc), code="connection_lost") from exc
                    next_tick_ts = time.monotonic() + SHORT_SESSION_TICK_INTERVAL_S
                    continue
                wait_for = min(wait_for, max(0.05, tick_remaining))
                try:
                    raw = await asyncio.wait_for(ws_recv(ws), timeout=wait_for)
                except asyncio.TimeoutError:
                    if (
                        last_text_ts is not None
                        and (time.monotonic() - last_text_ts) >= SHORT_SESSION_TEXT_IDLE_TIMEOUT_S
                    ):
                        break
                    continue
                except Exception as exc:
                    if text_parts:
                        break
                    raise O5RealtimeError(str(exc), code="connection_lost") from exc
                ev = codec.parse_server_event(raw)
                if isinstance(ev, ReadyEvent):
                    session_id = ev.session_id or session_id
                    continue
                if isinstance(ev, TextDeltaEvent):
                    if ev.text:
                        text_parts.append(ev.text)
                        last_text_ts = time.monotonic()
                    if getattr(ev, "done", False):
                        break
                    continue
                if isinstance(ev, DoneEvent):
                    raw_ev = getattr(ev, "raw", {}) or {}
                    done_text = str(raw_ev.get("text") or "") if isinstance(raw_ev, dict) else ""
                    if done_text.strip() or (not text_parts and unit_index < 3):
                        # llama.cpp-omni emits one response.done per 1s input unit; skip
                        # text-bearing chunk ends and early empty unit acks before reply starts.
                        continue
                    break
                if isinstance(ev, ClosedEvent):
                    break
                if isinstance(ev, ListenEvent):
                    if text_parts:
                        break
                    continue
                if isinstance(ev, SpeakEvent):
                    continue
                if isinstance(ev, ErrorEvent):
                    if text_parts:
                        break
                    raise O5RealtimeError(ev.message or ev.code, code=ev.code or "server_error")
                if isinstance(ev, ToolCallEvent):
                    break
                # audio/queued ignored when generate_audio=False
        finally:
            if ws is not None:
                try:
                    await asyncio.wait_for(
                        ws_send_json(ws, codec.build_session_close("vision_done")), timeout=0.8
                    )
                except Exception:
                    pass
            try:
                await asyncio.wait_for(
                    stream_ctx.__aexit__(None, None, None), timeout=1.0
                )
            except Exception:
                pass
            if ws is not None:
                await ws_close_quietly(ws, timeout_s=0.8)
        latency_ms = round((time.monotonic() - started) * 1000.0, 1)
        text = "".join(text_parts).strip()
        self.last_meta.update(
            {
                "session_id": session_id,
                "latency_ms": latency_ms,
                "text": text,
            }
        )
        return {
            "text": text,
            "session_id": session_id,
            "auth_mode": auth_label,
            "protocol_version": pv,
            "latency_ms": latency_ms,
            "generate_audio": bool(generate_audio),
            "frames": len(frames),
        }
