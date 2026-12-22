"""Read-only connectivity diagnostics and local NPU model discovery for PineaHome Web Admin."""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
from pathlib import Path
import re
import time
from typing import Any

import requests

from core.modelbest_auth import load_modelbest_signer, post_chat_completions
from core.o5_protocol import (
    DEFAULT_VOICE,
    O5ProtocolCodec,
    SILENT_UNIT_16K,
    open_o5_ws,
    ws_close_quietly,
    ws_recv,
    ws_send_json,
    normalize_protocol_version,
)
from voice.audio_mgr import pcm_bytes_to_wav_bytes

logger = logging.getLogger(__name__)

SHORT_SESSION_TEXT_IDLE_TIMEOUT_S = 2.8
SHORT_SESSION_TICK_INTERVAL_S = 1.0


def list_available_local_models(
    model_dirs: tuple[str | Path, ...] = ("/root/models", "/maixapp/share/model"),
) -> list[str]:
    """Scan local directories for available `.mud` NPU models without blocking."""
    found: list[str] = []
    seen: set[str] = set()
    for raw_dir in model_dirs:
        p = Path(raw_dir)
        if not p.is_dir():
            continue
        try:
            with os.scandir(p) as it:
                names = sorted(entry.name for entry in it if entry.is_file() and entry.name.endswith(".mud"))
            for name in names:
                full = str(p / name)
                if full not in seen:
                    seen.add(full)
                    found.append(full)
        except OSError:
            continue
    return found


def test_ha_connection(
    url: str,
    token: str,
    timeout_s: float = 6.0,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Verify Home Assistant REST API reachability and token validity without mutating state."""
    base_url = str(url or "").strip().rstrip("/")
    tok = str(token or "").strip()
    if not base_url or not (base_url.startswith("http://") or base_url.startswith("https://")):
        return {"ok": False, "error": "Home Assistant 地址须以 http:// 或 https:// 开头"}
    if not tok:
        return {"ok": False, "error": "未配置 Home Assistant 访问令牌"}

    own_session = session is None
    sess = session or requests.Session()
    headers = {
        "Authorization": f"Bearer {tok}",
        "Content-Type": "application/json",
        "Connection": "close",
    }
    t0 = time.monotonic()
    try:
        resp = sess.get(f"{base_url}/api/", headers=headers, timeout=max(1.0, float(timeout_s)))
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        status_code = int(getattr(resp, "status_code", 200))
        if status_code >= 400:
            err = "访问令牌无效或已过期 (HTTP 401)" if status_code == 401 else f"HTTP {status_code}"
            return {"ok": False, "latency_ms": latency_ms, "status_code": status_code, "error": err}

        version = ""
        location_name = ""
        try:
            cfg_resp = sess.get(f"{base_url}/api/config", headers=headers, timeout=max(1.0, float(timeout_s)))
            if getattr(cfg_resp, "status_code", 500) < 400:
                cfg_data = cfg_resp.json()
                if isinstance(cfg_data, dict):
                    version = str(cfg_data.get("version") or "")
                    location_name = str(cfg_data.get("location_name") or "")
        except Exception:
            pass

        detail = f"连接成功 ({latency_ms} ms)"
        if location_name or version:
            detail += f" · {location_name or 'HA'} {version}".rstrip()
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "status_code": status_code,
            "version": version,
            "location_name": location_name,
            "message": detail,
        }
    except Exception as exc:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {"ok": False, "latency_ms": latency_ms, "error": f"连接失败: {exc}"}
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass


def test_asr_connection(
    asr_url: str,
    asr_model: str = "sensevoice",
    api_key: str = "",
    offline_model: str = "",
    timeout_s: float = 6.0,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Send a 0.3s silent WAV probe to SenseVoice `/audio/transcriptions`."""
    base_url = str(asr_url or "").strip().rstrip("/")
    model_name = str(asr_model or "sensevoice").strip()
    key = str(api_key or "").strip()
    offline_exists = bool(offline_model and Path(offline_model).is_file())

    if not base_url:
        return {
            "ok": False,
            "offline_model_exists": offline_exists,
            "error": "未配置局域网 ASR 服务地址 (asr_url)",
        }

    wav_bytes = pcm_bytes_to_wav_bytes(b"\x00" * 9600, sample_rate=16000)
    headers: dict[str, str] = {"Connection": "close"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    own_session = session is None
    sess = session or requests.Session()
    t0 = time.monotonic()
    try:
        resp = sess.post(
            f"{base_url}/audio/transcriptions",
            headers=headers,
            files={"file": ("probe.wav", wav_bytes, "audio/wav")},
            data={"model": model_name, "response_format": "json"},
            timeout=max(1.0, float(timeout_s)),
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        status_code = int(getattr(resp, "status_code", 200))
        if status_code >= 400:
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "status_code": status_code,
                "offline_model_exists": offline_exists,
                "error": f"ASR 服务返回 HTTP {status_code}",
            }
        payload = resp.json()
        if not isinstance(payload, dict):
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "offline_model_exists": offline_exists,
                "error": "ASR 返回格式不是 JSON 对象",
            }
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "status_code": status_code,
            "text": str(payload.get("text") or ""),
            "offline_model_exists": offline_exists,
            "message": f"SenseVoice 响应正常 ({latency_ms} ms)",
        }
    except Exception as exc:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "offline_model_exists": offline_exists,
            "error": f"ASR 请求失败: {exc}",
        }
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass


def _make_probe_jpeg() -> bytes:
    """Generate a tiny synthetic 32x32 JPEG in memory to probe multimodal input."""
    from PIL import Image

    img = Image.new("RGB", (32, 32), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def test_llm_connection(
    api_base: str,
    api_key: str = "",
    model: str = "MiniCPM-V-4.7-35B-A3B",
    auth_mode: str = "",
    device_signer: Any = None,
    timeout_s: float = 12.0,
    session: requests.Session | None = None,
    probe_vision: bool = False,
    capabilities: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a minimal `/chat/completions` probe, optionally with a tiny JPEG input."""
    base_url = str(api_base or "").strip().rstrip("/")
    key = str(api_key or "").strip()
    model_id = str(model or "MiniCPM-V-4.7-35B-A3B").strip()

    signer = device_signer
    effective_mode = "bearer" if key else str(auth_mode or "").strip()
    if not key and signer is None and effective_mode == "modelbest_devsig":
        signer = load_modelbest_signer()

    if not base_url:
        return {"ok": False, "error": "未配置对话模型 api_base 地址"}
    if not key and signer is None:
        return {"ok": False, "error": "未配置模型 API Key，且当前未检测到 ModelBest 设备绑定签名"}

    own_session = session is None
    sess = session or requests.Session()
    probe_jpeg_len = 0
    if probe_vision:
        try:
            probe_jpeg = _make_probe_jpeg()
            probe_jpeg_len = len(probe_jpeg)
            b64_img = base64.b64encode(probe_jpeg).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": "请只回复OK"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                },
            ]
        except Exception as exc:
            return {"ok": False, "error": f"无法生成视觉探测图像: {exc}"}
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": user_content}],
        }
        caps = capabilities if isinstance(capabilities, dict) else {}
        tokens_field = str(caps.get("max_tokens_field", "max_tokens") or "max_tokens").strip()
        if tokens_field not in ("max_tokens", "max_completion_tokens"):
            tokens_field = "max_tokens"
        try:
            max_tokens = max(1, int(caps.get("max_tokens", 16) or 16))
        except (TypeError, ValueError):
            max_tokens = 16
        payload[tokens_field] = max_tokens
        if "temperature" in caps:
            temp_raw = caps.get("temperature")
            if temp_raw is not None and not (isinstance(temp_raw, str) and temp_raw.strip() == ""):
                try:
                    payload["temperature"] = float(temp_raw)
                except (TypeError, ValueError):
                    pass
        else:
            payload["temperature"] = 0.0
    else:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "请只回复OK"}],
            "temperature": 0.0,
            "max_tokens": 16,
        }
    t0 = time.monotonic()
    try:
        resp = post_chat_completions(
            sess,
            api_base=base_url,
            payload=payload,
            timeout_s=max(2.0, float(timeout_s)),
            api_key=key,
            device_signer=signer,
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        data = resp.json()
        choices = data.get("choices") if isinstance(data, dict) else None
        reply = ""
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], dict) else {}
            if isinstance(msg, dict):
                reply = str(msg.get("content") or "").strip()
        mode_label = "API Key" if key else "ModelBest 设备签名"
        result: dict[str, Any] = {
            "ok": True,
            "latency_ms": latency_ms,
            "auth_mode": "bearer" if key else "modelbest_devsig",
            "model": model_id,
            "reply": reply,
            "message": f"模型响应正常 ({latency_ms} ms · {mode_label})",
        }
        if probe_vision:
            result["vision_probe"] = True
            result["probe_image_bytes"] = probe_jpeg_len
            result["message"] = f"视觉输入探测正常 ({latency_ms} ms · {mode_label})"
        return result
    except Exception as exc:
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {"ok": False, "latency_ms": latency_ms, "error": f"模型调用失败: {exc}"}
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass


_REDACT_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_REDACT_SK_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{4,}")
_REDACT_SIGNATURE_RE = re.compile(
    r"(?i)\b(Signature(?:-Input)?\s*[=:]\s*)[^\s,;]+"
)


def _redact_error_text(text: Any, secret: str = "") -> str:
    msg = str(text or "")
    key = str(secret or "").strip()
    if key:
        msg = msg.replace(key, "***")
    msg = _REDACT_BEARER_RE.sub("Bearer ***", msg)
    msg = _REDACT_SK_RE.sub("sk-***", msg)
    msg = _REDACT_SIGNATURE_RE.sub(r"\1***", msg)
    return msg


def _is_unauthorized_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return True
    resp = getattr(exc, "response", None)
    try:
        code = getattr(resp, "status_code", None)
        if code in (401, 403):
            return True
    except Exception:
        pass
    text = str(exc).lower()
    return any(tok in text for tok in ("401", "403", "unauthorized", "invalid_api_key", "forbidden"))


def probe_o5_realtime(
    realtime_url: str = "",
    model: str = "MiniCPM-o-5.5",
    api_key: str = "",
    auth_mode: str = "",
    device_signer: Any = None,
    timeout_s: float = 12.0,
    probe_vision: bool = False,
    protocol_version: str = "5",
    omni_mode: str = "video",
    voice: str = DEFAULT_VOICE,
    api_base: str = "",
    connect_fn: Any = None,
) -> dict[str, Any]:
    """Handshake-probe the o5 realtime WS endpoint without sustained billing.

    Plain mode connects, sends ``session.init(generate_audio=false)``, waits for
    ``session.created`` and immediately closes. With ``probe_vision=True`` it also
    sends one in-memory synthetic 32x32 JPEG in a short generate_audio=false session.
    Never returns raw API keys.
    """
    key = str(api_key or "").strip()
    url_in = str(realtime_url or "").strip()
    base_in = str(api_base or "").strip()
    model_id = str(model or "MiniCPM-o-5.5").strip()
    pv = normalize_protocol_version(protocol_version, "5")
    if pv == "auto":
        pv = "5"
    effective_mode = "bearer" if key else str(auth_mode or "").strip()
    signer = device_signer
    if not key and signer is None and effective_mode in ("", "modelbest_devsig"):
        signer = load_modelbest_signer()
    result: dict[str, Any] = {
        "ok": False,
        "latency_ms": 0.0,
        "auth_mode": "bearer" if key else ("modelbest_devsig" if signer is not None else "unconfigured"),
        "protocol_version": pv,
        "model": model_id,
        "vision_probe": bool(probe_vision),
        "ws_connected": False,
        "session_created": False,
    }
    if not url_in and not base_in:
        result["error_code"] = "unconfigured"
        result["error"] = "未配置 realtime_url 或 api_base 地址"
        return result
    if not key and signer is None:
        result["error_code"] = "unconfigured"
        result["error"] = "未配置 API Key，且当前未检测到 ModelBest 设备绑定签名"
        return result

    from voice.o5_realtime_session import O5RealtimeError, O5AuthError, resolve_o5_ws_target

    proxy_cfg = {
        "ai": {
            "api_base": base_in,
            "realtime_url": url_in,
            "api_key": key,
            "auth_mode": effective_mode,
            "model": model_id,
            "timeout_s": max(2.0, float(timeout_s or 12.0)),
            "realtime": {
                "protocol_version": pv,
                "omni_mode": str(omni_mode or "video"),
                "voice": str(voice or DEFAULT_VOICE),
            },
        }
    }
    try:
        ws_url, headers, auth_label, resolved_pv = resolve_o5_ws_target(
            proxy_cfg,
            device_signer=signer,
            allow_unauthenticated=False,
        )
    except O5AuthError as exc:
        result["error_code"] = getattr(exc, "code", "unconfigured")
        result["error"] = _redact_error_text(exc, key)
        return result
    except Exception as exc:
        result["error_code"] = "invalid_url"
        result["error"] = _redact_error_text(exc, key)
        return result
    result["auth_mode"] = auth_label
    result["protocol_version"] = resolved_pv
    result["ws_url"] = ws_url

    total_timeout = max(2.0, float(timeout_s or 12.0))
    probe_jpeg_len = 0
    probe_jpeg: bytes | None = None
    if probe_vision:
        try:
            probe_jpeg = _make_probe_jpeg()
            probe_jpeg_len = len(probe_jpeg)
            result["probe_image_bytes"] = probe_jpeg_len
        except Exception as exc:
            result["ok"] = False
            result["error_code"] = "probe_image_failed"
            result["error"] = f"无法生成视觉探测图像: {exc}"
            return result

    async def _run() -> None:
        codec = O5ProtocolCodec(resolved_pv)
        t0 = time.monotonic()
        text_parts: list[str] = []
        session_id = ""
        ctx = open_o5_ws(
            ws_url,
            headers,
            connect_fn=connect_fn,
            timeout_s=min(15.0, total_timeout),
        )
        ws = None
        try:
            ws = await asyncio.wait_for(ctx.__aenter__(), timeout=min(15.0, total_timeout))
            result["ws_connected"] = True
            init_msg = codec.build_session_init(
                "你是 PineaHome 助手。",
                tools=None,
                generate_audio=False,
                voice=str(voice or DEFAULT_VOICE),
                mode="full_duplex",
                omni_mode=str(omni_mode or ("video" if probe_vision else "audio")),
                input_mode="full_duplex",
                protocol_version=resolved_pv,
            )
            await ws_send_json(ws, init_msg)
            deadline = time.monotonic() + total_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                raw = await asyncio.wait_for(ws_recv(ws), timeout=remaining)
                ev = codec.parse_server_event(raw)
                if ev.__class__.__name__ == "ReadyEvent":
                    session_id = getattr(ev, "session_id", "")
                    result["session_created"] = True
                    result["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                    break
                if ev.__class__.__name__ == "ErrorEvent":
                    raise O5RealtimeError(
                        getattr(ev, "message", "") or "server_error",
                        code=getattr(ev, "code", "server_error"),
                    )
                if ev.__class__.__name__ == "ClosedEvent":
                    raise O5RealtimeError("session closed before created", code="closed")
            result["session_id"] = session_id
            if probe_vision:
                assert probe_jpeg is not None
                media = codec.build_input_append(SILENT_UNIT_16K, [probe_jpeg], force_listen=False)
                await ws_send_json(ws, media)
                last_text_ts: float | None = None
                next_tick_ts = time.monotonic() + SHORT_SESSION_TICK_INTERVAL_S
                unit_index = 1
                vision_error: tuple[str, str] | None = None
                while time.monotonic() < deadline:
                    now = time.monotonic()
                    wait_for = deadline - now
                    if last_text_ts is not None:
                        idle_remaining = (last_text_ts + SHORT_SESSION_TEXT_IDLE_TIMEOUT_S) - now
                        if idle_remaining <= 0:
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
                        except Exception:
                            break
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
                    except Exception:
                        break
                    ev = codec.parse_server_event(raw)
                    name = ev.__class__.__name__
                    if name == "TextDeltaEvent":
                        piece = getattr(ev, "text", "")
                        if piece:
                            text_parts.append(piece)
                            last_text_ts = time.monotonic()
                        if getattr(ev, "done", False):
                            break
                    elif name == "DoneEvent":
                        raw_ev = getattr(ev, "raw", {}) or {}
                        done_text = (
                            str(raw_ev.get("text") or "") if isinstance(raw_ev, dict) else ""
                        )
                        if done_text.strip() or (not text_parts and unit_index < 3):
                            # Per-unit chunk completion or early empty ack before reply starts.
                            continue
                        break
                    elif name == "ClosedEvent":
                        break
                    elif name == "ListenEvent":
                        if text_parts:
                            break
                    elif name == "ErrorEvent":
                        vision_error = (
                            str(getattr(ev, "code", "") or "server_error"),
                            str(getattr(ev, "message", "") or "服务端返回错误"),
                        )
                        break
                    elif name == "ToolCallEvent":
                        break
                reply = "".join(text_parts).strip()
                result["reply"] = reply
                if not result.get("latency_ms"):
                    result["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                if vision_error is not None:
                    result["ok"] = False
                    result["error_code"] = vision_error[0]
                    result["error"] = _redact_error_text(
                        f"o5 视觉探测失败: {vision_error[1]}", key
                    )
                    return
            result["ok"] = True
            mode_label = "API Key" if key else "ModelBest 设备签名"
            if probe_vision:
                result["message"] = (
                    f"o5 视觉输入探测正常 ({result['latency_ms']} ms · "
                    f"协议 v{resolved_pv} · {mode_label})"
                )
            else:
                result["message"] = (
                    f"o5 Realtime WS 握手与鉴权正常 ({result['latency_ms']} ms · "
                    f"协议 v{resolved_pv} · {mode_label})"
                )
        finally:
            if ws is not None:
                try:
                    await asyncio.wait_for(
                        ws_send_json(ws, codec.build_session_close("probe_done")), timeout=0.8
                    )
                except Exception:
                    pass
            try:
                await asyncio.wait_for(ctx.__aexit__(None, None, None), timeout=1.0)
            except Exception:
                pass
            if ws is not None:
                await ws_close_quietly(ws, timeout_s=0.8)

    try:
        asyncio.run(_run())
    except Exception as exc:
        if not result.get("latency_ms"):
            result["latency_ms"] = 0.0
        if _is_unauthorized_error(exc):
            result["ok"] = False
            result["error_code"] = "unauthorized"
            result["error"] = (
                "鉴权失败：设备签名未开通此模型或需要填写个人 API Key "
                "(HTTP 401/403)"
            )
        elif isinstance(exc, asyncio.TimeoutError) or "timeout" in str(exc).lower():
            result["ok"] = False
            result["error_code"] = "timeout"
            result["error"] = "等待 o5 Realtime 握手/响应超时"
        else:
            result["ok"] = False
            result["error_code"] = getattr(exc, "code", "connect_failed") or "connect_failed"
            result["error"] = _redact_error_text(f"o5 Realtime 探测失败: {exc}", key)
    finally:
        probe_jpeg = None
        if isinstance(result.get("reply"), str) and key:
            result["reply"] = result["reply"].replace(key, "***")
    return result


# Compatibility alias used in the implementation report.
test_o5_realtime_connection = probe_o5_realtime
