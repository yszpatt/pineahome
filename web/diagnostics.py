"""Read-only connectivity diagnostics and local NPU model discovery for PineaHome Web Admin."""
from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path
import time
from typing import Any

import requests

from core.modelbest_auth import load_modelbest_signer, post_chat_completions
from voice.audio_mgr import pcm_bytes_to_wav_bytes

logger = logging.getLogger(__name__)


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
