"""Pure-stdlib VoxCPM2 SSE TTS client and streaming WAV header sanitizer.

Constraints:
- Pure in-memory buffering; never persists audio files to disk.
- Supports ModelBest board `devsig` signing and explicit Bearer API keys.
- Fixes `0xFFFFFFFF` streaming WAV headers and arbitrary RIFF chunk ordering.
"""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
import http.client
import inspect
import json
import logging
from pathlib import Path
import re
import socket
import ssl
import struct
import time
from typing import Any, Callable
from urllib.parse import urlsplit
from urllib.request import Request

from core.modelbest_auth import load_modelbest_signer
from core.o5_protocol import resample_pcm16
from voice.voice_ref import DEFAULT_VOICE_REF, load_reference_wav_bytes

logger = logging.getLogger(__name__)

DEFAULT_VOXCPM_URL = "https://api.modelbest.cn/v1/audio/speech"
DEFAULT_VOXCPM_MODEL = "VoxCPM2"
MAX_REF_AUDIO_BYTES = 5 * 1024 * 1024
MAX_OUTPUT_AUDIO_BYTES = 16 * 1024 * 1024
MAX_SSE_LINE_BYTES = 2 * 1024 * 1024
_STREAM_CHUNK_BYTES = 16384

_REDACT_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_REDACT_SK_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{4,}")
_REDACT_SIGNATURE_RE = re.compile(r"(?i)\b(Signature(?:-Input)?\s*[=:]\s*)[^\s,;]+")


def redact_secret_text(text: Any, secret: str = "") -> str:
    """Scrub Bearer tokens, sk- keys, and RFC 9421 signatures from error strings."""
    msg = str(text or "")
    key = str(secret or "").strip()
    if key:
        msg = msg.replace(key, "***")
    msg = _REDACT_BEARER_RE.sub("Bearer ***", msg)
    msg = _REDACT_SK_RE.sub("sk-***", msg)
    msg = _REDACT_SIGNATURE_RE.sub(r"\1***", msg)
    return msg


class VoxCPMError(RuntimeError):
    """Sanitized runtime error raised on VoxCPM2 synthesis failures."""

    def __init__(self, message: str, code: str = "voxcpm_error") -> None:
        super().__init__(redact_secret_text(message))
        self.code = code


@dataclass(frozen=True)
class VoxCPMResult:
    """In-memory synthesized PCM16 WAV result from VoxCPM2."""

    wav_bytes: bytes
    pcm_bytes: bytes
    sample_rate: int
    channels: int
    sampwidth: int
    duration_s: float
    latency_ms: float
    first_chunk_ms: float
    usage: dict[str, Any] = field(default_factory=dict)


def parse_wav_bytes(wav_bytes: bytes) -> tuple[bytes, int, int, int]:
    """Parse PCM16 RIFF/WAVE bytes tolerating `0xFFFFFFFF` sizes and arbitrary chunk order."""
    if not isinstance(wav_bytes, (bytes, bytearray)) or len(wav_bytes) < 12:
        raise ValueError("WAV payload is too short")
    data = bytes(wav_bytes)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE header")

    fmt_info: tuple[int, int, int, int] | None = None
    pcm_data: bytes | None = None
    offset = 12
    total = len(data)

    while offset + 8 <= total:
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        payload_start = offset + 8

        if chunk_id == b"fmt ":
            if chunk_size < 16 or payload_start + 16 > total:
                raise ValueError("Truncated WAV fmt chunk")
            audio_fmt, channels, sample_rate, _byte_rate, block_align, bits = (
                struct.unpack_from("<HHIIHH", data, payload_start)
            )
            if audio_fmt != 1:
                raise ValueError(f"Unsupported WAV audio_format={audio_fmt} (expected PCM=1)")
            if bits != 16:
                raise ValueError(f"Unsupported WAV bits_per_sample={bits} (expected 16)")
            if channels < 1 or sample_rate <= 0:
                raise ValueError("Invalid WAV channels or sample_rate")
            if block_align <= 0:
                block_align = channels * 2
            fmt_info = (sample_rate, channels, 2, block_align)
            step = chunk_size + (chunk_size & 1)
            offset = payload_start + step
            continue

        if chunk_id == b"data":
            if chunk_size == 0xFFFFFFFF or payload_start + chunk_size > total:
                raw_pcm = data[payload_start:]
            else:
                raw_pcm = data[payload_start : payload_start + chunk_size]
            if fmt_info is not None:
                block_align = fmt_info[3]
                if block_align > 0 and len(raw_pcm) % block_align:
                    raw_pcm = raw_pcm[: (len(raw_pcm) // block_align) * block_align]
            pcm_data = raw_pcm
            # Streaming WAVs use 0xFFFFFFFF for `data`, so nothing meaningful follows.
            if chunk_size == 0xFFFFFFFF or payload_start + chunk_size > total:
                break
            step = chunk_size + (chunk_size & 1)
            offset = payload_start + step
            continue

        if chunk_size == 0xFFFFFFFF:
            break
        step = chunk_size + (chunk_size & 1)
        offset = payload_start + step

    if fmt_info is None:
        raise ValueError("Missing WAV fmt chunk")
    if pcm_data is None:
        raise ValueError("Missing WAV data chunk")

    sample_rate, channels, sampwidth, block_align = fmt_info
    if block_align > 0 and len(pcm_data) % block_align:
        pcm_data = pcm_data[: (len(pcm_data) // block_align) * block_align]
    if not pcm_data:
        raise ValueError("WAV data chunk is empty")
    return pcm_data, sample_rate, channels, sampwidth


def build_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int,
    channels: int = 1,
    sampwidth: int = 2,
) -> bytes:
    """Wrap raw PCM bytes into a canonical 44-byte RIFF/WAVE header with exact lengths."""
    sr = max(1, int(sample_rate))
    ch = max(1, int(channels))
    sw = max(1, int(sampwidth))
    pcm = bytes(pcm_bytes or b"")
    frame_size = ch * sw
    if len(pcm) % frame_size:
        pcm = pcm[: (len(pcm) // frame_size) * frame_size]
    byte_rate = sr * frame_size
    data_size = len(pcm)
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        ch,
        sr,
        byte_rate,
        frame_size,
        sw * 8,
        b"data",
        data_size,
    )
    return header + pcm


def fix_wav_header(wav_bytes: bytes) -> bytes:
    """Normalize streaming or non-canonical PCM16 WAV bytes into a valid 44-byte header WAV."""
    pcm, sr, ch, sw = parse_wav_bytes(wav_bytes)
    return build_wav_bytes(pcm, sample_rate=sr, channels=ch, sampwidth=sw)


def _derive_speech_url(cfg: dict[str, Any] | None) -> str:
    ai_cfg = cfg.get("ai", {}) if isinstance(cfg, dict) else {}
    if not isinstance(ai_cfg, dict):
        return DEFAULT_VOXCPM_URL
    explicit = str(ai_cfg.get("speech_url", "") or "").strip()
    if explicit:
        return explicit
    api_base = str(ai_cfg.get("api_base", "") or "").strip().rstrip("/")
    if not api_base:
        return DEFAULT_VOXCPM_URL
    if api_base.endswith("/audio/speech"):
        return api_base
    if api_base.endswith("/chat/completions"):
        api_base = api_base[: -len("/chat/completions")]
    return f"{api_base}/audio/speech"


def _read_audio_chunks(
    chunk_iter: Any,
    *,
    t0: float,
    deadline: float | None = None,
) -> tuple[bytes, float, dict[str, Any]]:
    chunks = bytearray()
    first_chunk_ms = 0.0
    for raw_chunk in chunk_iter:
        if deadline is not None and time.monotonic() >= deadline:
            raise VoxCPMError("VoxCPM2 audio stream timed out", code="timeout")
        if not raw_chunk:
            continue
        piece = bytes(raw_chunk)
        if not chunks and piece:
            first_chunk_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if len(chunks) + len(piece) > MAX_OUTPUT_AUDIO_BYTES:
            raise VoxCPMError("VoxCPM2 audio exceeds maximum allowed size", code="output_too_large")
        chunks.extend(piece)
    if len(chunks) < 12:
        raise VoxCPMError("VoxCPM2 audio response is empty", code="empty_audio")
    return bytes(chunks), first_chunk_ms, {}


def _consume_sse_lines(
    line_iter: Any,
    *,
    t0: float,
    secret_key: str,
    deadline: float | None = None,
) -> tuple[bytes, float, dict[str, Any]]:
    chunks = bytearray()
    first_chunk_ms = 0.0
    completed = False
    usage: dict[str, Any] = {}

    for raw_line in line_iter:
        if deadline is not None and time.monotonic() >= deadline:
            raise VoxCPMError("VoxCPM2 SSE stream timed out", code="timeout")
        if raw_line is None:
            continue
        if isinstance(raw_line, (bytes, bytearray)):
            if len(raw_line) > MAX_SSE_LINE_BYTES:
                raise VoxCPMError("VoxCPM2 SSE line exceeds maximum allowed length", code="line_too_long")
            line = raw_line.decode("utf-8", errors="replace").strip()
        else:
            text_line = str(raw_line)
            if len(text_line) > MAX_SSE_LINE_BYTES:
                raise VoxCPMError("VoxCPM2 SSE line exceeds maximum allowed length", code="line_too_long")
            line = text_line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str:
            continue
        if data_str == "[DONE]":
            completed = True
            break
        try:
            event = json.loads(data_str)
        except ValueError as exc:
            raise VoxCPMError("Invalid JSON in VoxCPM2 SSE stream", code="invalid_sse") from exc
        if not isinstance(event, dict):
            continue
        etype = str(event.get("type") or "").strip()
        if etype == "speech.audio.done":
            raw_usage = event.get("usage")
            if isinstance(raw_usage, dict):
                usage = dict(raw_usage)
            completed = True
            break
        if etype == "speech.audio.delta":
            encoded = event.get("audio") or event.get("delta")
            if not isinstance(encoded, str) or not encoded:
                raise VoxCPMError("Missing audio payload in speech.audio.delta", code="invalid_sse")
            try:
                piece = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise VoxCPMError("Invalid base64 audio in speech.audio.delta", code="invalid_audio") from exc
            if not chunks and piece:
                first_chunk_ms = round((time.monotonic() - t0) * 1000.0, 1)
            if len(chunks) + len(piece) > MAX_OUTPUT_AUDIO_BYTES:
                raise VoxCPMError("VoxCPM2 audio exceeds maximum allowed size", code="output_too_large")
            chunks.extend(piece)
            continue
        if etype == "error":
            err = event.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("code") or "speech synthesis error")
            else:
                msg = str(event.get("message") or err or "speech synthesis error")
            raise VoxCPMError(
                redact_secret_text(f"VoxCPM2 error: {msg}", secret_key),
                code="server_error",
            )

    if not completed:
        raise VoxCPMError("VoxCPM2 SSE stream did not emit speech.audio.done", code="incomplete_sse")
    if len(chunks) < 12:
        raise VoxCPMError("VoxCPM2 SSE stream returned empty audio", code="empty_audio")
    return bytes(chunks), first_chunk_ms, usage


class VoxCPMClient:
    """Pure-stdlib streaming SSE client for ModelBest `VoxCPM2` TTS."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        api_key: str | None = None,
        speech_url: str | None = None,
        model: str | None = None,
        device_signer: Any = None,
        timeout_s: float | None = None,
        session: Any = None,
        opener: Callable[..., Any] | None = None,
        base_dir: Path | str | None = None,
        ref_audio: str | None = None,
    ) -> None:
        self._cfg = cfg if isinstance(cfg, dict) else {}
        ai_cfg = self._cfg.get("ai", {}) if isinstance(self._cfg.get("ai"), dict) else {}
        v_cfg = self._cfg.get("voice", {}) if isinstance(self._cfg.get("voice"), dict) else {}
        rt_cfg = ai_cfg.get("realtime", {}) if isinstance(ai_cfg.get("realtime"), dict) else {}
        self.base_dir = Path(base_dir) if base_dir is not None else None
        self._explicit_ref_audio = ref_audio
        self.ref_audio_spec = self._resolve_ref_audio_spec(v_cfg, rt_cfg)
        self.speech_url = str(speech_url or _derive_speech_url(self._cfg)).strip()
        self.model = str(model or DEFAULT_VOXCPM_MODEL).strip() or DEFAULT_VOXCPM_MODEL
        self.api_key = str(
            api_key if api_key is not None else ai_cfg.get("api_key", "") or ""
        ).strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "") or "").strip()
        self.timeout_s = max(
            1.0,
            float(timeout_s if timeout_s is not None else ai_cfg.get("timeout_s", 12.0) or 12.0),
        )
        self.session = session
        self.opener = opener
        self.device_signer = device_signer
        if (
            self.device_signer is None
            and not self.api_key
            and self.auth_mode in ("", "modelbest_devsig")
        ):
            self.device_signer = load_modelbest_signer()

    def _resolve_ref_audio_spec(self, v_cfg: dict[str, Any], rt_cfg: dict[str, Any]) -> str:
        if self._explicit_ref_audio is not None:
            return str(self._explicit_ref_audio).strip()
        for val in (v_cfg.get("tts_ref_audio"), rt_cfg.get("voice")):
            if val is not None:
                text = str(val).strip()
                if text:
                    return text
        return DEFAULT_VOICE_REF

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload endpoint, credentials, reference voice, and timeout from latest config."""
        self._cfg = cfg if isinstance(cfg, dict) else {}
        ai_cfg = self._cfg.get("ai", {}) if isinstance(self._cfg.get("ai"), dict) else {}
        v_cfg = self._cfg.get("voice", {}) if isinstance(self._cfg.get("voice"), dict) else {}
        rt_cfg = ai_cfg.get("realtime", {}) if isinstance(ai_cfg.get("realtime"), dict) else {}
        self.ref_audio_spec = self._resolve_ref_audio_spec(v_cfg, rt_cfg)
        self.speech_url = _derive_speech_url(self._cfg)
        self.api_key = str(ai_cfg.get("api_key", "") or "").strip()
        self.auth_mode = str(ai_cfg.get("auth_mode", "") or "").strip()
        self.timeout_s = max(1.0, float(ai_cfg.get("timeout_s", 12.0) or 12.0))
        if self.api_key:
            self.device_signer = None
        elif self.auth_mode in ("", "modelbest_devsig"):
            if self.device_signer is None:
                self.device_signer = load_modelbest_signer()
        else:
            self.device_signer = None

    @property
    def configured(self) -> bool:
        return bool(self.speech_url and (self.api_key or self.device_signer is not None))

    def _prepare_request(
        self,
        text: str,
        reference_wav: bytes | None,
    ) -> tuple[str, bytes, dict[str, str]]:
        clean_text = str(text or "").strip()
        if not clean_text:
            raise VoxCPMError("Text is required for VoxCPM2 synthesis", code="invalid_input")
        payload: dict[str, Any] = {
            "model": self.model,
            "input": clean_text,
            "response_format": "wav",
        }
        if reference_wav is not None:
            if (
                not isinstance(reference_wav, (bytes, bytearray))
                or not 12 <= len(reference_wav) <= MAX_REF_AUDIO_BYTES
                or bytes(reference_wav[:4]) != b"RIFF"
                or bytes(reference_wav[8:12]) != b"WAVE"
            ):
                raise VoxCPMError(
                    "Reference audio must be valid WAV bytes up to 5 MiB",
                    code="invalid_reference",
                )
            payload["ref_audio"] = (
                "data:audio/wav;base64," + base64.b64encode(bytes(reference_wav)).decode("ascii")
            )

        if self.api_key:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream, audio/wav",
                "Connection": "close",
            }
            return self.speech_url, body, headers

        if self.device_signer is not None:
            try:
                signed_url, signed_body, signed_headers = self.device_signer.sign_post(
                    self.speech_url, payload
                )
            except Exception as exc:
                raise VoxCPMError(
                    redact_secret_text(f"VoxCPM2 devsig signing failed: {exc}", self.api_key),
                    code="signing_failed",
                ) from exc
            req_headers = dict(signed_headers)
            req_headers.setdefault("Accept", "text/event-stream, audio/wav")
            req_headers["Connection"] = "close"
            return str(signed_url), bytes(signed_body), req_headers

        raise VoxCPMError(
            "未配置 VoxCPM2 API Key，且未检测到 ModelBest 设备绑定签名",
            code="unconfigured",
        )

    def _post_with_session(
        self,
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
        t0: float,
    ) -> tuple[bytes, float, dict[str, Any]]:
        deadline = t0 + max(1.0, float(timeout_s))
        resp = self.session.post(
            url,
            data=body,
            headers=headers,
            allow_redirects=False,
            stream=True,
            timeout=timeout_s,
        )
        try:
            status = int(getattr(resp, "status_code", 200))
            if status in (301, 302, 303, 307, 308):
                raise VoxCPMError(f"VoxCPM2 redirect refused (HTTP {status})", code="redirect_refused")
            if status >= 400:
                raw_err = getattr(resp, "text", "") or ""
                raise VoxCPMError(
                    redact_secret_text(f"VoxCPM2 HTTP {status}: {raw_err[:240]}", self.api_key),
                    code=f"http_{status}",
                )
            resp_headers = getattr(resp, "headers", {}) or {}
            ctype = str(resp_headers.get("Content-Type") or resp_headers.get("content-type") or "").lower()
            if ctype.startswith("audio/"):
                iter_content = getattr(resp, "iter_content", None)
                if callable(iter_content):
                    return _read_audio_chunks(
                        iter_content(chunk_size=_STREAM_CHUNK_BYTES),
                        t0=t0,
                        deadline=deadline,
                    )
                read_fn = getattr(resp, "read", None)
                if callable(read_fn):
                    def _gen_read():
                        while True:
                            piece = read_fn(_STREAM_CHUNK_BYTES)
                            if not piece:
                                break
                            yield piece
                    return _read_audio_chunks(_gen_read(), t0=t0, deadline=deadline)
                raw_content = bytes(getattr(resp, "content", b""))
                if len(raw_content) > MAX_OUTPUT_AUDIO_BYTES:
                    raise VoxCPMError("VoxCPM2 audio exceeds maximum allowed size", code="output_too_large")
                return raw_content, round((time.monotonic() - t0) * 1000.0, 1), {}
            iter_lines = getattr(resp, "iter_lines", None)
            if callable(iter_lines):
                use_chunk_kw = False
                try:
                    sig = inspect.signature(iter_lines)
                    use_chunk_kw = "chunk_size" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    use_chunk_kw = False
                lines_obj = iter_lines(chunk_size=_STREAM_CHUNK_BYTES) if use_chunk_kw else iter_lines()
                return _consume_sse_lines(
                    lines_obj,
                    t0=t0,
                    secret_key=self.api_key,
                    deadline=deadline,
                )
            raw_content = bytes(getattr(resp, "content", b""))
            if raw_content.startswith(b"RIFF"):
                if len(raw_content) > MAX_OUTPUT_AUDIO_BYTES:
                    raise VoxCPMError("VoxCPM2 audio exceeds maximum allowed size", code="output_too_large")
                return raw_content, round((time.monotonic() - t0) * 1000.0, 1), {}
            return _consume_sse_lines(
                raw_content.splitlines(),
                t0=t0,
                secret_key=self.api_key,
                deadline=deadline,
            )
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _post_with_opener(
        self,
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
        t0: float,
    ) -> tuple[bytes, float, dict[str, Any]]:
        assert self.opener is not None
        deadline = t0 + max(1.0, float(timeout_s))
        req = Request(url, data=body, method="POST", headers=headers)
        with self.opener(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 200))
            if status in (301, 302, 303, 307, 308):
                raise VoxCPMError(f"VoxCPM2 redirect refused (HTTP {status})", code="redirect_refused")
            if status >= 400:
                raise VoxCPMError(f"VoxCPM2 HTTP {status}", code=f"http_{status}")
            hdrs = getattr(resp, "headers", {}) or {}
            ctype = str(hdrs.get("Content-Type") or "").lower()
            if ctype.startswith("audio/"):
                def _gen_opener_chunks():
                    while True:
                        piece = resp.read(_STREAM_CHUNK_BYTES)
                        if not piece:
                            break
                        yield piece
                return _read_audio_chunks(_gen_opener_chunks(), t0=t0, deadline=deadline)
            return _consume_sse_lines(
                resp,
                t0=t0,
                secret_key=self.api_key,
                deadline=deadline,
            )

    @staticmethod
    def _close_sock_quietly(sock: Any) -> None:
        if sock is None:
            return
        try:
            sock.close()
        except OSError:
            pass

    def _post_with_http_client(
        self,
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
        t0: float,
    ) -> tuple[bytes, float, dict[str, Any]]:
        deadline = t0 + max(1.0, float(timeout_s))
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https") or not parts.hostname:
            raise VoxCPMError("Invalid VoxCPM2 speech URL", code="invalid_url")
        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"
        conn: http.client.HTTPConnection
        if scheme == "https":
            port = parts.port or 443
            conn = http.client.HTTPSConnection(parts.hostname, port, timeout=timeout_s)
            if ":" not in parts.hostname:
                raw_sock: Any = None
                try:
                    ipv4_infos = socket.getaddrinfo(
                        parts.hostname, port, socket.AF_INET, socket.SOCK_STREAM
                    )
                    if ipv4_infos:
                        raw_sock = socket.create_connection(
                            ipv4_infos[0][4], timeout=timeout_s
                        )
                        ctx = ssl.create_default_context()
                        conn.sock = ctx.wrap_socket(
                            raw_sock, server_hostname=parts.hostname
                        )
                        raw_sock = None
                except TimeoutError:
                    self._close_sock_quietly(raw_sock)
                    self._close_sock_quietly(getattr(conn, "sock", None))
                    conn.sock = None
                    raise
                except OSError:
                    self._close_sock_quietly(raw_sock)
                    self._close_sock_quietly(getattr(conn, "sock", None))
                    conn.sock = None
                except BaseException:
                    self._close_sock_quietly(raw_sock)
                    self._close_sock_quietly(getattr(conn, "sock", None))
                    conn.sock = None
                    raise
        else:
            conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout_s)
        try:
            conn.request("POST", target, body=body, headers=headers)
            resp = conn.getresponse()
            status = int(resp.status)
            if status in (301, 302, 303, 307, 308):
                raise VoxCPMError(f"VoxCPM2 redirect refused (HTTP {status})", code="redirect_refused")
            if status >= 400:
                err_body = resp.read(2048).decode("utf-8", errors="replace")
                raise VoxCPMError(
                    redact_secret_text(f"VoxCPM2 HTTP {status}: {err_body[:240]}", self.api_key),
                    code=f"http_{status}",
                )
            ctype = str(resp.getheader("Content-Type") or "").lower()
            if ctype.startswith("audio/"):
                def _gen_http_chunks():
                    while True:
                        piece = resp.read(_STREAM_CHUNK_BYTES)
                        if not piece:
                            break
                        yield piece
                return _read_audio_chunks(_gen_http_chunks(), t0=t0, deadline=deadline)

            def _lines():
                while True:
                    if time.monotonic() >= deadline:
                        raise VoxCPMError("VoxCPM2 SSE stream timed out", code="timeout")
                    line = resp.readline(MAX_SSE_LINE_BYTES + 1)
                    if not line:
                        break
                    if len(line) > MAX_SSE_LINE_BYTES:
                        raise VoxCPMError(
                            "VoxCPM2 SSE line exceeds maximum allowed length",
                            code="line_too_long",
                        )
                    yield line

            return _consume_sse_lines(
                _lines(),
                t0=t0,
                secret_key=self.api_key,
                deadline=deadline,
            )
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def synthesize(
        self,
        text: str,
        *,
        reference_wav: bytes | None = None,
        use_default_ref: bool = True,
        timeout_s: float | None = None,
        target_sample_rate: int | None = None,
    ) -> VoxCPMResult:
        """Synthesize Mandarin speech in memory and return a canonical PCM16 WAV result."""
        if reference_wav == b"":
            eff_ref: bytes | None = None
        elif reference_wav is not None:
            eff_ref = reference_wav
        elif use_default_ref:
            eff_ref = load_reference_wav_bytes(self.ref_audio_spec, base_dir=self.base_dir)
        else:
            eff_ref = None
        req_url, body, headers = self._prepare_request(text, eff_ref)
        eff_timeout = max(1.0, float(timeout_s if timeout_s is not None else self.timeout_s))
        t0 = time.monotonic()
        raw_wav = b""
        first_chunk_ms = 0.0
        usage: dict[str, Any] = {}
        for attempt in range(2):
            attempt_timeout = (
                eff_timeout
                if attempt == 0
                else min(eff_timeout, max(1.0, (t0 + eff_timeout) - time.monotonic()))
            )
            try:
                if self.session is not None:
                    raw_wav, first_chunk_ms, usage = self._post_with_session(
                        req_url, body, headers, attempt_timeout, t0
                    )
                elif self.opener is not None:
                    raw_wav, first_chunk_ms, usage = self._post_with_opener(
                        req_url, body, headers, attempt_timeout, t0
                    )
                else:
                    raw_wav, first_chunk_ms, usage = self._post_with_http_client(
                        req_url, body, headers, attempt_timeout, t0
                    )
                break
            except VoxCPMError:
                raise
            except TimeoutError as exc:
                raise VoxCPMError(
                    redact_secret_text(f"VoxCPM2 request timed out: {exc}", self.api_key),
                    code="timeout",
                ) from exc
            except (ConnectionError, OSError) as exc:
                remaining = (t0 + eff_timeout) - time.monotonic()
                if attempt == 0 and remaining >= 1.0:
                    logger.warning(
                        "VoxCPM2 transient network error (%s); retrying once",
                        redact_secret_text(exc, self.api_key),
                    )
                    if self.device_signer is not None and not self.api_key:
                        req_url, body, headers = self._prepare_request(text, eff_ref)
                    continue
                raise VoxCPMError(
                    redact_secret_text(f"VoxCPM2 request failed: {exc}", self.api_key),
                    code="request_failed",
                ) from exc
            except Exception as exc:
                raise VoxCPMError(
                    redact_secret_text(f"VoxCPM2 request failed: {exc}", self.api_key),
                    code="request_failed",
                ) from exc

        try:
            pcm_bytes, sample_rate, channels, sampwidth = parse_wav_bytes(raw_wav)
        except ValueError as exc:
            raise VoxCPMError(f"Invalid VoxCPM2 WAV output: {exc}", code="invalid_wav") from exc

        if target_sample_rate and int(target_sample_rate) > 0 and int(target_sample_rate) != sample_rate:
            target_sr = int(target_sample_rate)
            if channels == 1 and sampwidth == 2:
                pcm_bytes = resample_pcm16(pcm_bytes, sample_rate, target_sr)
                sample_rate = target_sr

        wav_bytes = build_wav_bytes(
            pcm_bytes, sample_rate=sample_rate, channels=channels, sampwidth=sampwidth
        )
        byte_rate = max(1, sample_rate * channels * sampwidth)
        duration_s = round(len(pcm_bytes) / float(byte_rate), 3)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return VoxCPMResult(
            wav_bytes=wav_bytes,
            pcm_bytes=pcm_bytes,
            sample_rate=sample_rate,
            channels=channels,
            sampwidth=sampwidth,
            duration_s=duration_s,
            latency_ms=latency_ms,
            first_chunk_ms=first_chunk_ms,
            usage=usage,
        )
