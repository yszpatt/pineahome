"""Pure-stdlib codec, event dataclasses, and state machine for `MiniCPM-o-5.5`.

Wire protocol (v5, with v4 compatibility):
- ``session.init``      -> server ``session.created`` (``session_id``)
- ``input.append``      -> 1s clock units of 16kHz mono PCM16 (+ optional JPEG frames)
- ``input.tool_result.done`` -> completes a HA ``tool_call``
- ``session.close``     -> graceful close
- server events: ``session.queued``, ``session.queue_update``, ``session.queue_done``,
  ``session.created``, ``response.output.delta`` (``text``/``audio``/``listen``),
  ``tool_call``, ``error``, ``session.closed``.

This module intentionally has no third-party or hardware dependencies so host-side
unit tests can exercise every encoding/decoding path with plain Python.
"""
from __future__ import annotations

import array
import base64
import binascii
from dataclasses import dataclass, field
import inspect
import json
import math
import socket
import struct
from typing import Any, AsyncIterator
from contextlib import asynccontextmanager
import logging
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "MiniCPM-o-5.5"
DEFAULT_REALTIME_URL = "wss://api.modelbest.cn/v1/realtime"
DEFAULT_VOICE = "builtin:zh-female-calm.wav"
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
UNIT_INTERVAL_S = 1.0
UNIT_BYTES_16K_PCM16 = INPUT_SAMPLE_RATE * 2  # 32000 bytes = 1 second mono S16
UNIT_BYTES_16K_F32 = INPUT_SAMPLE_RATE * 4  # 64000 bytes = 1 second mono float32
SILENT_UNIT_16K = b"\x00" * UNIT_BYTES_16K_PCM16
SILENT_UNIT_16K_F32 = b"\x00" * UNIT_BYTES_16K_F32
OUTPUT_CHUNK_SAMPLES_24K = 2400  # 100ms @ 24kHz
OUTPUT_CHUNK_BYTES_24K = OUTPUT_CHUNK_SAMPLES_24K * 2  # 4800 bytes PCM16
VALID_AUDIO_INPUT_FORMATS = frozenset({"f32le", "pcm16"})
VALID_AUDIO_OUTPUT_FORMATS = frozenset({"auto", "f32le", "pcm16"})

# Minimal valid 1x1 black JPEG placeholder (in-memory only, never written to disk).
PLACEHOLDER_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwz"
    "Oko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09PT09PT09PT09P"
    "T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0//wAARCAABAAEDASIAAhEBAxEB/8QA"
    "HwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIh"
    "MUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW"
    "V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXG"
    "x8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQF"
    "BgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAV"
    "YnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOE"
    "hYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq"
    "8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDzCiiigD//2Q=="
)
PLACEHOLDER_JPEG_BYTES = base64.b64decode(PLACEHOLDER_JPEG_B64)
PLACEHOLDER_JPEG_1X1 = PLACEHOLDER_JPEG_BYTES

VALID_PROTOCOL_VERSIONS = frozenset({"3", "4", "5", "auto"})
VALID_OMNI_MODES = frozenset({"video", "audio"})
O5_REALTIME_MODE = "full_duplex"
# llama.cpp-omni backend only accepts `mode="full_duplex"`; map legacy/omni
# values compatibly so session.init never sends `omni`/`video`/`audio`.
O5_MODE_ALIASES = frozenset({"omni", "video", "audio"})


def normalize_o5_mode(value: Any, default: str = O5_REALTIME_MODE) -> str:
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text:
        return default
    if text in ("full_duplex", "full-duplex"):
        return O5_REALTIME_MODE
    if text in O5_MODE_ALIASES:
        return O5_REALTIME_MODE
    return default


def normalize_protocol_version(value: Any, default: str = "5") -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return default
    text = str(value).strip().lower()
    if text in ("auto", ""):
        return "auto" if text == "auto" else default
    if text in ("3", "4", "5"):
        return text
    try:
        ival = int(float(text))
        if str(ival) in VALID_PROTOCOL_VERSIONS:
            return str(ival)
    except (TypeError, ValueError):
        pass
    return default


def pad_audio_unit_16k(pcm: bytes | bytearray | None, unit_bytes: int = UNIT_BYTES_16K_PCM16) -> bytes:
    """Return exactly one second (32000 bytes) of 16kHz mono PCM16, zero-padding short data."""
    raw = bytes(pcm or b"")
    if len(raw) >= unit_bytes:
        return raw[:unit_bytes]
    return raw + b"\x00" * (unit_bytes - len(raw))


def normalize_audio_input_format(value: Any, default: str = "f32le") -> str:
    """Normalize o5 audio input wire format ('f32le' | 'pcm16')."""
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text:
        return default
    if "f32" in text or "float" in text:
        return "f32le"
    if text in ("pcm16", "s16le", "s16", "i16le", "i16", "int16", "pcm"):
        return "pcm16"
    return default


def pcm16_to_float32(pcm16: bytes) -> bytes:
    """Convert little-endian PCM16 bytes to finite little-endian float32 bytes."""
    if not pcm16:
        return b""
    count = len(pcm16) // 2
    if count <= 0:
        return b""
    raw = pcm16[: count * 2]
    try:
        import numpy as np  # type: ignore

        samples = np.frombuffer(raw, dtype="<i2").astype("<f4")
        scaled = np.clip(samples / 32768.0, -1.0, 1.0)
        return np.ascontiguousarray(scaled, dtype="<f4").tobytes()
    except Exception:
        pass
    samples = struct.unpack(f"<{count}h", raw)
    scaled = [max(-1.0, min(1.0, s / 32768.0)) for s in samples]
    return struct.pack(f"<{len(scaled)}f", *scaled)


def float32_to_pcm16(raw_f32: bytes) -> bytes:
    """Convert little-endian float32 PCM [-1, 1] to little-endian PCM16 bytes."""
    if not raw_f32:
        return b""
    count = len(raw_f32) // 4
    if count <= 0:
        return b""
    raw = raw_f32[: count * 4]
    try:
        import numpy as np  # type: ignore

        vals = np.frombuffer(raw, dtype="<f4")
        finite = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
        clipped = np.clip(finite, -1.0, 1.0)
        scaled = np.where(
            clipped >= 1.0,
            32767.0,
            np.where(clipped <= -1.0, -32768.0, np.rint(clipped * 32767.0)),
        )
        return scaled.astype("<i2").tobytes()
    except Exception:
        pass
    vals = struct.unpack(f"<{count}f", raw)
    out = array.array("h")
    for v in vals:
        if math.isnan(v) or math.isinf(v):
            out.append(0)
            continue
        clipped = max(-1.0, min(1.0, float(v)))
        if clipped >= 1.0:
            out.append(32767)
        elif clipped <= -1.0:
            out.append(-32768)
        else:
            out.append(int(round(clipped * 32767.0)))
    if struct.pack("<h", 1) == b"\x01\x00":
        return out.tobytes()
    out.byteswap()
    return out.tobytes()


def normalize_audio_output_format(value: Any, default: str = "auto") -> str:
    """Normalize configured o5 audio output format ('auto' | 'f32le' | 'pcm16')."""
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text or text == "auto":
        return "auto"
    if "f32" in text or "float" in text:
        return "f32le"
    if text in ("pcm16", "s16le", "s16", "i16le", "i16", "int16", "pcm"):
        return "pcm16"
    return default


def _mean_abs_diff(values: list[float] | tuple[float, ...]) -> float:
    if len(values) < 2:
        return 0.0
    total = 0.0
    prev = values[0]
    for cur in values[1:]:
        total += abs(cur - prev)
        prev = cur
    return total / float(len(values) - 1)


def _looks_like_f32le_audio(raw: bytes, sample_rate: int = OUTPUT_SAMPLE_RATE) -> bool:
    """Heuristically distinguish raw mono f32le waveforms from PCM16 bytes."""
    if len(raw) < 4 or len(raw) % 4 != 0:
        return False
    one_sec_f32_bytes = max(4, int(sample_rate) * 4)
    if raw == b"\x00" * len(raw):
        return len(raw) == one_sec_f32_bytes

    n_floats = len(raw) // 4
    if n_floats > 2048:
        mid_start = (n_floats - 1024) // 2
        slices = (
            raw[: 512 * 4],
            raw[mid_start * 4 : (mid_start + 1024) * 4],
            raw[-512 * 4 :],
        )
    else:
        slices = (raw,)

    fvals: list[float] = []
    i16vals: list[float] = []
    f_diffs: list[float] = []
    i_diffs: list[float] = []
    bad_cnt = 0
    total_floats = 0
    for sl in slices:
        nf = len(sl) // 4
        if nf <= 0:
            continue
        fs = struct.unpack(f"<{nf}f", sl)
        sanitized_fs: list[float] = []
        for v in fs:
            total_floats += 1
            if not math.isfinite(v) or abs(v) > 4.0:
                bad_cnt += 1
                sanitized_fs.append(0.0)
            else:
                sanitized_fs.append(v)
        s16 = struct.unpack(f"<{nf * 2}h", sl)
        fvals.extend(sanitized_fs)
        i16vals.extend(float(s) for s in s16)
        if nf >= 2:
            f_diffs.append(_mean_abs_diff(sanitized_fs))
            i_diffs.append(_mean_abs_diff([float(s) for s in s16]))

    if total_floats <= 0:
        return False
    max_allowed_bad = 0 if total_floats < 16 else max(1, int(total_floats * 0.01))
    if bad_cnt > max_allowed_bad:
        return False

    non_zero = [abs(v) for v in fvals if v != 0.0]
    if not non_zero:
        return len(raw) == one_sec_f32_bytes
    if max(non_zero) < 1e-6:
        return False
    if (sum(1 for a in non_zero if a < 1e-10) / float(len(non_zero))) > 0.25:
        return False

    i16_rms = math.sqrt(sum(s * s for s in i16vals) / float(len(i16vals)))
    f32_rms = math.sqrt(sum(v * v for v in fvals) / float(len(fvals)))
    i16_diff = sum(i_diffs) / float(len(i_diffs)) if i_diffs else 0.0
    f32_diff = sum(f_diffs) / float(len(f_diffs)) if f_diffs else 0.0
    i16_ratio = i16_diff / max(i16_rms, 1e-12)
    f32_ratio = f32_diff / max(f32_rms, 1e-12)

    if i16_ratio < 0.75:
        return False
    if len(fvals) < 8:
        return i16_ratio >= 0.85
    return f32_ratio < i16_ratio or f32_ratio <= 1.35


def decode_audio_delta(
    encoded: str,
    *,
    sample_format: str = "",
    protocol_version: str = "5",
    sample_rate: int = OUTPUT_SAMPLE_RATE,
    audio_output_format: str = "auto",
    sticky_format: str = "",
) -> tuple[bytes, str]:
    """Decode a base64 server audio delta into (mono PCM16 bytes, resolved source format)."""
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("missing audio payload")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 audio payload") from exc
    if not raw:
        raise ValueError("empty audio payload")
    fmt = str(sample_format or "").strip().lower()
    if fmt:
        resolved = "f32le" if ("f32" in fmt or "float" in fmt) else "pcm16"
    else:
        cfg_fmt = normalize_audio_output_format(audio_output_format)
        if cfg_fmt in ("f32le", "pcm16"):
            resolved = cfg_fmt
        elif normalize_protocol_version(protocol_version) == "4":
            resolved = "f32le"
        elif sticky_format == "f32le" and len(raw) % 4 == 0:
            resolved = "f32le"
        elif sticky_format == "pcm16":
            resolved = "pcm16"
        elif _looks_like_f32le_audio(raw, sample_rate=sample_rate):
            resolved = "f32le"
        else:
            resolved = "pcm16"
    if resolved == "f32le":
        if len(raw) % 4 != 0:
            raise ValueError("invalid float32 audio length")
        return float32_to_pcm16(raw), "f32le"
    if len(raw) % 2 != 0:
        raise ValueError("invalid PCM16 audio length")
    return raw, "pcm16"


def convert_audio_to_pcm16(
    encoded: str,
    *,
    sample_format: str = "",
    protocol_version: str = "5",
    sample_rate: int = OUTPUT_SAMPLE_RATE,
    audio_output_format: str = "auto",
    sticky_format: str = "",
) -> bytes:
    """Decode a base64 server audio delta into mono PCM16 bytes (usually 24kHz)."""
    pcm16, _resolved = decode_audio_delta(
        encoded,
        sample_format=sample_format,
        protocol_version=protocol_version,
        sample_rate=sample_rate,
        audio_output_format=audio_output_format,
        sticky_format=sticky_format,
    )
    return pcm16


def upsample_2x_pcm16(
    pcm: bytes,
    prev_sample: int | None = None,
) -> tuple[bytes, int | None]:
    """Stateful 2x linear upsampling (e.g. 24kHz -> 48kHz) continuous across chunk boundaries."""
    count = len(pcm) // 2
    if count <= 0:
        return b"", prev_sample
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])
    out = array.array("h")
    prev = prev_sample
    for cur in samples:
        if prev is None:
            mid = cur
        else:
            mid = max(-32768, min(32767, (prev + cur) // 2))
        out.append(mid)
        out.append(cur)
        prev = cur
    if struct.pack("<h", 1) != b"\x01\x00":
        out.byteswap()
    return out.tobytes(), prev


def resample_pcm16(
    pcm: bytes,
    rate_from: int,
    rate_to: int,
    *,
    prev_sample: int | None = None,
    return_state: bool = False,
) -> bytes | tuple[bytes, int | None]:
    """Linear resampling for PCM16 mono audio (optional stateful continuity across chunks)."""
    if not pcm or rate_from == rate_to or rate_from <= 0 or rate_to <= 0:
        if return_state:
            cnt = len(pcm) // 2
            last = struct.unpack_from("<h", pcm, (cnt - 1) * 2)[0] if cnt > 0 else prev_sample
            return pcm, last
        return pcm
    count = len(pcm) // 2
    if count <= 0:
        return (b"", prev_sample) if return_state else b""
    if rate_to == rate_from * 2 and prev_sample is not None:
        out_bytes, last = upsample_2x_pcm16(pcm, prev_sample=prev_sample)
        return (out_bytes, last) if return_state else out_bytes
    try:
        import numpy as np  # type: ignore

        raw_src = np.frombuffer(pcm[: count * 2], dtype="<i2").astype(np.float32)
        last_sample = int(raw_src[-1])
        if prev_sample is not None:
            src = np.concatenate(([float(prev_sample)], raw_src))
            n_out = max(1, int(count * rate_to / rate_from))
            idx = np.linspace(float(rate_from) / float(rate_to), float(count), n_out)
        else:
            src = raw_src
            n_out = int(len(src) * rate_to / rate_from)
            if n_out <= 0:
                return (b"", last_sample) if return_state else b""
            idx = np.linspace(0.0, len(src) - 1, n_out)
        out = np.interp(idx, np.arange(len(src)), src)
        res = np.rint(np.clip(out, -32768, 32767)).astype("<i2").tobytes()
        return (res, last_sample) if return_state else res
    except Exception:
        pass
    src_arr = struct.unpack(f"<{count}h", pcm[: count * 2])
    last_sample = int(src_arr[-1])
    if prev_sample is not None:
        padded = (int(prev_sample),) + src_arr
        n_out = max(1, int(count * rate_to / float(rate_from)))
        out_arr = array.array("h")
        for i in range(n_out):
            pos = (i + 1) * float(count) / float(n_out)
            lo = int(pos)
            hi = min(count, lo + 1)
            frac = pos - lo
            val = padded[lo] * (1.0 - frac) + padded[hi] * frac
            out_arr.append(max(-32768, min(32767, int(round(val)))))
    else:
        n_out = max(1, int(count * rate_to / float(rate_from)))
        out_arr = array.array("h")
        for i in range(n_out):
            pos = i * (count - 1) / float(max(1, n_out - 1)) if n_out > 1 else 0.0
            lo = int(pos)
            hi = min(count - 1, lo + 1)
            frac = pos - lo
            val = src_arr[lo] * (1.0 - frac) + src_arr[hi] * frac
            out_arr.append(max(-32768, min(32767, int(round(val)))))
    if struct.pack("<h", 1) != b"\x01\x00":
        out_arr.byteswap()
    res = out_arr.tobytes()
    return (res, last_sample) if return_state else res


def encode_pcm16_b64(pcm: bytes) -> str:
    return base64.b64encode(bytes(pcm or b"")).decode("ascii")


@dataclass
class QueuedEvent:
    position: int | None = None
    update: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class ReadyEvent:
    session_id: str = ""
    protocol_version: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class QueueDoneEvent:
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class TextDeltaEvent:
    text: str = ""
    done: bool = False
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class AudioDeltaEvent:
    pcm16: bytes = b""
    sample_rate: int = OUTPUT_SAMPLE_RATE
    source_format: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def samples_pcm16(self) -> bytes:
        return self.pcm16


@dataclass
class ListenEvent:
    active: bool = True
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class SpeakEvent:
    active: bool = True
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class StateEvent:
    state: str = "listen"
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class ToolCallEvent:
    tool_call_id: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = "{}"
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class ErrorEvent:
    code: str = "unknown"
    message: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class ClosedEvent:
    reason: str = ""
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class DoneEvent:
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class IgnoredEvent:
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


SessionCreatedEvent = ReadyEvent
AudioEvent = AudioDeltaEvent


class O5ProtocolCodec:
    """Encodes client messages and decodes server events for o5 realtime sessions."""

    def __init__(
        self,
        protocol_version: str = "5",
        audio_output_format: str = "auto",
        audio_input_format: str = "f32le",
    ) -> None:
        self.protocol_version = normalize_protocol_version(protocol_version)
        self.audio_output_format = normalize_audio_output_format(audio_output_format)
        self.audio_input_format = normalize_audio_input_format(audio_input_format, "f32le")
        self._detected_audio_format = ""
        self.state = "waiting"  # waiting | initializing | ready | closing | closed
        self.session_id: str | None = None

    def reset(self) -> None:
        self.state = "waiting"
        self.session_id = None
        self._detected_audio_format = ""

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def mark_closing(self) -> None:
        if self.state not in ("closed",):
            self.state = "closing"

    def mark_closed(self) -> None:
        self.state = "closed"

    # ---------------- client -> server builders ----------------

    def build_session_init(
        self,
        system_prompt: str = "",
        *,
        tools: list[dict[str, Any]] | None = None,
        generate_audio: bool = True,
        voice: str = DEFAULT_VOICE,
        tts_prompt_audio_wav: bytes | bytearray | None = None,
        mode: str = O5_REALTIME_MODE,
        omni_mode: str = "video",
        input_mode: str = "fc_duplex",
        protocol_version: str | None = None,
        init_payload: dict[str, Any] | None = None,
        config_extra: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pv = normalize_protocol_version(protocol_version, self.protocol_version)
        voice_str = str(voice or DEFAULT_VOICE)
        tts_ref_obj: dict[str, str] | None = None
        if generate_audio and isinstance(tts_prompt_audio_wav, (bytes, bytearray)):
            wav_raw = bytes(tts_prompt_audio_wav)
            if len(wav_raw) >= 12 and wav_raw[:4] == b"RIFF" and wav_raw[8:12] == b"WAVE":
                tts_ref_obj = {
                    "source": "base64",
                    "format": "wav",
                    "data": base64.b64encode(wav_raw).decode("ascii"),
                }
        config: dict[str, Any] = {
            "input_mode": str(input_mode or "fc_duplex"),
            "generate_audio": bool(generate_audio),
        }
        if tts_ref_obj is not None:
            config["tts_prompt_audio"] = dict(tts_ref_obj)
        if config_extra:
            config.update(config_extra)
        payload: dict[str, Any] = {
            "system_prompt": str(system_prompt or ""),
            "mode": normalize_o5_mode(mode),
            "omniMode": str(omni_mode or "video"),
            "voice": voice_str,
            "protocolVersion": pv,
            "generate_audio": bool(generate_audio),
            "config": config,
        }
        if tts_ref_obj is not None:
            payload["tts_prompt_audio"] = dict(tts_ref_obj)
        if tools:
            payload["tools"] = list(tools)
        if init_payload:
            payload["initPayload"] = dict(init_payload)
        if extra:
            payload.update(extra)
        return {"type": "session.init", "payload": payload}

    def build_input_append(
        self,
        audio_pcm16: bytes | bytearray | None,
        video_frames: list[bytes | bytearray | str] | None = None,
        *,
        sample_rate: int = INPUT_SAMPLE_RATE,
        max_slice_nums: int = 1,
        force_listen: bool = False,
        input_format: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_pcm = bytes(audio_pcm16 or b"")
        in_fmt = normalize_audio_input_format(input_format, self.audio_input_format)
        if not raw_pcm:
            wire_audio = SILENT_UNIT_16K_F32 if in_fmt == "f32le" else SILENT_UNIT_16K
        elif in_fmt == "f32le":
            wire_audio = pcm16_to_float32(raw_pcm)
        else:
            wire_audio = raw_pcm
        b64_audio = base64.b64encode(wire_audio).decode("ascii")
        inpt: dict[str, Any] = {
            "audio": b64_audio,
            "sample_rate": int(sample_rate),
            "max_slice_nums": int(max_slice_nums),
        }
        if self.protocol_version == "5":
            inpt["audio_base64"] = b64_audio
        if force_listen:
            inpt["force_listen"] = True
        frames_b64: list[str] = []
        for frame in video_frames or []:
            if not frame:
                continue
            if isinstance(frame, str):
                frames_b64.append(frame)
            else:
                frames_b64.append(base64.b64encode(bytes(frame)).decode("ascii"))
        if frames_b64:
            inpt["video_frames"] = frames_b64
            inpt["max_slice_nums"] = int(max_slice_nums)
        if extra:
            inpt.update(extra)
        return {"type": "input.append", "input": inpt}

    def build_tool_result_done(
        self,
        tool_call_id: str,
        content: str,
        *,
        is_error: bool = False,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "type": "input.tool_result.done",
            "tool_call_id": str(tool_call_id or ""),
            "content": str(content if content is not None else ""),
        }
        if is_error:
            msg["error"] = True
        return msg

    # Alias used by some callers/tests.
    build_tool_result = build_tool_result_done

    def build_tool_result_delta(
        self,
        tool_call_id: str,
        delta: str,
    ) -> dict[str, Any]:
        return {
            "type": "input.tool_result.delta",
            "tool_call_id": str(tool_call_id or ""),
            "delta": str(delta or ""),
            "content": str(delta or ""),
        }

    def build_session_close(self, reason: str = "user_stop") -> dict[str, Any]:
        self.mark_closing()
        return {"type": "session.close", "reason": str(reason or "user_stop")}

    def encode_message(self, message: dict[str, Any]) -> str:
        return json.dumps(message, ensure_ascii=False, separators=(",", ":"))

    # ---------------- server -> client parser ----------------

    def parse_server_event(self, raw_event: dict[str, Any] | str | bytes) -> Any:
        if isinstance(raw_event, (bytes, bytearray)):
            raw_event = raw_event.decode("utf-8", errors="replace")
        if isinstance(raw_event, str):
            try:
                event = json.loads(raw_event)
            except ValueError:
                return IgnoredEvent()
        else:
            event = raw_event
        if not isinstance(event, dict):
            return IgnoredEvent()
        kind = str(event.get("type") or event.get("event") or "").strip()
        if kind in ("session.queued", "session.queue_update", "queued", "queue_update"):
            pos = event.get("position", event.get("queue_position", event.get("ahead")))
            try:
                pos_int = int(pos) if pos is not None else None
            except (TypeError, ValueError):
                pos_int = None
            self.state = "initializing" if self.state == "waiting" else self.state
            return QueuedEvent(
                position=pos_int,
                update=kind in ("session.queue_update", "queue_update"),
                raw=event,
            )
        if kind in ("session.queue_done", "queue_done"):
            if self.state in ("closing", "closed"):
                return IgnoredEvent(raw=event)
            if self.state == "waiting":
                self.state = "initializing"
            return QueueDoneEvent(raw=event)
        if kind in ("session.created", "session.ready", "ready"):
            if self.state in ("closing", "closed"):
                return IgnoredEvent(raw=event)
            self.state = "ready"
            sid = event.get("session_id") or event.get("id") or ""
            if isinstance(sid, dict):
                sid = sid.get("id", "")
            self.session_id = str(sid or self.session_id or "")
            pv = str(event.get("protocolVersion") or event.get("protocol_version") or "")
            return ReadyEvent(session_id=self.session_id or "", protocol_version=pv, raw=event)
        if kind in ("session.closed", "session.close", "closed"):
            self.state = "closed"
            reason = event.get("reason") or event.get("message") or ""
            if isinstance(reason, dict):
                reason = reason.get("message") or reason.get("code") or ""
            return ClosedEvent(reason=str(reason), raw=event)
        if kind in ("error", "session.error", "response.error"):
            self.state = "closed"
            err = event.get("error")
            code = "unknown"
            message = ""
            if isinstance(err, dict):
                code = str(err.get("code") or err.get("type") or err.get("reason") or "unknown")
                message = str(err.get("message") or err.get("reason") or "")
            elif isinstance(err, str):
                message = err
                code = str(event.get("code") or "unknown")
            else:
                code = str(event.get("code") or event.get("reason") or "unknown")
                message = str(event.get("message") or "")
            return ErrorEvent(code=code, message=message, raw=event)
        if kind in ("response.done", "response.output.done", "response.completed", "session.done"):
            return DoneEvent(raw=event)

        # Response output delta (v4/v5) or named delta events.
        output_kind = ""
        if kind in ("response.output.delta", "response.output_delta"):
            output_kind = str(
                event.get("kind")
                or event.get("output_kind")
                or event.get("output")
                or event.get("modality")
                or ""
            ).strip().lower()
        if kind in ("response.output.delta", "response.output_delta") or kind.startswith("response."):
            if kind in (
                "response.text.delta",
                "response.output_text.delta",
                "response.audio_transcript.delta",
                "text.delta",
                "text",
                "transcript",
            ):
                output_kind = "text"
            elif kind in ("response.audio.delta", "audio.delta", "audio"):
                output_kind = "audio"
            elif kind in ("response.listen", "listen"):
                output_kind = "listen"
            elif kind in ("response.speak", "speak", "response.speaking"):
                output_kind = "speak"
            if output_kind in ("text", "transcript", "caption", "subtitle"):
                text_val = event.get("text")
                if text_val is None:
                    text_val = event.get("delta")
                if text_val is None and isinstance(event.get("payload"), dict):
                    text_val = event["payload"].get("text") or event["payload"].get("delta")
                if text_val is None and isinstance(event.get("output"), dict):
                    text_val = event["output"].get("text") or event["output"].get("delta")
                return TextDeltaEvent(
                    text=str(text_val or ""),
                    done=bool(event.get("done") or kind.endswith(".done")),
                    raw=event,
                )
            if output_kind in ("audio", "audio_delta", "pcm", "speech"):
                encoded = event.get("audio")
                if encoded is None:
                    encoded = event.get("data")
                if encoded is None:
                    encoded = event.get("delta") or event.get("pcm")
                if encoded is None and isinstance(event.get("payload"), dict):
                    encoded = event["payload"].get("audio") or event["payload"].get("data")
                if encoded is None and isinstance(event.get("output"), dict):
                    encoded = event["output"].get("audio") or event["output"].get("data")
                if not isinstance(encoded, str) or not encoded:
                    return IgnoredEvent(raw=event)
                fmt = str(
                    event.get("format")
                    or event.get("sample_format")
                    or event.get("encoding")
                    or (event.get("payload", {}) or {}).get("format")
                    or ""
                )
                sr_raw = event.get("sample_rate") or event.get("sampleRate")
                try:
                    sr = int(sr_raw) if sr_raw is not None else OUTPUT_SAMPLE_RATE
                except (TypeError, ValueError):
                    sr = OUTPUT_SAMPLE_RATE
                try:
                    pcm16, src_fmt = decode_audio_delta(
                        encoded,
                        sample_format=fmt,
                        protocol_version=self.protocol_version,
                        sample_rate=sr,
                        audio_output_format=self.audio_output_format,
                        sticky_format=self._detected_audio_format,
                    )
                except ValueError as exc:
                    return ErrorEvent(code="invalid_audio", message=str(exc), raw=event)
                if (
                    self.audio_output_format == "auto"
                    and not fmt
                    and not self._detected_audio_format
                ):
                    raw_dec = base64.b64decode(encoded, validate=True)
                    if any(raw_dec) or len(raw_dec) == max(4, sr * 4):
                        self._detected_audio_format = src_fmt
                return AudioDeltaEvent(
                    pcm16=pcm16,
                    sample_rate=sr,
                    source_format=src_fmt,
                    raw=event,
                )
            if output_kind in ("listen", "listening"):
                return ListenEvent(active=bool(event.get("active", True)), raw=event)
            if output_kind in ("speak", "speaking"):
                return SpeakEvent(active=bool(event.get("active", True)), raw=event)
        if kind in ("state", "session.state", "status", "response.state"):
            st = str(event.get("state") or event.get("status") or "").strip().lower()
            if st in ("listen", "listening"):
                return ListenEvent(active=True, raw=event)
            if st in ("speak", "speaking"):
                return SpeakEvent(active=True, raw=event)
            if st:
                return StateEvent(state=st, raw=event)
        if kind in ("tool_call", "response.tool_call", "tool.call", "function_call", "response.function_call"):
            tc = event.get("tool_call") if isinstance(event.get("tool_call"), dict) else event
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            tc_id = str(
                tc.get("tool_call_id")
                or tc.get("id")
                or event.get("tool_call_id")
                or ""
            )
            name = str(
                tc.get("name")
                or fn.get("name")
                or event.get("name")
                or ""
            )
            raw_args = tc.get("arguments")
            if raw_args is None:
                raw_args = fn.get("arguments")
            if raw_args is None:
                raw_args = {}
            if isinstance(raw_args, str):
                raw_args_str = raw_args
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError:
                    parsed_args = {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            elif isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
                raw_args_str = json.dumps(raw_args, ensure_ascii=False)
            else:
                parsed_args = {}
                raw_args_str = "{}"
            return ToolCallEvent(
                tool_call_id=tc_id,
                name=name,
                arguments=parsed_args,
                raw_arguments=raw_args_str,
                raw=event,
            )
        return IgnoredEvent(raw=event)


# ---------------- WebSocket transport helpers (stdlib-only module import) ----------------

def _pick_connect_kwargs(connect_fn: Any, headers: dict[str, str], timeout_s: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (call_kwargs, fallback_bare_kwargs) compatible with websockets 10-15 and mocks."""
    base: dict[str, Any] = {"max_size": 2 << 20, "open_timeout": max(1.0, float(timeout_s))}
    header_key = "additional_headers"
    try:
        sig = inspect.signature(connect_fn)
        params = sig.parameters
        if "additional_headers" in params:
            header_key = "additional_headers"
        elif "extra_headers" in params:
            header_key = "extra_headers"
        elif "headers" in params:
            header_key = "headers"
        if "max_size" not in params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            base.pop("max_size", None)
        if "open_timeout" not in params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            base.pop("open_timeout", None)
    except (TypeError, ValueError):
        pass
    if headers:
        base[header_key] = dict(headers)
    bare: dict[str, Any] = {}
    if headers:
        bare["headers"] = dict(headers)
    return base, bare


def default_ws_connect(url: str, **kwargs: Any) -> Any:
    """Connect with websockets 10-15, preferring IPv4 when reachable to avoid IPv6 stalls."""
    import websockets  # type: ignore

    call_kw = dict(kwargs)
    if "family" not in call_kw:
        try:
            parts = urlsplit(url)
            host = parts.hostname or ""
            if host and ":" not in host:
                port = parts.port or (443 if parts.scheme.lower() == "wss" else 80)
                if socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
                    call_kw["family"] = socket.AF_INET
        except OSError:
            pass
    try:
        ver_major = int(str(getattr(websockets, "__version__", "15")).split(".")[0])
    except Exception:
        ver_major = 15
    if ver_major >= 14:
        return websockets.connect(url, **call_kw)
    if "additional_headers" in call_kw:
        call_kw["extra_headers"] = call_kw.pop("additional_headers")
    return websockets.connect(url, **call_kw)


def _is_signature_mismatch_typeerror(exc: TypeError) -> bool:
    msg = str(exc)
    return (
        "unexpected keyword argument" in msg
        or "got multiple values for keyword argument" in msg
        or "takes no keyword arguments" in msg
    )


@asynccontextmanager
async def open_o5_ws(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    connect_fn: Any = None,
    timeout_s: float = 15.0,
) -> AsyncIterator[Any]:
    """Open a realtime WebSocket with injected connect function or lazy websockets."""
    fn = connect_fn or default_ws_connect
    hdrs = dict(headers or {})
    kwargs, fallback_kwargs = _pick_connect_kwargs(fn, hdrs, timeout_s)
    cm: Any = None
    try:
        cm = fn(url, **kwargs)
    except TypeError as exc:
        if not _is_signature_mismatch_typeerror(exc):
            raise
        try:
            cm = fn(url, **fallback_kwargs) if fallback_kwargs else fn(url)
        except TypeError as exc2:
            if _is_signature_mismatch_typeerror(exc2):
                raise
            raise
    except Exception:
        raise
    # websockets.connect returns an object that is both awaitable and an async CM.
    if hasattr(cm, "__aenter__") and hasattr(cm, "__aexit__"):
        async with cm as ws:
            yield ws
        return
    if inspect.isawaitable(cm):
        ws = await cm
        if hasattr(ws, "__aenter__") and hasattr(ws, "__aexit__"):
            async with ws as conn:
                yield conn
            return
        try:
            yield ws
        finally:
            close = getattr(ws, "close", None)
            if callable(close):
                try:
                    res = close()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
        return
    # Synchronous mock connection object
    ws = cm
    try:
        yield ws
    finally:
        close = getattr(ws, "close", None)
        if callable(close):
            try:
                res = close()
                if inspect.isawaitable(res):
                    await res
            except Exception:
                pass


async def ws_send_json(ws: Any, message: dict[str, Any]) -> None:
    text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    res = ws.send(text)
    if inspect.isawaitable(res):
        await res


async def ws_recv(ws: Any) -> Any:
    res = ws.recv()
    if inspect.isawaitable(res):
        return await res
    return res


async def ws_close_quietly(ws: Any, timeout_s: float = 1.0) -> None:
    close = getattr(ws, "close", None)
    if not callable(close):
        return
    try:
        res = close()
        if inspect.isawaitable(res):
            import asyncio

            await asyncio.wait_for(res, timeout=max(0.1, float(timeout_s)))
    except Exception:
        pass
