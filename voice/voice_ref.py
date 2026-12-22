"""Unified fixed reference voice resolver for VoxCPM2 and MiniCPM-o-5.5.

Constraints:
- Pure read-only in-memory caching (uses Path.read_bytes(), never writes to disk).
- Supports ``builtin:<name>.wav`` (repo assets first, then MaixCAM2 vendor assets)
  and explicit filesystem paths.
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
import re
import threading

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VOICE_REF = "builtin:zh-female-calm.wav"
DEFAULT_VOICE_FILE = "zh-female-calm.wav"
MAX_REF_AUDIO_BYTES = 5 * 1024 * 1024
DEVICE_BUILTIN_VOICE_DIR = Path("/maixapp/modelbest/current/apps/map_omni_cam2/assets")

_SAFE_WAV_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}\.wav$")
_DISABLED_SPECS = frozenset({"", "none", "off", "disabled", "null"})
_MAX_CACHE_ENTRIES = 8
_REF_CACHE_LOCK = threading.Lock()
_REF_CACHE: dict[tuple[str, int, int], bytes] = {}


def _is_valid_wav_bytes(data: bytes | bytearray | None) -> bool:
    if not isinstance(data, (bytes, bytearray)):
        return False
    return (
        12 <= len(data) <= MAX_REF_AUDIO_BYTES
        and bytes(data[:4]) == b"RIFF"
        and bytes(data[8:12]) == b"WAVE"
    )


def resolve_reference_wav_path(
    voice_spec: str | None,
    *,
    base_dir: Path | str | None = None,
) -> Path | None:
    """Resolve a voice spec (``builtin:<name>`` or path) to an existing WAV file."""
    raw = str(voice_spec if voice_spec is not None else DEFAULT_VOICE_REF).strip()
    if raw.lower() in _DISABLED_SPECS:
        return None

    root = Path(base_dir) if base_dir is not None else APP_DIR
    if raw.lower().startswith("builtin:"):
        name = raw.split(":", 1)[1].strip()
        if not name or not _SAFE_WAV_NAME_RE.match(name):
            logger.warning("Rejected invalid builtin voice name: %r", raw)
            return None
        candidates = (
            root / "assets" / "voice" / name,
            APP_DIR / "assets" / "voice" / name,
            DEVICE_BUILTIN_VOICE_DIR / name,
            root / "assets" / "voice" / DEFAULT_VOICE_FILE,
            APP_DIR / "assets" / "voice" / DEFAULT_VOICE_FILE,
        )
        for cand in candidates:
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
        return None

    path = Path(raw)
    if not path.is_absolute():
        cand = root / path
        try:
            if cand.is_file():
                return cand
        except OSError:
            pass
        cand = APP_DIR / path
        try:
            if cand.is_file():
                return cand
        except OSError:
            pass
        return None
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def load_reference_wav_bytes(
    voice_spec: str | None,
    *,
    base_dir: Path | str | None = None,
) -> bytes | None:
    """Load and validate a reference WAV file into a bounded in-memory cache."""
    path = resolve_reference_wav_path(voice_spec, base_dir=base_dir)
    if path is None:
        return None
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError as exc:
        logger.debug("Reference voice stat failed (%s): %s", path, exc)
        return None
    if st.st_size < 12 or st.st_size > MAX_REF_AUDIO_BYTES:
        logger.warning("Reference voice size out of bounds (%d bytes): %s", st.st_size, resolved)
        return None

    cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    with _REF_CACHE_LOCK:
        cached = _REF_CACHE.get(cache_key)
        if cached is not None:
            return cached

    try:
        data = resolved.read_bytes()
    except OSError as exc:
        logger.debug("Reference voice read failed (%s): %s", resolved, exc)
        return None
    if not _is_valid_wav_bytes(data):
        logger.warning("Reference voice is not a valid RIFF/WAVE file: %s", resolved)
        return None

    with _REF_CACHE_LOCK:
        if len(_REF_CACHE) >= _MAX_CACHE_ENTRIES and cache_key not in _REF_CACHE:
            oldest_key = next(iter(_REF_CACHE))
            _REF_CACHE.pop(oldest_key, None)
        _REF_CACHE[cache_key] = data
    return data


def build_o5_tts_prompt_audio(wav_bytes: bytes | bytearray | None) -> dict[str, str] | None:
    """Build the ``o5-harness-rs`` compatible ``tts_prompt_audio`` object payload."""
    if not _is_valid_wav_bytes(wav_bytes):
        return None
    return {
        "source": "base64",
        "format": "wav",
        "data": base64.b64encode(bytes(wav_bytes)).decode("ascii"),
    }


def build_voxcpm_ref_audio_uri(wav_bytes: bytes | bytearray | None) -> str | None:
    """Build the VoxCPM2 ``ref_audio`` data URI string from raw WAV bytes."""
    if not _is_valid_wav_bytes(wav_bytes):
        return None
    return "data:audio/wav;base64," + base64.b64encode(bytes(wav_bytes)).decode("ascii")
