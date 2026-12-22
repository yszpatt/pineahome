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
from typing import Any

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


def _is_valid_builtin_name(name: str) -> bool:
    return (
        bool(name)
        and not name.startswith(".")
        and ".." not in name
        and bool(_SAFE_WAV_NAME_RE.match(name))
    )


def _allowed_voice_dirs(root: Path) -> tuple[Path, ...]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    for candidate_dir in (
        root / "assets" / "voice",
        APP_DIR / "assets" / "voice",
        DEVICE_BUILTIN_VOICE_DIR,
    ):
        try:
            resolved_dir = candidate_dir.resolve()
        except OSError:
            continue
        if resolved_dir not in seen:
            seen.add(resolved_dir)
            dirs.append(resolved_dir)
    return tuple(dirs)


def _is_within_allowed_dirs(resolved: Path, allowed_dirs: tuple[Path, ...]) -> bool:
    return any(allowed_dir in resolved.parents for allowed_dir in allowed_dirs)


def _validate_wav_candidate(
    candidate: Path,
    allowed_dirs: tuple[Path, ...],
) -> tuple[Path | None, bool]:
    """Return ``(resolved_path, rejected)`` for a candidate WAV path.

    ``rejected=True`` indicates the entry exists or is a symlink but violates
    the ``.wav`` suffix, whitelist directory, or regular-file constraints.
    """
    try:
        is_sym = candidate.is_symlink()
        exists = candidate.exists()
    except OSError:
        return None, True
    if not is_sym and not exists:
        return None, False
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None, is_sym
    if (
        candidate.suffix.lower() != ".wav"
        or resolved.suffix.lower() != ".wav"
        or not _is_within_allowed_dirs(resolved, allowed_dirs)
        or not resolved.is_file()
    ):
        return None, True
    return resolved, False


def _has_unsafe_path_syntax(raw: str) -> bool:
    if "\x00" in raw or "\\" in raw:
        return True
    path = Path(raw)
    return ".." in path.parts or path.suffix.lower() != ".wav"


def validate_voice_ref_spec(
    voice_spec: Any,
    *,
    field_name: str = "voice_ref",
    base_dir: Path | str | None = None,
) -> None:
    """Validate a configured voice reference spec against traversal and escapes."""
    raw = str(voice_spec if voice_spec is not None else DEFAULT_VOICE_REF).strip()
    if raw.lower() in _DISABLED_SPECS:
        return

    root = Path(base_dir) if base_dir is not None else APP_DIR
    allowed_dirs = _allowed_voice_dirs(root)
    if raw.lower().startswith("builtin:"):
        name = raw.split(":", 1)[1].strip()
        if not _is_valid_builtin_name(name):
            raise ValueError(f"{field_name} contains invalid builtin voice name: {raw!r}")
        for cand in (
            root / "assets" / "voice" / name,
            APP_DIR / "assets" / "voice" / name,
            DEVICE_BUILTIN_VOICE_DIR / name,
        ):
            _, rejected = _validate_wav_candidate(cand, allowed_dirs)
            if rejected:
                raise ValueError(
                    f"{field_name} resolves outside allowed voice directories or is not a valid .wav: {raw!r}"
                )
        return

    if _has_unsafe_path_syntax(raw):
        raise ValueError(f"{field_name} must be a safe .wav path inside allowed voice directories: {raw!r}")
    path = Path(raw)
    candidates = (path,) if path.is_absolute() else (root / path, APP_DIR / path)
    has_allowed_candidate = False
    for cand in candidates:
        _, rejected = _validate_wav_candidate(cand, allowed_dirs)
        if rejected:
            raise ValueError(
                f"{field_name} resolves outside allowed voice directories or is not a valid .wav: {raw!r}"
            )
        try:
            cand_resolved = cand.resolve(strict=False)
        except OSError:
            continue
        if cand_resolved.suffix.lower() == ".wav" and _is_within_allowed_dirs(
            cand_resolved, allowed_dirs
        ):
            has_allowed_candidate = True
    if not has_allowed_candidate:
        raise ValueError(f"{field_name} must resolve inside allowed voice directories: {raw!r}")


def resolve_reference_wav_path(
    voice_spec: str | None,
    *,
    base_dir: Path | str | None = None,
) -> Path | None:
    """Resolve a voice spec (``builtin:<name>`` or path) to a whitelisted WAV file."""
    raw = str(voice_spec if voice_spec is not None else DEFAULT_VOICE_REF).strip()
    if raw.lower() in _DISABLED_SPECS:
        return None

    root = Path(base_dir) if base_dir is not None else APP_DIR
    allowed_dirs = _allowed_voice_dirs(root)
    if raw.lower().startswith("builtin:"):
        name = raw.split(":", 1)[1].strip()
        if not _is_valid_builtin_name(name):
            logger.warning("Rejected invalid builtin voice name: %r", raw)
            return None
        primary_candidates = (
            root / "assets" / "voice" / name,
            APP_DIR / "assets" / "voice" / name,
            DEVICE_BUILTIN_VOICE_DIR / name,
        )
        for cand in primary_candidates:
            resolved, rejected = _validate_wav_candidate(cand, allowed_dirs)
            if rejected:
                logger.warning("Rejected unsafe builtin voice candidate %s for %r", cand, raw)
                return None
            if resolved is not None:
                return resolved
        if name != DEFAULT_VOICE_FILE:
            logger.warning(
                "Unknown builtin voice %r not found; falling back to %s",
                raw,
                DEFAULT_VOICE_REF,
            )
        fallback_candidates = (
            root / "assets" / "voice" / DEFAULT_VOICE_FILE,
            APP_DIR / "assets" / "voice" / DEFAULT_VOICE_FILE,
            DEVICE_BUILTIN_VOICE_DIR / DEFAULT_VOICE_FILE,
        )
        for cand in fallback_candidates:
            resolved, rejected = _validate_wav_candidate(cand, allowed_dirs)
            if rejected:
                logger.warning("Rejected unsafe fallback voice candidate %s", cand)
                return None
            if resolved is not None:
                return resolved
        return None

    if _has_unsafe_path_syntax(raw):
        logger.warning("Rejected unsafe reference voice path: %r", raw)
        return None
    path = Path(raw)
    candidates = (path,) if path.is_absolute() else (root / path, APP_DIR / path)
    for cand in candidates:
        resolved, rejected = _validate_wav_candidate(cand, allowed_dirs)
        if rejected:
            logger.warning("Rejected reference voice outside whitelist: %s", cand)
            return None
        if resolved is not None:
            return resolved
    if path.is_absolute():
        try:
            abs_resolved = path.resolve(strict=False)
            if not _is_within_allowed_dirs(abs_resolved, allowed_dirs):
                logger.warning("Rejected absolute reference voice outside whitelist: %r", raw)
        except OSError:
            pass
    return None


def load_reference_wav_bytes(
    voice_spec: str | None,
    *,
    base_dir: Path | str | None = None,
) -> bytes | None:
    """Load and validate a reference WAV file into a bounded in-memory cache."""
    root = Path(base_dir) if base_dir is not None else APP_DIR
    path = resolve_reference_wav_path(voice_spec, base_dir=base_dir)
    if path is None:
        return None
    try:
        resolved = path.resolve(strict=True)
        if resolved.suffix.lower() != ".wav" or not _is_within_allowed_dirs(
            resolved, _allowed_voice_dirs(root)
        ):
            logger.warning("Rejected resolved reference voice outside whitelist: %s", resolved)
            return None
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
