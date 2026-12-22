"""Thread-safe 16kHz audio capture, aplay playback pipeline, DAC safety, and arbitration."""
from __future__ import annotations

import array
import io
import logging
import math
from pathlib import Path
import shutil
import struct
import subprocess
import threading
import time
from typing import Any, Callable
import wave

logger = logging.getLogger(__name__)

ALSA_PLAY_DEVICE = "plughw:0,1"
DEFAULT_LOCAL_SPEAKER_GAIN = 45
MIN_LOCAL_SPEAKER_GAIN = 0
MAX_LOCAL_SPEAKER_GAIN = 90
_WRITE_CHUNK_BYTES = 4096
_PRIORITY_RANKS = {"low": 0, "normal": 0, "info": 0, "warning": 1, "alert": 2, "urgent": 2}


def pcm_bytes_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit mono little-endian PCM bytes into a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def compute_rms_db(pcm_bytes: bytes) -> float:
    """Calculate RMS loudness in dBFS from 16-bit signed PCM bytes without numpy."""
    sample_count = len(pcm_bytes) // 2
    if sample_count <= 0:
        return -60.0
    samples = struct.unpack(f"<{sample_count}h", pcm_bytes[: sample_count * 2])
    mean_sq = sum((s / 32768.0) ** 2 for s in samples) / sample_count
    rms = math.sqrt(max(mean_sq, 1e-12))
    return max(-60.0, min(0.0, 20.0 * math.log10(rms)))


def synthesize_tone_pcm(
    freq_hz: float,
    duration_s: float = 0.14,
    volume: float = 0.22,
    sample_rate: int = 16000,
) -> bytes:
    """Generate a smooth sine-wave PCM tone with short fade-in/out to avoid clicks."""
    n = max(1, int(sample_rate * duration_s))
    fade = max(1, min(n // 4, int(sample_rate * 0.01)))
    arr = array.array("h")
    for i in range(n):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i >= n - fade:
            env = (n - 1 - i) / fade
        val = math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)) * volume * env
        arr.append(max(-32767, min(32767, int(val * 32767.0))))
    return arr.tobytes()


def clamp_speaker_gain(
    gain: Any,
    default: int = DEFAULT_LOCAL_SPEAKER_GAIN,
    *,
    min_gain: int = MIN_LOCAL_SPEAKER_GAIN,
    max_gain: int = MAX_LOCAL_SPEAKER_GAIN,
) -> int:
    """Clamp ALSA TX digital gain to a conservative safe range [0..90]."""
    try:
        val = int(round(float(gain)))
    except (TypeError, ValueError):
        val = int(default)
    return max(min_gain, min(max_gain, val))


def apply_mic_dig_gain(gain: int | None) -> bool:
    """Best-effort adjustment of ALSA capture digital gain ('RX LEFT/RIGHT DIG GAIN')."""
    if gain is None or int(gain) <= 0:
        return False
    val = str(max(0, min(120, int(gain))))
    ok = True
    for ctrl in ("RX LEFT DIG GAIN", "RX RIGHT DIG GAIN"):
        try:
            res = subprocess.run(
                ["amixer", "-q", "sset", ctrl, val],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            if res.returncode != 0:
                ok = False
        except Exception:
            return False
    return ok


def ensure_dac_playback_ready(
    gain: int = DEFAULT_LOCAL_SPEAKER_GAIN,
    *,
    max_gain: int = MAX_LOCAL_SPEAKER_GAIN,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Set conservative TX digital gain BEFORE unmuting ALSA DAC MUTE."""
    clamped = clamp_speaker_gain(gain, max_gain=max_gain)
    run_fn = runner or subprocess.run
    commands = (
        ["amixer", "-q", "sset", "TX LEFT DIG GAIN", str(clamped)],
        ["amixer", "-q", "sset", "TX RIGHT DIG GAIN", str(clamped)],
        ["amixer", "-q", "sset", "DAC MUTE", "off"],
    )
    ok = True
    unmuted = False
    for idx, cmd in enumerate(commands):
        try:
            res = run_fn(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            if getattr(res, "returncode", 1) != 0:
                ok = False
                if idx == 2:
                    unmuted = False
            elif idx == 2:
                unmuted = True
        except Exception as exc:
            logger.debug("DAC mixer command %s skipped (%s)", cmd, exc)
            return {"ok": False, "gain": clamped, "unmuted": False}
    return {"ok": ok, "gain": clamped, "unmuted": unmuted}


def _priority_rank(priority: int | str) -> int:
    if isinstance(priority, bool):
        return 0
    if isinstance(priority, int):
        return priority
    return _PRIORITY_RANKS.get(str(priority or "normal").strip().lower(), 0)


def _is_loopback_card0() -> bool:
    """Detect headless Linux snd-aloop card 0 so unit tests do not block on silent loopback."""
    card_id = Path("/proc/asound/card0/id")
    try:
        return card_id.is_file() and card_id.read_text(encoding="utf-8", errors="ignore").strip() == "Loopback"
    except OSError:
        return False


def _stop_proc(proc: Any, *, timeout_s: float = 0.3) -> None:
    if proc is None:
        return
    try:
        if getattr(proc, "stdin", None) is not None:
            proc.stdin.close()
    except Exception:
        pass
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=timeout_s)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=timeout_s)
        except Exception:
            pass


class AudioArbiter:
    """Exclusive playback/duplex coordinator preventing concurrent plughw:0,1 contention."""

    def __init__(self) -> None:
        self._state_lock = threading.Lock()
        self._playback_lock = threading.Lock()
        self._duplex_active = False
        self._duplex_on_preempt: Callable[[], None] | None = None
        self._duplex_released = threading.Event()
        self._duplex_released.set()
        self._active_priority = -1
        self._active_cancel: threading.Event | None = None
        self._active_proc: Any = None

    def is_duplex_active(self) -> bool:
        with self._state_lock:
            return self._duplex_active

    def preempt_duplex(self) -> bool:
        with self._state_lock:
            if not self._duplex_active:
                return False
            cb = self._duplex_on_preempt
        if callable(cb):
            try:
                cb()
                return True
            except Exception as exc:
                logger.debug("duplex preempt callback failed: %s", exc)
        return False

    def acquire_duplex(
        self,
        on_preempt: Callable[[], None] | None = None,
        wait_timeout_s: float = 1.5,
    ) -> bool:
        with self._state_lock:
            cancel_ev = self._active_cancel
            proc = self._active_proc
        if cancel_ev is not None:
            cancel_ev.set()
        if proc is not None:
            _stop_proc(proc)
        acquired = self._playback_lock.acquire(timeout=max(0.0, float(wait_timeout_s)))
        if not acquired:
            return False
        try:
            with self._state_lock:
                self._duplex_active = True
                self._duplex_on_preempt = on_preempt
                self._duplex_released.clear()
        finally:
            self._playback_lock.release()
        return True

    def release_duplex(self) -> None:
        with self._state_lock:
            self._duplex_active = False
            self._duplex_on_preempt = None
            self._duplex_released.set()

    def cancel_playback(self, *, only_if_below: int | str | None = None) -> bool:
        """Cancel active aplay playback (optionally only when its priority is lower)."""
        threshold = None if only_if_below is None else _priority_rank(only_if_below)
        with self._state_lock:
            cancel_ev = self._active_cancel
            proc = self._active_proc
            cur_prio = self._active_priority
            if cancel_ev is None:
                return False
            if threshold is not None and cur_prio >= threshold:
                return False
            cancel_ev.set()
        if proc is not None:
            _stop_proc(proc)
        return True

    def request_playback(
        self,
        priority: int | str = 0,
        preempt: bool = False,
        wait_timeout_s: float = 0.0,
        duplex_wait_timeout_s: float = 0.5,
    ) -> tuple[bool, threading.Event | None]:
        rank = _priority_rank(priority)
        with self._state_lock:
            duplex_on = self._duplex_active
            cur_prio = self._active_priority
            cur_cancel = self._active_cancel
            cur_proc = self._active_proc

        if duplex_on:
            # Only priority > 0 (warning/alert/urgent) may preempt an active duplex session.
            if rank <= 0:
                return False, None
            self.preempt_duplex()
            if not self._duplex_released.wait(timeout=max(0.0, float(duplex_wait_timeout_s))):
                logger.warning("Timed out waiting for duplex audio release before urgent playback")
                return False, None

        want_preempt = bool(preempt) and rank > cur_prio
        if want_preempt and cur_cancel is not None:
            cur_cancel.set()
            if cur_proc is not None:
                _stop_proc(cur_proc)
            acquired = self._playback_lock.acquire(timeout=1.0)
        elif wait_timeout_s > 0.0:
            acquired = self._playback_lock.acquire(timeout=float(wait_timeout_s))
        else:
            acquired = self._playback_lock.acquire(blocking=False)

        if not acquired:
            return False, None

        cancel_ev = threading.Event()
        with self._state_lock:
            self._active_priority = rank
            self._active_cancel = cancel_ev
            self._active_proc = None
        return True, cancel_ev

    def register_active_proc(self, proc: Any, cancel_event: threading.Event) -> None:
        with self._state_lock:
            if self._active_cancel is cancel_event:
                self._active_proc = proc

    def finish_playback(self, cancel_event: threading.Event) -> None:
        with self._state_lock:
            if self._active_cancel is cancel_event:
                self._active_cancel = None
                self._active_proc = None
                self._active_priority = -1
        try:
            self._playback_lock.release()
        except RuntimeError:
            pass


def _coerce_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("", "0", "false", "no", "off", "none", "null"):
            return False
        if low in ("1", "true", "yes", "on"):
            return True
    return default if val is None else bool(val)


class LegacyVADTracker:
    """Adaptive RMS-dB VAD that tracks quiet ambient noise without barge-in poisoning."""

    def __init__(
        self,
        *,
        silence_threshold_db: float = -42.0,
        silence_stop_s: float = 1.2,
        start_ts: float = 0.0,
        min_speech_s: float = 0.35,
        max_floor_samples: int = 24,
    ) -> None:
        self.silence_threshold_db = float(silence_threshold_db)
        self.silence_stop_s = float(silence_stop_s)
        self.min_speech_s = float(min_speech_s)
        self.max_floor_samples = max(4, int(max_floor_samples))
        self.floor_sample_cap_db = min(-28.0, self.silence_threshold_db + 4.5)
        self.max_eff_threshold_db = max(
            self.silence_threshold_db,
            min(-32.0, self.silence_threshold_db + 9.0),
        )
        self.floor_samples: list[float] = []
        self.speech_seen = False
        self.speech_start_ts = float(start_ts)
        self.last_voice_ts = float(start_ts)
        self.active_streak = 0
        self.eff_threshold_db = self.silence_threshold_db

    def current_threshold_db(self) -> float:
        if len(self.floor_samples) < 2:
            return self.silence_threshold_db
        ordered = sorted(self.floor_samples)
        ambient_db = ordered[len(ordered) // 4]
        return max(
            self.silence_threshold_db,
            min(self.max_eff_threshold_db, ambient_db + 4.5),
        )

    def update(self, db: float, now: float) -> bool:
        """Feed one RMS-dB window and return True when trailing silence ends the utterance."""
        val = float(db)
        cur_thresh = self.current_threshold_db()
        if val <= self.floor_sample_cap_db and (len(self.floor_samples) < 2 or val <= cur_thresh):
            self.floor_samples.append(val)
            if len(self.floor_samples) > self.max_floor_samples:
                del self.floor_samples[0]

        eff_threshold = self.current_threshold_db()
        self.eff_threshold_db = eff_threshold
        if val > eff_threshold:
            self.active_streak += 1
            self.last_voice_ts = now
            if not self.speech_seen and (self.active_streak >= 2 or val > eff_threshold + 6.0):
                self.speech_seen = True
                self.speech_start_ts = now
            return False

        self.active_streak = 0
        return (
            self.speech_seen
            and (now - self.speech_start_ts) >= self.min_speech_s
            and (now - self.last_voice_ts) >= self.silence_stop_s
        )


class AudioManager:
    """Mutually-exclusive audio recorder and GIL-safe aplay playback manager."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        aplay_binary: str | None = None,
        amixer_runner: Callable[..., Any] | None = None,
    ) -> None:
        v_cfg = cfg.get("voice", {}) if isinstance(cfg, dict) else {}
        self.record_max_s = float(v_cfg.get("record_max_s", 6.0))
        self.silence_stop_s = float(v_cfg.get("silence_stop_s", 1.2))
        self.silence_threshold_db = float(v_cfg.get("silence_threshold_db", -42.0))
        self.mic_dig_gain = int(v_cfg.get("mic_dig_gain", 0) or 0)
        self.local_speaker_enabled = _coerce_bool(v_cfg.get("local_speaker_enabled", True), True)
        self.local_speaker_gain = clamp_speaker_gain(
            v_cfg.get("local_speaker_gain", DEFAULT_LOCAL_SPEAKER_GAIN)
        )
        self.playback_device = str(v_cfg.get("playback_device", ALSA_PLAY_DEVICE) or ALSA_PLAY_DEVICE).strip()
        self.auto_unmute_dac = _coerce_bool(v_cfg.get("auto_unmute_dac", True), True)

        self._aplay_binary = aplay_binary
        self._amixer_runner = amixer_runner
        self._dac_ready_gain: int | None = None
        self._dac_unavailable = False
        self.arbiter = AudioArbiter()
        self._lock = threading.Lock()
        self._busy_lock = threading.Lock()
        self._busy = False

    @property
    def busy(self) -> bool:
        with self._busy_lock:
            return self._busy

    @busy.setter
    def busy(self, value: bool) -> None:
        with self._busy_lock:
            self._busy = bool(value)

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload audio capture timings, local speaker gain, and mixer preferences."""
        v_cfg = cfg.get("voice", {}) if isinstance(cfg, dict) else {}
        self.record_max_s = float(v_cfg.get("record_max_s", 6.0))
        self.silence_stop_s = float(v_cfg.get("silence_stop_s", 1.2))
        self.silence_threshold_db = float(v_cfg.get("silence_threshold_db", -42.0))
        self.local_speaker_enabled = _coerce_bool(v_cfg.get("local_speaker_enabled", True), True)
        new_spk_gain = clamp_speaker_gain(
            v_cfg.get("local_speaker_gain", DEFAULT_LOCAL_SPEAKER_GAIN)
        )
        if new_spk_gain != self.local_speaker_gain:
            self.local_speaker_gain = new_spk_gain
            self._dac_ready_gain = None
            self._dac_unavailable = False
        new_dev = str(v_cfg.get("playback_device", ALSA_PLAY_DEVICE) or ALSA_PLAY_DEVICE).strip()
        if new_dev != self.playback_device:
            self.playback_device = new_dev
        self.auto_unmute_dac = _coerce_bool(v_cfg.get("auto_unmute_dac", True), True)

        new_gain = int(v_cfg.get("mic_dig_gain", 0) or 0)
        if new_gain != self.mic_dig_gain:
            self.mic_dig_gain = new_gain
            if new_gain > 0 and not self.busy and not self.is_duplex_active():
                apply_mic_dig_gain(new_gain)

    def acquire_duplex(
        self,
        on_preempt: Callable[[], None] | None = None,
        wait_timeout_s: float = 1.5,
    ) -> bool:
        return self.arbiter.acquire_duplex(on_preempt=on_preempt, wait_timeout_s=wait_timeout_s)

    def release_duplex(self) -> None:
        self.arbiter.release_duplex()

    def is_duplex_active(self) -> bool:
        return self.arbiter.is_duplex_active()

    def preempt_duplex(self) -> bool:
        return self.arbiter.preempt_duplex()

    def _resolve_aplay_binary(self) -> str | None:
        if self._aplay_binary is not None:
            return self._aplay_binary or None
        found = shutil.which("aplay")
        if not found:
            return None
        if self.playback_device.startswith(("plughw:0,", "hw:0,")) and _is_loopback_card0():
            return None
        return found

    def ensure_speaker_ready(self, *, force: bool = False) -> bool:
        """Apply conservative TX digital gain and unmute DAC safely.

        Pass ``force=True`` at session open so an externally re-muted DAC
        (``DAC MUTE: on``) is always cleared even when the gain value is unchanged.
        """
        if not self.local_speaker_enabled or not self.auto_unmute_dac:
            return False
        if not force and self._dac_ready_gain == self.local_speaker_gain:
            return True
        if not force and self._dac_unavailable and self._amixer_runner is None:
            return False
        res = ensure_dac_playback_ready(
            self.local_speaker_gain,
            runner=self._amixer_runner,
        )
        if res.get("ok"):
            self._dac_ready_gain = int(res["gain"])
            self._dac_unavailable = False
            return True
        self._dac_unavailable = True
        return False

    def play_pcm(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        channels: int = 1,
        *,
        priority: int | str = "normal",
        preempt: bool = False,
        wait_timeout_s: float = 0.0,
        timeout_s: float = 30.0,
    ) -> bool:
        """Stream raw S16_LE PCM bytes through an `aplay` subprocess and drain cleanly."""
        if not self.local_speaker_enabled or not pcm_bytes:
            return False
        aplay_bin = self._resolve_aplay_binary()
        if not aplay_bin:
            logger.debug("aplay unavailable; skipping local PCM playback")
            return False

        sr = max(8000, int(sample_rate))
        ch = max(1, int(channels))
        frame_size = ch * 2
        payload = bytes(pcm_bytes)
        if len(payload) % frame_size:
            payload = payload[: (len(payload) // frame_size) * frame_size]
        if not payload:
            return False

        acquired, cancel_ev = self.arbiter.request_playback(
            priority=priority,
            preempt=preempt,
            wait_timeout_s=wait_timeout_s,
        )
        if not acquired or cancel_ev is None:
            return False

        self.busy = True
        proc: subprocess.Popen[bytes] | None = None
        cancelled = False
        try:
            self.ensure_speaker_ready()
            cmd = [
                aplay_bin,
                "-q",
                "-D",
                self.playback_device,
                "-r",
                str(sr),
                "-f",
                "S16_LE",
                "-c",
                str(ch),
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self.arbiter.register_active_proc(proc, cancel_ev)

            if proc.stdin is None:
                return False

            deadline = time.monotonic() + max(1.0, float(timeout_s))
            for off in range(0, len(payload), _WRITE_CHUNK_BYTES):
                if cancel_ev.is_set() or time.monotonic() >= deadline:
                    cancelled = True
                    break
                proc.stdin.write(payload[off : off + _WRITE_CHUNK_BYTES])

            if cancelled or cancel_ev.is_set():
                _stop_proc(proc)
                return False

            # Natural drain: flush + close stdin so aplay finishes its buffered tail cleanly.
            try:
                proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.stdin.close()
            except Exception:
                pass

            while proc.poll() is None:
                if cancel_ev.is_set() or time.monotonic() >= deadline:
                    cancelled = True
                    _stop_proc(proc)
                    return False
                time.sleep(0.02)

            return proc.returncode == 0 and not cancel_ev.is_set()
        except Exception as exc:
            logger.debug("aplay playback skipped (%s)", exc)
            _stop_proc(proc)
            return False
        finally:
            self.busy = False
            self.arbiter.finish_playback(cancel_ev)

    def play_wav_bytes(
        self,
        wav_bytes: bytes,
        *,
        priority: int | str = "normal",
        preempt: bool = False,
        wait_timeout_s: float = 0.5,
    ) -> bool:
        """Decode PCM16 WAV bytes (tolerating streaming `0xFFFFFFFF` sizes) and play via aplay."""
        if not self.local_speaker_enabled or not wav_bytes:
            return False
        try:
            from voice.voxcpm_client import parse_wav_bytes

            pcm, sr, ch, _sw = parse_wav_bytes(wav_bytes)
        except Exception as exc:
            logger.warning("Invalid WAV bytes skipped: %s", exc)
            return False
        return self.play_pcm(
            pcm,
            sample_rate=sr,
            channels=ch,
            priority=priority,
            preempt=preempt,
            wait_timeout_s=wait_timeout_s,
        )

    def play_wav_file(
        self,
        path: Path | str,
        *,
        priority: int | str = "normal",
        preempt: bool = False,
        wait_timeout_s: float = 0.5,
    ) -> bool:
        """Read a static PCM16 WAV file and play it cleanly via aplay."""
        if not self.local_speaker_enabled:
            return False
        wav_path = Path(path)
        if not wav_path.is_file():
            return False
        try:
            data = wav_path.read_bytes()
        except OSError as exc:
            logger.warning("Failed reading WAV file %s: %s", wav_path, exc)
            return False
        return self.play_wav_bytes(
            data,
            priority=priority,
            preempt=preempt,
            wait_timeout_s=wait_timeout_s,
        )

    def play_tone(self, kind: str = "chime", *, priority: int | str = "normal") -> bool:
        """Play short local feedback tone ('start' | 'ok' | 'alert' | 'chime') via aplay."""
        if kind == "start":
            pcm = synthesize_tone_pcm(660.0, 0.10) + synthesize_tone_pcm(880.0, 0.12)
        elif kind == "alert":
            pcm = synthesize_tone_pcm(880.0, 0.14) + synthesize_tone_pcm(587.0, 0.16)
        elif kind == "ok":
            pcm = synthesize_tone_pcm(523.0, 0.09) + synthesize_tone_pcm(784.0, 0.13)
        else:
            pcm = synthesize_tone_pcm(720.0, 0.12)
        return self.play_pcm(
            pcm,
            sample_rate=16000,
            channels=1,
            priority=priority,
            preempt=(_priority_rank(priority) > 0),
            wait_timeout_s=0.0,
        )

    def record_utterance(
        self,
        on_level: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        """Record 16kHz mono PCM with silence-tail auto-stop and mutex protection."""
        if self.is_duplex_active():
            return b""
        with self._lock:
            self.busy = True
            rec = None
            try:
                from maix import audio  # type: ignore

                if self.mic_dig_gain > 0:
                    apply_mic_dig_gain(self.mic_dig_gain)

                try:
                    rec = audio.Recorder(
                        sample_rate=16000,
                        format=audio.Format.FMT_S16_LE,
                        channel=1,
                        block=False,
                    )
                except TypeError:
                    rec = audio.Recorder(
                        sample_rate=16000,
                        format=audio.Format.FMT_S16_LE,
                        channel=1,
                    )
                rec.volume(100)
                try:
                    rec.record(-1)
                except Exception:
                    pass

                chunks: list[bytes] = []
                vad_buf = bytearray()
                start_ts = time.monotonic()
                vad = LegacyVADTracker(
                    silence_threshold_db=self.silence_threshold_db,
                    silence_stop_s=self.silence_stop_s,
                    start_ts=start_ts,
                )

                while (time.monotonic() - start_ts) < self.record_max_s:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    time.sleep(0.03)
                    data = rec.record(-1)
                    if not data:
                        continue
                    chunks.append(data)
                    vad_buf.extend(data)
                    if len(vad_buf) >= 1600:
                        db = compute_rms_db(bytes(vad_buf))
                        vad_buf.clear()
                        now = time.monotonic()
                        if on_level is not None:
                            on_level(db)
                        if vad.update(db, now):
                            break

                try:
                    rec.finish()
                except Exception:
                    pass
                return b"".join(chunks)
            except Exception as exc:
                logger.warning("Audio record failed: %s", exc)
                return b""
            finally:
                if rec is not None:
                    try:
                        del rec
                    except Exception:
                        pass
                self.busy = False
