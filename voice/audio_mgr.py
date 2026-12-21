"""Thread-safe 16kHz audio capture, playback tones, and WAV encoding."""
import array
import io
import logging
import math
import struct
import subprocess
import threading
import time
from typing import Any, Callable
import wave

logger = logging.getLogger(__name__)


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


class AudioManager:
    """Mutually-exclusive audio recorder and feedback player for MaixCAM2."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        v_cfg = cfg.get("voice", {})
        self.record_max_s = float(v_cfg.get("record_max_s", 6.0))
        self.silence_stop_s = float(v_cfg.get("silence_stop_s", 1.2))
        self.silence_threshold_db = float(v_cfg.get("silence_threshold_db", -42.0))
        self.mic_dig_gain = int(v_cfg.get("mic_dig_gain", 0) or 0)
        self._lock = threading.Lock()
        self.busy = False

    def apply_config(self, cfg: dict[str, Any]) -> None:
        """Hot-reload audio capture timings and ALSA digital gain."""
        v_cfg = cfg.get("voice", {})
        self.record_max_s = float(v_cfg.get("record_max_s", 6.0))
        self.silence_stop_s = float(v_cfg.get("silence_stop_s", 1.2))
        self.silence_threshold_db = float(v_cfg.get("silence_threshold_db", -42.0))
        new_gain = int(v_cfg.get("mic_dig_gain", 0) or 0)
        if new_gain != self.mic_dig_gain:
            self.mic_dig_gain = new_gain
            if new_gain > 0 and not self.busy:
                apply_mic_dig_gain(new_gain)

    def play_tone(self, kind: str = "chime") -> bool:
        """Play short local feedback tone ('start' | 'ok' | 'alert' | 'chime')."""
        if not self._lock.acquire(blocking=False):
            return False
        self.busy = True
        player = None
        try:
            from maix import audio  # type: ignore

            if kind == "start":
                pcm = synthesize_tone_pcm(660.0, 0.10) + synthesize_tone_pcm(880.0, 0.12)
            elif kind == "alert":
                pcm = synthesize_tone_pcm(880.0, 0.14) + synthesize_tone_pcm(587.0, 0.16)
            elif kind == "ok":
                pcm = synthesize_tone_pcm(523.0, 0.09) + synthesize_tone_pcm(784.0, 0.13)
            else:
                pcm = synthesize_tone_pcm(720.0, 0.12)

            player = audio.Player(sample_rate=16000, format=audio.Format.FMT_S16_LE, channel=1)
            player.volume(68)
            player.play(pcm)
            time.sleep(0.28)
            return True
        except Exception as exc:
            logger.debug("Audio playback skipped (%s)", exc)
            return False
        finally:
            if player is not None:
                try:
                    del player
                except Exception:
                    pass
            self.busy = False
            self._lock.release()

    def record_utterance(
        self,
        on_level: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        """Record 16kHz mono PCM with silence-tail auto-stop and mutex protection."""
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
                speech_seen = False
                last_voice_ts = start_ts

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
                        if db > self.silence_threshold_db:
                            speech_seen = True
                            last_voice_ts = now
                        elif speech_seen and (now - last_voice_ts) >= self.silence_stop_s:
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
