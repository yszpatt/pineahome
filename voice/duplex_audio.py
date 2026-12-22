"""Full-duplex 16kHz capture / 24kHz playback pipeline for o5 realtime sessions.

Hardware constraints (MaixCAM2):
- Never use the maix C-bound streaming player for TTS playback: it holds the GIL
  while writing and freezes the UI/mic/asyncio loop. Playback goes through an
  ``aplay -q -D plughw:0,1 -r 24000 -f S16_LE -c 1`` pipe or the vendor
  ``o5-hwref-capture`` helper (AX630C hardware VQE AEC).
- Capture uses non-blocking ``maix.audio.Recorder(block=False)`` polling or
  ``o5-hwref-capture`` stdout, aggregated into strict 1-second 32000-byte units.
- The class is injectable via ``backend=`` so host tests run with zero hardware.
"""
from __future__ import annotations

import array
import logging
import math
import os
from pathlib import Path
import queue
import select
import shutil
import struct
import subprocess
import threading
import time
from typing import Any, Callable

from core.o5_protocol import (
    INPUT_SAMPLE_RATE,
    UNIT_BYTES_16K_PCM16,
    OUTPUT_SAMPLE_RATE,
    pad_audio_unit_16k,
    resample_pcm16,
    upsample_2x_pcm16,
)
from voice.audio_mgr import compute_rms_db

logger = logging.getLogger(__name__)

HWREF_CAPTURE_PATH_DEFAULT = "/maixapp/modelbest/current/apps/map_omni_cam2/o5-hwref-capture"
ALSA_PLAY_DEVICE = "plughw:0,1"
DEFAULT_HWREF_ROUTE = 3
DEFAULT_HWREF_PLAY_RATE = 48000
UNIT_BYTES_16K = UNIT_BYTES_16K_PCM16
HWREF_FRAME_PLAY = 0x50  # b'P': play 24kHz mono S16_LE PCM frame
HWREF_FRAME_FLUSH = 0x46  # b'F': flush queued playback buffer
HWREF_FLUSH_FRAME = struct.pack("<BI", HWREF_FRAME_FLUSH, 0)
HWREF_MAX_FRAME_PAYLOAD = 0xFFFA  # even length <= 0xFFFB (65531B) accepted by o5-hwref-capture
HWREF_CHUNK_BYTES = 4800  # 100ms @ 24kHz S16_LE mono


def encode_hwref_play_frames(
    pcm16: bytes | bytearray,
    *,
    max_chunk_bytes: int = HWREF_CHUNK_BYTES,
) -> bytes:
    """Wrap raw 24kHz mono S16_LE PCM in o5-hwref-capture's 5-byte framed stdin protocol.

    Each frame is ``struct.pack('<BI', 0x50, len(chunk)) + chunk`` with an even payload
    length <= 65530 bytes (``o5-hwref-capture`` rejects raw unframed PCM on stdin).
    """
    raw = bytes(pcm16 or b"")
    if len(raw) % 2:
        raw = raw[:-1]
    if not raw:
        return b""
    limit = max(2, min(HWREF_MAX_FRAME_PAYLOAD, int(max_chunk_bytes)))
    if limit % 2:
        limit -= 1
    out = bytearray()
    for off in range(0, len(raw), limit):
        chunk = raw[off : off + limit]
        out.extend(struct.pack("<BI", HWREF_FRAME_PLAY, len(chunk)))
        out.extend(chunk)
    return bytes(out)


def _scale_pcm16(pcm: bytes, gain: float) -> bytes:
    """Apply a linear software gain to PCM16 mono bytes using stdlib only."""
    if not pcm or abs(gain - 1.0) < 1e-4:
        return pcm
    count = len(pcm) // 2
    if count <= 0:
        return pcm
    vals = struct.unpack(f"<{count}h", pcm[: count * 2])
    out = array.array("h")
    for v in vals:
        scaled = int(v * gain)
        if scaled > 32767:
            scaled = 32767
        elif scaled < -32768:
            scaled = -32768
        out.append(scaled)
    if struct.pack("<h", 1) == b"\x01\x00":
        return out.tobytes()
    out.byteswap()
    return out.tobytes()


def _extract_realtime_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        return {}
    ai = cfg.get("ai")
    if isinstance(ai, dict):
        rt = ai.get("realtime")
        merged = dict(rt) if isinstance(rt, dict) else {}
        for key in ("api_base", "realtime_url"):
            if key in ai:
                merged.setdefault(key, ai[key])
        return merged
    return cfg


class AudioBackendBase:
    """Minimal backend interface implemented by hardware and mock backends."""

    available: bool = True

    def open(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def read(self, max_bytes: int, timeout_s: float = 0.05) -> bytes:
        return b""

    def write(self, pcm24_pcm16: bytes) -> None:
        return None

    def flush(self) -> None:
        return None

    def is_playing(self) -> bool:
        return False


class NullAudioBackend(AudioBackendBase):
    """No-hardware sink/source used on host or when audio devices are missing."""

    available = False

    def __init__(self) -> None:
        self.opened = False
        self.writes = 0
        self.flushes = 0

    def open(self) -> bool:
        self.opened = True
        return True

    def close(self) -> None:
        self.opened = False

    def write(self, pcm24_pcm16: bytes) -> None:
        self.writes += 1

    def flush(self) -> None:
        self.flushes += 1


class HwRefCaptureBackend(AudioBackendBase):
    """Vendor ``o5-hwref-capture`` subprocess backend (AX630C hardware VQE AEC).

    Note: ``o5-hwref-capture`` always accepts 24kHz mono S16_LE PCM on stdin and
    internally resamples to ``--play-rate`` (e.g. 48000 Hz) for ALSA playback and
    16000 Hz for AEC reference. ``upsample_stdin_to_play_rate`` is provided only
    as an explicit override for testing or alternate helper builds.
    """

    def __init__(
        self,
        binary_path: str | Path = HWREF_CAPTURE_PATH_DEFAULT,
        *,
        engine: str = "axfixed",
        route: int = DEFAULT_HWREF_ROUTE,
        play_rate: int = DEFAULT_HWREF_PLAY_RATE,
        device: str = ALSA_PLAY_DEVICE,
        stdin_rate: int = OUTPUT_SAMPLE_RATE,
        stats_interval_s: int = 0,
        upsample_stdin_to_play_rate: bool = False,
    ) -> None:
        self.binary_path = Path(binary_path)
        self.engine = engine if engine in ("axfixed", "axfloat", "speex", "off") else "axfixed"
        try:
            self.route = max(0, min(4, int(route)))
        except (TypeError, ValueError):
            self.route = DEFAULT_HWREF_ROUTE
        self.play_rate = int(play_rate)
        self.stdin_rate = int(stdin_rate)
        self.device = device
        self.stats_interval_s = max(0, int(stats_interval_s or 0))
        self.upsample_stdin_to_play_rate = bool(upsample_stdin_to_play_rate)
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._play_until = 0.0
        self._write_q: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
        self._write_stop = threading.Event()
        self._write_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._closing = False
        self._ever_opened = False
        self._resample_prev_sample: int | None = None
        self.crashed = False
        self.exit_code: int | None = None
        self.last_cmd: list[str] = []
        self.available = self.binary_path.is_file() and os.access(str(self.binary_path), os.X_OK)
        self.last_error = ""

    def _stderr_loop(self, pipe: Any) -> None:
        try:
            while True:
                raw = pipe.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with self._lock:
                    self._stderr_tail.append(line)
                    if len(self._stderr_tail) > 10:
                        del self._stderr_tail[:-10]
                    if "bad stdin" in line.lower() or "AX_AI_GetFrame" in line or "failed" in line.lower() or "error" in line.lower():
                        self.last_error = line
                        logger.warning("o5-hwref-capture stderr: %s", line)
                    else:
                        logger.debug("o5-hwref-capture stderr: %s", line)
        except Exception:
            pass

    def open(self) -> bool:
        if not self.available:
            return False
        start_thread: threading.Thread | None = None
        stderr_thread: threading.Thread | None = None
        with self._lock:
            self._closing = False
            self._ever_opened = True
            self._resample_prev_sample = None
            self.crashed = False
            self.exit_code = None
            self._stderr_tail.clear()
            if self._proc is not None and self._proc.poll() is None:
                proc_ok = True
            else:
                cmd = [
                    str(self.binary_path),
                    "--engine",
                    self.engine,
                    "--route",
                    str(self.route),
                    "--play-rate",
                    str(self.play_rate),
                    "--device",
                    self.device,
                ]
                if self.stats_interval_s > 0:
                    cmd.extend(["--stats", str(self.stats_interval_s)])
                self.last_cmd = list(cmd)
                try:
                    self._proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        bufsize=0,
                    )
                    proc_ok = True
                    if self._proc.stderr is not None:
                        stderr_thread = threading.Thread(
                            target=self._stderr_loop,
                            args=(self._proc.stderr,),
                            name="pinea-o5-hwref-stderr",
                            daemon=True,
                        )
                        self._stderr_thread = stderr_thread
                except Exception as exc:
                    self.last_error = str(exc)
                    logger.warning("o5-hwref-capture start failed: %s", exc)
                    self._proc = None
                    self.available = False
                    proc_ok = False
            if proc_ok:
                self._write_stop.clear()
                if self._write_thread is None or not self._write_thread.is_alive():
                    start_thread = threading.Thread(
                        target=self._write_loop,
                        name="pinea-o5-hwref-write",
                        daemon=True,
                    )
                    self._write_thread = start_thread
        if stderr_thread is not None:
            stderr_thread.start()
        if start_thread is not None:
            start_thread.start()
        return proc_ok

    def _detect_crash_locked(self) -> bool:
        if self._closing:
            return False
        if self.crashed:
            return True
        proc = self._proc
        if proc is None:
            return False
        rc = proc.poll()
        if rc is not None:
            self.exit_code = rc
            self.crashed = True
            if not self.last_error and self._stderr_tail:
                self.last_error = self._stderr_tail[-1]
            return True
        return False

    def has_exited_abnormally(self) -> bool:
        with self._lock:
            return self._detect_crash_locked()

    def _reap_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        if proc is None:
            return
        for attr in ("stdin", "stdout", "stderr"):
            pipe = getattr(proc, attr, None)
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
        try:
            proc.terminate()
            proc.wait(timeout=0.3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.3)
            except Exception:
                pass

    def _reset_proc(self, proc: subprocess.Popen[bytes] | None) -> None:
        with self._lock:
            if self._proc is proc:
                if proc is not None and not self._closing:
                    rc = proc.poll()
                    self.exit_code = rc
                    self.crashed = True
                self._proc = None
        self._reap_proc(proc)

    def close(self) -> None:
        self._write_stop.set()
        try:
            while True:
                self._write_q.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            self._closing = True
            self._ever_opened = False
            self._resample_prev_sample = None
            proc = self._proc
            self._proc = None
            th = self._write_thread
            self._write_thread = None
            err_th = self._stderr_thread
            self._stderr_thread = None
        self._reap_proc(proc)
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.5)
        if err_th is not None and err_th.is_alive() and err_th is not threading.current_thread():
            err_th.join(timeout=0.5)
        self._play_until = 0.0

    def read(self, max_bytes: int, timeout_s: float = 0.05) -> bytes:
        with self._lock:
            proc = self._proc
        if proc is None or proc.stdout is None:
            return b""
        rc = proc.poll()
        if rc is not None:
            with self._lock:
                if not self._closing:
                    self.exit_code = rc
                    self.crashed = True
            return b""
        try:
            raw_fd = proc.stdout.fileno()
            ready, _, _ = select.select([raw_fd], [], [], max(0.0, float(timeout_s)))
            if not ready:
                return b""
            data = os.read(raw_fd, max(1, int(max_bytes)))
            return bytes(data) if data else b""
        except Exception:
            return b""

    def _write_loop(self) -> None:
        while not self._write_stop.is_set():
            try:
                chunk = self._write_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if chunk is None:
                continue
            self._write_chunk(chunk)

    def _write_chunk(self, chunk: bytes) -> None:
        if self._write_stop.is_set():
            return
        with self._lock:
            if self._detect_crash_locked():
                return
            proc = self._proc
            ever_opened = self._ever_opened
            closing = self._closing
        if proc is None or proc.stdin is None:
            if self._write_stop.is_set() or closing or ever_opened or not self.open():
                return
            with self._lock:
                proc = self._proc
        if proc is None or proc.stdin is None:
            return
        framed = encode_hwref_play_frames(chunk)
        if not framed:
            return
        try:
            with self._stdin_lock:
                proc.stdin.write(framed)
                proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            logger.warning("o5-hwref-capture write failed (%s); resetting process", exc)
            self.last_error = str(exc)
            self._reset_proc(proc)

    def write(self, pcm24_pcm16: bytes) -> None:
        if not pcm24_pcm16:
            return
        raw = bytes(pcm24_pcm16)
        if self.upsample_stdin_to_play_rate and self.play_rate != self.stdin_rate:
            with self._lock:
                prev = self._resample_prev_sample
                if self.play_rate == self.stdin_rate * 2:
                    payload, last = upsample_2x_pcm16(raw, prev_sample=prev)
                else:
                    payload, last = resample_pcm16(
                        raw,
                        self.stdin_rate,
                        self.play_rate,
                        prev_sample=prev,
                        return_state=True,
                    )
                self._resample_prev_sample = last
            eff_rate = max(1, self.play_rate)
        else:
            payload = raw
            eff_rate = max(1, self.stdin_rate)
        if not payload:
            return
        dur = len(payload) / float(eff_rate * 2)
        self._play_until = max(self._play_until, time.monotonic() + dur)
        with self._lock:
            if self._detect_crash_locked():
                return
            proc = self._proc
            ever_opened = self._ever_opened
            closing = self._closing
            alive = proc is not None and proc.poll() is None
            th_alive = self._write_thread is not None and self._write_thread.is_alive()
        if not alive or not th_alive:
            if closing or ever_opened or not self.open():
                return
        try:
            self._write_q.put_nowait(payload)
        except queue.Full:
            try:
                self._write_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._write_q.put_nowait(payload)
            except queue.Full:
                pass

    def flush(self) -> None:
        try:
            while True:
                self._write_q.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            self._resample_prev_sample = None
            proc = self._proc
            alive = proc is not None and proc.poll() is None and proc.stdin is not None
            crashed = self.crashed
        self._play_until = 0.0
        if alive and not crashed and proc is not None and proc.stdin is not None:
            try:
                with self._stdin_lock:
                    proc.stdin.write(HWREF_FLUSH_FRAME)
                    proc.stdin.flush()
                return
            except (BrokenPipeError, OSError, ValueError) as exc:
                logger.warning("o5-hwref-capture flush frame failed (%s); restarting helper", exc)
                self.last_error = str(exc)
                self._reset_proc(proc)
        should_reopen = self.available and not self._closing
        if not should_reopen:
            return
        self.close()
        self.open()

    def is_playing(self) -> bool:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
        return alive and time.monotonic() < self._play_until


class SubbandAplayBackend(AudioBackendBase):
    """Pure-Python/ALSA backend: non-blocking Recorder + aplay pipe + ducking/gating.

    Playback never uses maix's blocking player. Echo mitigation is layered:
    ``mic_duck_while_playing`` attenuation, optional half-duplex hard gate, and a
    lightweight frame-energy subband suppressor when ``echo_mode == "subband"``.
    """

    def __init__(
        self,
        *,
        echo_mode: str = "auto",
        mic_duck: float = 0.25,
        mic_gate_while_playing: bool = False,
        gate_tail_ms: int = 200,
        allowed_device: str = ALSA_PLAY_DEVICE,
        aplay_binary: str | None = None,
        recorder_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.echo_mode = str(echo_mode or "auto").strip().lower()
        self.mic_duck = max(0.0, min(1.0, float(mic_duck)))
        self.mic_gate_while_playing = bool(mic_gate_while_playing)
        self.gate_tail_s = max(0.0, float(gate_tail_ms) / 1000.0)
        self.device = str(allowed_device or ALSA_PLAY_DEVICE)
        self._aplay_bin = aplay_binary if aplay_binary is not None else shutil.which("aplay")
        self._recorder_factory = recorder_factory
        self._rec: Any = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._play_q: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
        self._play_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._play_until = 0.0
        self._opened = False
        self.available = True
        self.last_error = ""

    def open(self) -> bool:
        with self._lock:
            if self._opened:
                return True
            self._stop.clear()
            self._opened = True
            self._open_recorder_locked()
            self._ensure_aplay_locked()
            if self._play_thread is None or not self._play_thread.is_alive():
                self._play_thread = threading.Thread(
                    target=self._play_loop, name="pinea-o5-aplay", daemon=True
                )
                self._play_thread.start()
            return True

    def _open_recorder_locked(self) -> None:
        if self._rec is not None:
            return
        try:
            if self._recorder_factory is not None:
                self._rec = self._recorder_factory()
                return
            from maix import audio  # type: ignore

            try:
                self._rec = audio.Recorder(
                    sample_rate=INPUT_SAMPLE_RATE,
                    format=audio.Format.FMT_S16_LE,
                    channel=1,
                    block=False,
                )
            except TypeError:
                self._rec = audio.Recorder(
                    sample_rate=INPUT_SAMPLE_RATE,
                    format=audio.Format.FMT_S16_LE,
                    channel=1,
                )
            try:
                self._rec.volume(100)
            except Exception:
                pass
            try:
                self._rec.record(-1)
            except Exception:
                pass
        except Exception as exc:
            logger.debug("Capturing backend unavailable (%s); silent fallback", exc)
            self._rec = None
            self.last_error = str(exc)

    def _ensure_aplay_locked(self) -> None:
        if self._stop.is_set():
            return
        if self._aplay_bin is None:
            self._aplay_bin = shutil.which("aplay")
        if self._proc is not None and self._proc.poll() is None:
            return
        if not self._aplay_bin:
            self._proc = None
            return
        try:
            self._proc = subprocess.Popen(
                [
                    self._aplay_bin,
                    "-q",
                    "-D",
                    self.device,
                    "-r",
                    str(OUTPUT_SAMPLE_RATE),
                    "-f",
                    "S16_LE",
                    "-c",
                    "1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except Exception as exc:
            logger.debug("aplay start failed (%s)", exc)
            self._proc = None
            self.last_error = str(exc)

    def _play_loop(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._play_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if chunk is None:
                break
            if self._stop.is_set():
                break
            with self._lock:
                if self._stop.is_set():
                    break
                self._ensure_aplay_locked()
                proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                continue
            try:
                proc.stdin.write(chunk)
                proc.stdin.flush()
            except Exception:
                with self._lock:
                    proc = self._proc
                    self._proc = None
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.3)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=0.3)
                        except Exception:
                            pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._play_q.put_nowait(None)
        except queue.Full:
            pass
        th = self._play_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.5)
        with self._lock:
            proc = self._proc
            self._proc = None
            rec = self._rec
            self._rec = None
            self._opened = False
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
        if rec is not None:
            try:
                rec.finish()
            except Exception:
                pass
            try:
                del rec
            except Exception:
                pass
        self._play_until = 0.0
        self._play_thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)

    def read(self, max_bytes: int, timeout_s: float = 0.05) -> bytes:
        with self._lock:
            rec = self._rec
        if rec is None:
            return b""
        try:
            data = rec.record(-1)
            if data:
                return bytes(data[:max_bytes])
        except Exception:
            return b""
        time.sleep(min(0.025, max(0.001, float(timeout_s))))
        return b""

    def write(self, pcm24_pcm16: bytes) -> None:
        if not pcm24_pcm16:
            return
        with self._lock:
            if not self._opened:
                self._opened = True
            self._ensure_aplay_locked()
        dur = len(pcm24_pcm16) / float(OUTPUT_SAMPLE_RATE * 2)
        self._play_until = max(self._play_until, time.monotonic() + dur)
        try:
            self._play_q.put_nowait(bytes(pcm24_pcm16))
        except queue.Full:
            try:
                self._play_q.get_nowait()
                self._play_q.put_nowait(bytes(pcm24_pcm16))
            except Exception:
                pass

    def flush(self) -> None:
        while True:
            try:
                self._play_q.get_nowait()
            except queue.Empty:
                break
        self._play_until = 0.0
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.3)
                except Exception:
                    pass

    def is_playing(self) -> bool:
        if time.monotonic() < self._play_until:
            return True
        try:
            return self._play_q.qsize() > 0
        except Exception:
            return False

    # injected alarm/recorder compatibility
    @property
    def playing_wall(self) -> float:
        return self._play_until + self.gate_tail_s


def create_duplex_backend(cfg: dict[str, Any] | None = None) -> AudioBackendBase:
    rt = _extract_realtime_cfg(cfg)
    voice_cfg = cfg.get("voice", {}) if isinstance(cfg, dict) else {}
    duplex_cfg = voice_cfg.get("duplex", {}) if isinstance(voice_cfg, dict) else {}
    if not isinstance(duplex_cfg, dict):
        duplex_cfg = {}
    echo_mode = str(rt.get("echo_mode", "auto") or "auto").strip().lower()
    binary = Path(
        str(duplex_cfg.get("hwref_binary") or rt.get("hwref_binary") or HWREF_CAPTURE_PATH_DEFAULT)
    )
    if echo_mode in ("auto", "hwref", "axfixed") and binary.is_file() and os.access(str(binary), os.X_OK):
        route_raw = duplex_cfg.get("hwref_route", rt.get("hwref_route", DEFAULT_HWREF_ROUTE))
        rate_raw = duplex_cfg.get("hwref_play_rate", rt.get("hwref_play_rate", DEFAULT_HWREF_PLAY_RATE))
        upsample = bool(duplex_cfg.get("hwref_upsample_stdin", rt.get("hwref_upsample_stdin", False)))
        stats_s = int(duplex_cfg.get("hwref_stats_interval_s", 0) or 0)
        try:
            route = max(0, min(4, int(route_raw)))
        except (TypeError, ValueError):
            route = DEFAULT_HWREF_ROUTE
        try:
            play_rate = int(rate_raw)
        except (TypeError, ValueError):
            play_rate = DEFAULT_HWREF_PLAY_RATE
        return HwRefCaptureBackend(
            binary,
            engine="axfixed",
            route=route,
            play_rate=play_rate,
            stats_interval_s=stats_s,
            upsample_stdin_to_play_rate=upsample,
        )
    duck = float(rt.get("mic_duck_while_playing", 0.25) or 0.0)
    gate = bool(rt.get("mic_gate_while_playing", False)) or echo_mode in ("gate", "half_duplex")
    return SubbandAplayBackend(
        echo_mode=echo_mode,
        mic_duck=duck,
        mic_gate_while_playing=gate,
        gate_tail_ms=int(rt.get("gate_tail_ms", 200) or 0),
    )


class DuplexAudioPipeline:
    """Unified capture/playback facade used by O5RealtimeSession and host tests."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        backend: Any = None,
        audio_mgr: Any = None,
        wake_listener: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg or {}
        self.rt = _extract_realtime_cfg(self.cfg)
        self.clock = clock
        self.audio_mgr = audio_mgr
        self.wake_listener = wake_listener
        self.echo_mode = str(self.rt.get("echo_mode", "auto") or "auto").strip().lower()
        self.input_volume = float(self.rt.get("input_volume", 1.0) or 1.0)
        if self.input_volume > 2.0 and self.input_volume <= 100.0:
            self.input_volume = self.input_volume / 100.0
        self.input_volume = max(0.0, min(2.0, self.input_volume))
        self.output_volume = float(self.rt.get("output_volume", 0.65) or 0.0)
        if self.output_volume > 2.0 and self.output_volume <= 100.0:
            self.output_volume = self.output_volume / 100.0
        self.output_volume = max(0.0, min(2.0, self.output_volume))
        self.mic_gate_while_playing = bool(self.rt.get("mic_gate_while_playing", False)) or (
            self.echo_mode in ("gate", "half_duplex")
        )
        self.gate_tail_s = max(0.0, float(self.rt.get("gate_tail_ms", 200) or 0) / 1000.0)
        self.mic_duck = float(self.rt.get("mic_duck_while_playing", 0.25) or 0.25)
        self.allow_barge_in = bool(self.rt.get("allow_barge_in", True))
        self.unit_bytes = UNIT_BYTES_16K
        self.mic_db = -60.0
        self.fallback_triggered = False
        self._duplex_acquired = False
        self._backend = backend
        self._owns_backend = backend is None
        self._opened = False
        self._lock = threading.Lock()
        self._fallback_lock = threading.Lock()
        self._play_until = 0.0
        self._last_output_ts = 0.0
        self.on_mic_level: Callable[[float], None] | None = None
        self._subband_far_level = 0.0
        self._subband_far_until = 0.0

    @property
    def backend(self) -> Any:
        with self._lock:
            if self._backend is None:
                self._backend = create_duplex_backend(self.cfg)
            return self._backend

    def apply_config(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg or {}
        self.rt = _extract_realtime_cfg(self.cfg)
        vol = float(self.rt.get("output_volume", 0.65) or 0.0)
        if vol > 2.0 and vol <= 100.0:
            vol = vol / 100.0
        self.output_volume = max(0.0, min(2.0, vol))

    def _fallback_to_subband(self, reason: str, failed_backend: Any = None) -> bool:
        with self._fallback_lock:
            with self._lock:
                if failed_backend is not None and self._backend is not failed_backend:
                    return self._backend is not None
                if not self._opened and reason != "open_failed":
                    return False
                target_failed = failed_backend if failed_backend is not None else self._backend
            last_err = getattr(target_failed, "last_error", "") if target_failed is not None else ""
            exit_code = getattr(target_failed, "exit_code", None) if target_failed is not None else None
            logger.warning(
                "o5-hwref-capture %s (exit=%s, detail=%s); falling back to SubbandAplayBackend",
                reason,
                exit_code,
                last_err or "unknown",
            )
            if target_failed is not None:
                try:
                    target_failed.close()
                except Exception:
                    pass
            alt = SubbandAplayBackend(
                echo_mode=self.echo_mode if self.echo_mode not in ("auto", "hwref", "axfixed") else "subband",
                mic_duck=self.mic_duck,
                mic_gate_while_playing=self.mic_gate_while_playing,
                gate_tail_ms=int(self.gate_tail_s * 1000),
            )
            try:
                ok = bool(alt.open())
            except Exception as exc:
                logger.warning("Duplex audio fallback open failed: %s", exc)
                ok = False
            close_alt = False
            with self._lock:
                if not self._opened and reason != "open_failed":
                    close_alt = True
                elif failed_backend is not None and self._backend is not failed_backend:
                    close_alt = True
                else:
                    self._backend = alt
                    self.fallback_triggered = True
            if close_alt:
                try:
                    alt.close()
                except Exception:
                    pass
                return False
            return ok

    def preempt_for_alert(self) -> None:
        """Yield plughw:0,1 immediately so an urgent alert can play without contention."""
        with self._lock:
            self._play_until = 0.0
            self._subband_far_until = 0.0
            self._subband_far_level = 0.0
            backend = self._backend
            release_duplex = self._duplex_acquired
            self._duplex_acquired = False
        try:
            if backend is not None:
                if isinstance(backend, HwRefCaptureBackend):
                    try:
                        backend.close()
                    except Exception as exc:
                        logger.debug("Duplex hwref close on alert preempt failed: %s", exc)
                else:
                    fn = getattr(backend, "flush", None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception as exc:
                            logger.debug("Duplex flush on alert preempt failed: %s", exc)
        finally:
            if release_duplex and self.audio_mgr is not None:
                rel_fn = getattr(self.audio_mgr, "release_duplex", None)
                if callable(rel_fn):
                    try:
                        rel_fn()
                    except Exception:
                        pass

    def open(self) -> bool:
        with self._lock:
            if self._opened:
                return True
            self._opened = True
        # Ensure wake-word worker released /dev/snd/pcmC0D0c before capture opens.
        if self.wake_listener is not None:
            mic_rel = getattr(self.wake_listener, "_mic_released", None)
            pause_fn = getattr(self.wake_listener, "pause", None)
            if callable(pause_fn) and (mic_rel is None or not mic_rel.is_set()):
                try:
                    released = pause_fn(wait_timeout_s=2.5)
                    if not released:
                        logger.warning("WakeWordListener did not confirm mic release before duplex open")
                except Exception as exc:
                    logger.debug("WakeWordListener pause check failed: %s", exc)
        # Coordinate exclusive playback lock and ensure DAC gain/unmute safely.
        if self.audio_mgr is not None:
            acq_fn = getattr(self.audio_mgr, "acquire_duplex", None)
            if callable(acq_fn):
                try:
                    acq_ok = acq_fn(on_preempt=self.preempt_for_alert)
                    if acq_ok is False:
                        logger.warning("AudioManager acquire_duplex timed out; proceeding without exclusive lock")
                    else:
                        self._duplex_acquired = True
                except Exception as exc:
                    logger.debug("AudioManager acquire_duplex skipped: %s", exc)
            ready_fn = getattr(self.audio_mgr, "ensure_speaker_ready", None)
            if callable(ready_fn):
                try:
                    ready_fn(force=True)
                except TypeError:
                    try:
                        ready_fn()
                    except Exception as exc:
                        logger.debug("AudioManager ensure_speaker_ready skipped: %s", exc)
                except Exception as exc:
                    logger.debug("AudioManager ensure_speaker_ready skipped: %s", exc)
        backend = self.backend
        try:
            ok = bool(backend.open())
        except Exception as exc:
            logger.warning("Duplex audio open failed: %s", exc)
            ok = False
        if (
            self._owns_backend
            and isinstance(backend, HwRefCaptureBackend)
            and (not ok or backend.has_exited_abnormally())
        ):
            ok = self._fallback_to_subband("open_failed" if not ok else "exited_immediately", backend)
        if not ok:
            logger.warning("Duplex audio backend unavailable; using zero mic units")
        return bool(ok)

    def start(self) -> bool:
        return self.open()

    def close(self) -> None:
        with self._lock:
            if not self._opened and self._backend is None and not self._duplex_acquired:
                return
            self._opened = False
            backend = self._backend
            if self._owns_backend:
                self._backend = None
            release_duplex = self._duplex_acquired
            self._duplex_acquired = False
        try:
            if backend is not None:
                try:
                    backend.close()
                except Exception as exc:
                    logger.debug("Duplex audio close error: %s", exc)
        finally:
            if release_duplex and self.audio_mgr is not None:
                rel_fn = getattr(self.audio_mgr, "release_duplex", None)
                if callable(rel_fn):
                    try:
                        rel_fn()
                    except Exception:
                        pass
        self._play_until = 0.0
        self.mic_db = -60.0

    def stop(self) -> None:
        self.close()

    def _backend_playing(self) -> bool:
        backend = self._backend
        if backend is None:
            return False
        fn = getattr(backend, "is_playing", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return False

    def is_playing(self) -> bool:
        now = self.clock()
        with self._lock:
            until = self._play_until
        return now < until or self._backend_playing()

    def _read_raw_unit(self, timeout_s: float = 1.05) -> bytes:
        backend = self.backend
        if (
            self._owns_backend
            and isinstance(backend, HwRefCaptureBackend)
            and backend.has_exited_abnormally()
        ):
            self._fallback_to_subband("runtime_exit", backend)
            backend = self.backend
        read_unit = getattr(backend, "read_unit_16k", None)
        if callable(read_unit):
            try:
                data = read_unit()
                if isinstance(data, (bytes, bytearray)):
                    return bytes(data)
            except Exception:
                return b""
        read_fn = getattr(backend, "read", None)
        if not callable(read_fn):
            return b""
        deadline = self.clock() + max(0.05, float(timeout_s))
        buf = bytearray()
        while len(buf) < self.unit_bytes:
            remaining = deadline - self.clock()
            if remaining <= 0:
                break
            try:
                chunk = read_fn(self.unit_bytes - len(buf), min(0.05, remaining))
            except TypeError:
                chunk = read_fn(self.unit_bytes - len(buf))
            except Exception:
                break
            if chunk:
                buf.extend(bytes(chunk))
            else:
                # A hardware-less backend returns immediately; don't spin for a full second.
                avail = getattr(backend, "available", True)
                if not avail:
                    break
                if self.clock() >= deadline:
                    break
                time.sleep(min(0.01, max(0.0, deadline - self.clock())))
        return bytes(buf[: self.unit_bytes])

    def read_unit_16k(self, timeout_s: float = 1.05) -> bytes:
        """Return exactly one second (32000B) of 16kHz mono PCM16, zero-padded if needed."""
        if not self._opened:
            return pad_audio_unit_16k(b"")
        raw = self._read_raw_unit(timeout_s=timeout_s)
        if not raw:
            self.mic_db = -60.0
            return pad_audio_unit_16k(b"")
        now = self.clock()
        with self._lock:
            playing_until = max(self._play_until, getattr(self._backend, "_play_until", 0.0) if self._backend is not None else 0.0)
        playing = self.is_playing() or (now < (playing_until + self.gate_tail_s))
        if self.mic_gate_while_playing and playing:
            self.mic_db = -60.0
            return pad_audio_unit_16k(b"")
        processed = raw
        # Lightweight frame-energy subband echo suppressor.
        if self.echo_mode in ("subband", "auto", "hwref", "axfixed") and playing:
            processed = self._subband_suppress(processed, now)
        if playing and self.mic_duck < 0.999:
            processed = _scale_pcm16(processed, self.mic_duck)
        if abs(self.input_volume - 1.0) > 1e-4:
            processed = _scale_pcm16(processed, self.input_volume)
        self.mic_db = compute_rms_db(processed)
        cb = self.on_mic_level
        if cb is not None:
            try:
                cb(self.mic_db)
            except Exception:
                pass
        return pad_audio_unit_16k(processed)

    def _subband_suppress(self, pcm: bytes, now: float) -> bytes:
        """Attenuate low-level near-end frames while far-end playback energy is active."""
        if not pcm:
            return pcm
        # 16ms frames @16kHz = 512 bytes (256 samples); keep simple and fast.
        frame_bytes = 512
        out = bytearray()
        far_active = now < self._subband_far_until and self._subband_far_level > 0.01
        for off in range(0, len(pcm), frame_bytes):
            frame = pcm[off : off + frame_bytes]
            if far_active and len(frame) >= 2:
                db = compute_rms_db(frame)
                # Near-end speech is typically much louder than residual echo.
                if db < max(-42.0, -22.0 + 20.0 * math.log10(max(self._subband_far_level, 1e-4))):
                    frame = _scale_pcm16(frame, 0.35)
            out.extend(frame)
        return bytes(out)

    def write_pcm_24k(self, pcm16_bytes: bytes | bytearray | None) -> None:
        """Queue 24kHz mono PCM16 bytes for playback with conservative volume gain."""
        if not pcm16_bytes:
            return
        raw = bytes(pcm16_bytes)
        # Accept float32 chunks defensively (v4 stream) by detecting caller-provided bytes length?
        # The session layer normalizes to PCM16 before calling; keep raw PCM16 here.
        scaled = _scale_pcm16(raw, self.output_volume) if abs(self.output_volume - 1.0) > 1e-4 else raw
        if len(scaled) % 2:
            scaled = scaled[:-1]
        if not scaled:
            return
        dur = len(scaled) / float(OUTPUT_SAMPLE_RATE * 2)
        now = self.clock()
        with self._lock:
            self._play_until = max(self._play_until, now + dur)
            self._last_output_ts = now
            self._subband_far_level = max(0.01, min(1.0, 1.0 if dur > 0 else 0.0))
            self._subband_far_until = max(self._subband_far_until, now + dur + self.gate_tail_s)
            backend = self._backend
        if (
            self._owns_backend
            and isinstance(backend, HwRefCaptureBackend)
            and backend.has_exited_abnormally()
        ):
            self._fallback_to_subband("runtime_exit", backend)
            with self._lock:
                backend = self._backend
        if backend is not None:
            writer = getattr(backend, "write", None)
            if not callable(writer):
                writer = getattr(backend, "write_pcm_24k", None)
            if callable(writer):
                try:
                    writer(scaled)
                except Exception as exc:
                    logger.debug("Duplex audio write failed: %s", exc)

    def play_pcm24(self, pcm16_bytes: bytes | bytearray | None) -> None:
        self.write_pcm_24k(pcm16_bytes)

    def flush_output(self) -> None:
        """Immediately drop queued playback (barge-in / privacy / session close)."""
        with self._lock:
            self._play_until = 0.0
            self._subband_far_until = 0.0
            self._subband_far_level = 0.0
            backend = self._backend
        if (
            self._owns_backend
            and isinstance(backend, HwRefCaptureBackend)
            and backend.has_exited_abnormally()
        ):
            self._fallback_to_subband("runtime_exit", backend)
            with self._lock:
                backend = self._backend
        if backend is not None:
            fn = getattr(backend, "flush", None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    logger.debug("Duplex audio flush failed: %s", exc)

    @property
    def input_sample_rate(self) -> int:
        return INPUT_SAMPLE_RATE

    @property
    def output_sample_rate(self) -> int:
        return OUTPUT_SAMPLE_RATE
