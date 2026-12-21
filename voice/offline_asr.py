"""On-device NPU offline command ASR and wake-word KWS via isolated worker subprocess."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

from voice.audio_mgr import pcm_bytes_to_wav_bytes

logger = logging.getLogger(__name__)

DEFAULT_OFFLINE_MODEL = "/root/models/am_3332_192_int8.mud"
WORKER_SCRIPT = Path(__file__).resolve().with_name("kws_worker.py")
KWS_JSON_SENTINEL = "PINEA_KWS_JSON:"

_SPEECH_IMPORTABLE_CACHE: bool | None = None

# Predefined Mandarin pinyin command table compatible with am_3332_192 vocabulary
DEFAULT_OFFLINE_COMMANDS: list[tuple[str, str]] = [
    ("da3 kai1 sha1 fa1 deng1", "打开沙发灯"),
    ("guan1 bi4 sha1 fa1 deng1", "关闭沙发灯"),
    ("sha1 fa1 deng1 tiao2 an4", "打开沙发灯25%"),
    ("sha1 fa1 deng1 tiao2 liang4", "打开沙发灯100%"),
    ("da3 kai1 wang3 guan1 deng1", "打开网关灯"),
    ("guan1 bi4 wang3 guan1 deng1", "关闭网关灯"),
    ("da3 kai1 wen2 xiang1", "打开蚊香"),
    ("guan1 bi4 wen2 xiang1", "关闭蚊香"),
    ("da3 kai1 wo4 shi4 deng1", "打开卧室灯"),
    ("guan1 bi4 wo4 shi4 deng1", "关闭卧室灯"),
    ("da3 kai1 suo3 you3 deng1", "打开所有灯"),
    ("guan1 bi4 suo3 you3 deng1", "关闭所有灯"),
    ("kai1 qi3 yin3 si1", "开启隐私"),
    ("guan1 bi4 yin3 si1", "关闭隐私"),
    ("da3 kai1 bu3 guang1 deng1", "打开补光灯"),
    ("guan1 bi4 bu3 guang1 deng1", "关闭补光灯"),
    ("hui2 jia1 mo2 shi4", "回家模式"),
    ("li2 jia1 mo2 shi4", "离家模式"),
    ("guan1 ying3 mo2 shi4", "观影模式"),
    ("shui4 mian2 mo2 shi4", "睡眠模式"),
]

DEFAULT_WAKE_WORDS: list[tuple[str, str]] = [
    ("ni3 hao3 song1 guo3", "你好松果"),
    ("xiao3 guo3 xiao3 guo3", "小果小果"),
]


def _parse_keyword_pairs(raw: Any, default: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not isinstance(raw, list) or not raw:
        return list(default)
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("pinyin") and item.get("text"):
            pairs.append((str(item["pinyin"]).strip(), str(item["text"]).strip()))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.append((str(item[0]).strip(), str(item[1]).strip()))
    return pairs or list(default)


def _maix_speech_importable() -> bool:
    global _SPEECH_IMPORTABLE_CACHE
    if _SPEECH_IMPORTABLE_CACHE is not None:
        return _SPEECH_IMPORTABLE_CACHE
    try:
        from maix import nn  # type: ignore

        _SPEECH_IMPORTABLE_CACHE = hasattr(nn, "Speech")
    except Exception:
        _SPEECH_IMPORTABLE_CACHE = False
    return _SPEECH_IMPORTABLE_CACHE


def parse_worker_line(line: str) -> dict[str, Any] | None:
    """Parse one stdout line from kws_worker.py, ignoring MaixPy C++ log chatter."""
    idx = line.find(KWS_JSON_SENTINEL)
    if idx < 0:
        return None
    raw = line[idx + len(KWS_JSON_SENTINEL) :].strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def parse_worker_events(output: str) -> list[dict[str, Any]]:
    """Extract all valid PINEA_KWS_JSON event objects from worker stdout."""
    events: list[dict[str, Any]] = []
    for line in (output or "").splitlines():
        ev = parse_worker_line(line)
        if ev is not None:
            events.append(ev)
    return events


def _unlink_quiet(path: str | None) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


class OfflineCommandASR:
    """Runs finite-vocabulary Mandarin command recognition via isolated NPU worker."""

    def __init__(
        self,
        cfg: dict[str, Any],
        runner: Callable[[bytes, list[str], float], list[float]] | None = None,
    ) -> None:
        v_cfg = cfg.get("voice", {})
        self.model_path = str(v_cfg.get("offline_model", DEFAULT_OFFLINE_MODEL)).strip()
        self.threshold = float(v_cfg.get("offline_threshold", 0.30))
        self.commands = _parse_keyword_pairs(v_cfg.get("offline_commands"), DEFAULT_OFFLINE_COMMANDS)
        self._runner = runner
        self.last_match: tuple[str, float] | None = None
        self.last_latency_ms: float = 0.0

    @property
    def available(self) -> bool:
        if self._runner is not None:
            return True
        return bool(
            self.model_path
            and os.path.isfile(self.model_path)
            and WORKER_SCRIPT.is_file()
            and _maix_speech_importable()
        )

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        """Match recorded 16kHz mono PCM against registered smart-home commands."""
        if not pcm_bytes or len(pcm_bytes) < 6400:
            self.last_match = None
            return ""
        if not self.available:
            self.last_match = None
            return ""

        t0 = time.monotonic()
        # Pad 0.4s trailing silence so the 2.048s CTC window flushes the final syllable
        pad_bytes = b"\x00" * (int(sample_rate * 0.4) * 2)
        padded_pcm = pcm_bytes + pad_bytes
        kw_tbl = [py for py, _ in self.commands]

        if self._runner is not None:
            probs = list(self._runner(padded_pcm, kw_tbl, self.threshold))
        else:
            probs = self._run_maix_wav(padded_pcm, sample_rate, kw_tbl)

        self.last_latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        if not probs:
            self.last_match = None
            return ""

        best_idx = max(range(min(len(probs), len(self.commands))), key=lambda i: float(probs[i]))
        best_prob = float(probs[best_idx])
        best_text = self.commands[best_idx][1]
        if best_prob >= self.threshold:
            self.last_match = (best_text, best_prob)
            return best_text

        self.last_match = None
        return ""

    def _run_maix_wav(self, pcm_bytes: bytes, sample_rate: int, kw_tbl: list[str]) -> list[float]:
        wav_bytes = pcm_bytes_to_wav_bytes(pcm_bytes, sample_rate=sample_rate)
        wfd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="pinea_asr_")
        os.close(wfd)
        cfd, cfg_path = tempfile.mkstemp(suffix=".json", prefix="pinea_asr_cfg_")
        os.close(cfd)

        try:
            with open(wav_path, "wb") as wf:
                wf.write(wav_bytes)
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump(
                    {
                        "model_path": self.model_path,
                        "wav_path": wav_path,
                        "kw_tbl": kw_tbl,
                        "threshold": self.threshold,
                        "max_frames": 40,
                    },
                    cf,
                    ensure_ascii=False,
                )

            proc = subprocess.run(
                [sys.executable, "-u", str(WORKER_SCRIPT), "asr", cfg_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10.0,
            )
            events = parse_worker_events(proc.stdout)
            if not events:
                raise RuntimeError(f"kws_worker asr emitted no JSON output (rc={proc.returncode})")
            res = events[-1]
            if not res.get("ok"):
                raise RuntimeError(res.get("error") or f"kws_worker asr failed (rc={proc.returncode})")
            return [float(x) for x in res.get("probs", [])]
        finally:
            _unlink_quiet(wav_path)
            _unlink_quiet(cfg_path)


class WakeWordListener:
    """Always-on low-footprint NPU wake-word listener without GIL blocking."""

    def __init__(
        self,
        cfg: dict[str, Any],
        on_wake: Callable[[str, float], None],
        engine_factory: Callable[[str, list[str], list[float], Callable[[list[float], int], None]], Any] | None = None,
        worker_cmd: list[str] | None = None,
    ) -> None:
        v_cfg = cfg.get("voice", {})
        w_cfg = v_cfg.get("wake_word", {})
        self.enabled = bool(w_cfg.get("enabled", False))
        self.model_path = str(v_cfg.get("offline_model", DEFAULT_OFFLINE_MODEL)).strip()
        self.threshold = float(w_cfg.get("threshold", 0.35))
        self.cooldown_s = float(w_cfg.get("cooldown_s", 3.0))
        self.mic_dig_gain = int(v_cfg.get("mic_dig_gain", 0) or 0)
        self.keywords = _parse_keyword_pairs(w_cfg.get("keywords"), DEFAULT_WAKE_WORDS)
        self.on_wake = on_wake
        self._engine_factory = engine_factory
        self._worker_cmd = worker_cmd

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._mic_released = threading.Event()
        self._mic_released.set()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._last_wake_ts = -self.cooldown_s - 1.0

    @property
    def available(self) -> bool:
        if self._engine_factory is not None or self._worker_cmd is not None:
            return True
        return bool(
            self.model_path
            and os.path.isfile(self.model_path)
            and WORKER_SCRIPT.is_file()
            and _maix_speech_importable()
        )

    def start(self) -> bool:
        with self._lock:
            if not self.enabled or not self.available:
                return False
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._pause_event.clear()
            target = (
                self._mock_worker_loop
                if self._engine_factory is not None
                else self._subprocess_worker_loop
            )
            self._thread = threading.Thread(
                target=target,
                name="pinea-wake-kws",
                daemon=True,
            )
            self._thread.start()
            logger.info("WakeWordListener started (%d keywords)", len(self.keywords))
            return True

    def _terminate_active_proc(self) -> None:
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def _kill_active_proc(self) -> None:
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

    def stop(self, timeout_s: float = 2.5) -> None:
        self._stop_event.set()
        self._pause_event.set()
        self._terminate_active_proc()
        if not self._mic_released.wait(timeout=max(0.5, timeout_s - 0.5)):
            self._kill_active_proc()
            self._mic_released.wait(timeout=0.5)
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)

    def pause(self, wait_timeout_s: float = 2.5) -> bool:
        """Pause KWS subprocess and wait until ALSA capture hardware is released."""
        self._pause_event.set()
        self._terminate_active_proc()
        wait_slice = max(0.2, wait_timeout_s - 0.3)
        ok = self._mic_released.wait(timeout=wait_slice)
        if not ok:
            self._kill_active_proc()
            ok = self._mic_released.wait(timeout=0.5)
        return ok

    def resume(self) -> None:
        if not self._stop_event.is_set():
            self._pause_event.clear()

    def _dispatch_wake(self, word: str, score: float) -> None:
        now = time.monotonic()
        if (now - self._last_wake_ts) < self.cooldown_s:
            return
        self._last_wake_ts = now
        self._pause_event.set()
        logger.info("Wake word detected: %s (score=%.3f)", word, score)
        threading.Thread(
            target=self.on_wake,
            args=(word, score),
            name="pinea-wake-dispatch",
            daemon=True,
        ).start()

    def _mock_worker_loop(self) -> None:
        kw_tbl = [py for py, _ in self.keywords]
        gates = [self.threshold] * len(kw_tbl)
        factory = self._engine_factory
        assert factory is not None

        def _on_probs(probs: list[float], _cnt: int) -> None:
            if self._stop_event.is_set() or self._pause_event.is_set() or not probs:
                return
            best_idx = max(range(min(len(probs), len(self.keywords))), key=lambda i: float(probs[i]))
            score = float(probs[best_idx])
            if score >= self.threshold:
                self._dispatch_wake(self.keywords[best_idx][1], score)

        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                self._mic_released.set()
                self._stop_event.wait(0.05)
                continue

            self._mic_released.clear()
            engine = None
            try:
                engine = factory(self.model_path, kw_tbl, gates, _on_probs)
                while not self._stop_event.is_set() and not self._pause_event.is_set():
                    n = int(engine.run_step())
                    if n <= 0:
                        time.sleep(0.02)
            except Exception as exc:
                logger.warning("WakeWordListener mock error: %s", exc)
                self._stop_event.wait(0.5)
            finally:
                if engine is not None:
                    try:
                        engine.close()
                    except Exception:
                        pass
                self._mic_released.set()

    def _subprocess_worker_loop(self) -> None:
        kw_tbl = [py for py, _ in self.keywords]
        texts = [txt for _, txt in self.keywords]
        cfd, cfg_path = tempfile.mkstemp(suffix=".json", prefix="pinea_wake_cfg_")
        os.close(cfd)
        try:
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump(
                    {
                        "model_path": self.model_path,
                        "kw_tbl": kw_tbl,
                        "texts": texts,
                        "threshold": self.threshold,
                        "mic_dig_gain": self.mic_dig_gain,
                    },
                    cf,
                    ensure_ascii=False,
                )

            cmd = (
                list(self._worker_cmd)
                if self._worker_cmd is not None
                else [sys.executable, "-u", str(WORKER_SCRIPT), "wake", cfg_path]
            )

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self._mic_released.set()
                    self._stop_event.wait(0.05)
                    continue

                self._mic_released.clear()
                proc: subprocess.Popen[str] | None = None
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    with self._proc_lock:
                        self._active_proc = proc

                    if proc.stdout is not None:
                        for raw_line in proc.stdout:
                            ev = parse_worker_line(raw_line)
                            if ev is None:
                                continue
                            etype = ev.get("event")
                            if etype == "ready":
                                logger.info("WakeWordListener subprocess ready")
                            elif etype == "wake":
                                try:
                                    proc.wait(timeout=2.0)
                                except Exception:
                                    pass
                                word = str(ev.get("word", ""))
                                score = float(ev.get("score", 0.0))
                                if not self._stop_event.is_set() and not self._pause_event.is_set():
                                    self._dispatch_wake(word, score)
                                break
                            elif etype == "error":
                                logger.warning("Wake worker error: %s", ev.get("error"))
                                break
                except Exception as exc:
                    logger.warning("WakeWordListener subprocess error: %s", exc)
                    self._stop_event.wait(0.5)
                finally:
                    with self._proc_lock:
                        if self._active_proc is proc:
                            self._active_proc = None
                    if proc is not None and proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=1.5)
                        except Exception:
                            try:
                                proc.kill()
                                proc.wait(timeout=0.5)
                            except Exception:
                                pass
                    if proc is not None and proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except Exception:
                            pass
                    self._mic_released.set()
                    if not self._stop_event.is_set() and not self._pause_event.is_set():
                        # Brief backoff before respawning if child exited unexpectedly
                        self._stop_event.wait(0.2)
        finally:
            _unlink_quiet(cfg_path)
