#!/usr/bin/env python3
"""Isolated child subprocess runner for maix.nn.Speech (KWS wake & offline ASR).

Running nn.Speech in a separate process prevents its C++ binding from holding
the main process Python GIL and blocking UI, touch, or HA WebSocket threads.
"""

from __future__ import annotations

import ctypes
import json
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

SENTINEL = "PINEA_KWS_JSON:"


def _emit(payload: dict[str, Any]) -> None:
    print(f"{SENTINEL}{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _run_asr(cfg: dict[str, Any]) -> int:
    from maix import nn  # type: ignore

    model_path = str(cfg["model_path"])
    wav_path = str(cfg["wav_path"])
    kw_tbl = list(cfg["kw_tbl"])
    threshold = float(cfg.get("threshold", 0.30))
    max_frames = int(cfg.get("max_frames", 40))

    max_probs = [0.0] * len(kw_tbl)

    def _on_kws(probs: list[float], _cnt: int) -> None:
        for i in range(min(len(probs), len(max_probs))):
            val = float(probs[i])
            if val > max_probs[i]:
                max_probs[i] = val

    sp = None
    try:
        sp = nn.Speech(model_path)
        err = sp.init(nn.SpeechDevice.DEVICE_WAV, wav_path)
        if str(err) != "Err.ERR_NONE":
            _emit({"ok": False, "error": f"init(DEVICE_WAV) failed: {err}"})
            return 1

        kerr = sp.kws(kw_tbl, [threshold] * len(kw_tbl), _on_kws, True)
        if str(kerr) != "Err.ERR_NONE":
            _emit({"ok": False, "error": f"kws init failed: {kerr}"})
            return 1

        for _ in range(max_frames):
            frames = int(sp.run(1))
            if frames <= 0:
                break
        _emit({"ok": True, "probs": max_probs})
        return 0
    except Exception as exc:
        _emit({"ok": False, "error": str(exc)})
        return 1
    finally:
        if sp is not None:
            try:
                del sp
            except Exception:
                pass


def _arm_parent_death_signal() -> None:
    """Ask Linux kernel to send SIGTERM to this worker if the parent process dies unexpectedly."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGTERM, 0, 0, 0)
    except Exception:
        pass


def _run_wake(cfg: dict[str, Any]) -> int:
    from maix import nn  # type: ignore

    _arm_parent_death_signal()
    stop_flag = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    model_path = str(cfg["model_path"])
    kw_tbl = list(cfg["kw_tbl"])
    texts = list(cfg["texts"])
    threshold = float(cfg.get("threshold", 0.35))
    mic_dig_gain = int(cfg.get("mic_dig_gain", 0) or 0)
    matched: tuple[str, float] | None = None

    def _on_kws(probs: list[float], _cnt: int) -> None:
        nonlocal matched, stop_flag
        if stop_flag or not probs:
            return
        best_idx = max(range(min(len(probs), len(texts))), key=lambda i: float(probs[i]))
        score = float(probs[best_idx])
        if score >= threshold:
            matched = (texts[best_idx], score)
            stop_flag = True

    sp = None
    try:
        sp = nn.Speech(model_path)
        err = sp.init(nn.SpeechDevice.DEVICE_MIC, "default")
        if str(err) != "Err.ERR_NONE":
            err = sp.init(nn.SpeechDevice.DEVICE_MIC, "")
        if str(err) != "Err.ERR_NONE":
            _emit({"event": "error", "error": f"init(DEVICE_MIC) failed: {err}"})
            return 1

        kerr = sp.kws(kw_tbl, [threshold] * len(kw_tbl), _on_kws, True)
        if str(kerr) != "Err.ERR_NONE":
            _emit({"event": "error", "error": f"kws init failed: {kerr}"})
            return 1

        if mic_dig_gain > 0:
            val = str(max(0, min(120, mic_dig_gain)))
            for ctrl in ("RX LEFT DIG GAIN", "RX RIGHT DIG GAIN"):
                try:
                    subprocess.run(
                        ["amixer", "-q", "sset", ctrl, val],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=1.5,
                        check=False,
                    )
                except Exception:
                    pass

        _emit({"event": "ready"})
        while not stop_flag:
            sp.run(1)
    except Exception as exc:
        _emit({"event": "error", "error": str(exc)})
        return 1
    finally:
        # Release ALSA capture & VNPU BEFORE emitting wake so parent can open Recorder immediately
        if sp is not None:
            try:
                del sp
            except Exception:
                pass

    if matched is not None:
        _emit({"event": "wake", "word": matched[0], "score": matched[1]})
    else:
        _emit({"event": "stopped"})
    return 0


def main() -> int:
    if len(sys.argv) < 3:
        _emit({"ok": False, "error": "Usage: kws_worker.py <asr|wake> <config.json>"})
        return 2
    mode = sys.argv[1].strip().lower()
    cfg_path = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if mode == "asr":
        return _run_asr(cfg)
    if mode == "wake":
        return _run_wake(cfg)
    _emit({"ok": False, "error": f"Unknown mode: {mode}"})
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
