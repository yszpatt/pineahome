#!/usr/bin/env python3
"""Batch-generate canonical PCM16 static guard-mode prompt WAVs via VoxCPM2.

Usage:
  ./scripts/gen_prompt_wavs.py --dry-run
  ./scripts/gen_prompt_wavs.py --remote-host root@192.168.9.32 --sample-rate 48000 --force
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config import load_config
from core.o5_protocol import resample_pcm16
from voice.audio_mgr import compute_rms_db
from voice.voxcpm_client import VoxCPMClient, build_wav_bytes, parse_wav_bytes

PROMPT_SPECS: tuple[tuple[str, str], ...] = (
    ("welcome_home", "欢迎回家"),
    ("auto_leave", "已进入离家守护模式"),
    ("auto_leave_warning", "客厅无人，即将进入离家守护模式"),
    ("mode_guard_on", "已开启守护模式"),
    ("mode_guard_off", "已关闭守护模式"),
    ("pet_on_sofa", "检测到宠物上沙发，请注意哦"),
    ("leave_audit", "离家巡检发现有设备未关闭，请留意"),
    ("fall_guard", "注意，检测到可能跌倒，请问您还好吗"),
)

_REMOTE_SCRIPT = r"""
import base64, json, sys, time
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"redirect refused ({code})")

app_dir = None
for cand in (
    Path("/maixapp/modelbest/current/apps/map_voxcpm_cam2"),
    Path("/maixapp/modelbest/current/apps/map_omni_cam2"),
    Path("/maixapp/modelbest/current/apps/map_vision_cam2"),
):
    if (cand / "map_demos" / "config.py").is_file():
        app_dir = cand
        break
if app_dir is None:
    print(json.dumps({"ok": False, "error": "map_demos not found"}, ensure_ascii=False))
    sys.exit(1)

sys.path.insert(0, str(app_dir))
from map_demos import config as md_cfg, devsig

if not md_cfg.has_credentials():
    print(json.dumps({"ok": False, "error": "board credentials unavailable"}, ensure_ascii=False))
    sys.exit(1)

creds = md_cfg.credentials()
if not creds.api_key or creds.signer is None:
    print(json.dumps({"ok": False, "error": "incomplete board credentials"}, ensure_ascii=False))
    sys.exit(1)

items = json.loads(sys.stdin.read())
timeout_s = float(sys.argv[1])
url = "https://api.modelbest.cn/v1/audio/speech"
opener = build_opener(_NoRedirect)

for item in items:
    pid = str(item["id"])
    text = str(item["text"])
    t0 = time.monotonic()
    first_ms = 0.0
    chunks = bytearray()
    completed = False
    try:
        payload = {"model": "VoxCPM2", "input": text, "response_format": "wav"}
        signed = devsig.build(creds.signer, "POST", url, payload=payload, api_key=creds.api_key)
        headers = dict(signed.headers)
        headers["Accept"] = "text/event-stream"
        headers["Connection"] = "close"
        req = Request(signed.url, data=signed.body, method="POST", headers=headers)
        with opener.open(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    if data_str == "[DONE]":
                        completed = True
                        break
                    continue
                ev = json.loads(data_str)
                etype = ev.get("type")
                if etype == "speech.audio.done":
                    completed = True
                    break
                if etype == "speech.audio.delta":
                    b64 = ev.get("audio") or ev.get("delta") or ""
                    piece = base64.b64decode(b64, validate=True)
                    if not chunks and piece:
                        first_ms = round((time.monotonic() - t0) * 1000.0, 1)
                    chunks.extend(piece)
                    if len(chunks) > 8 * 1024 * 1024:
                        raise RuntimeError("audio too large")
                elif etype == "error":
                    raise RuntimeError("server returned error event")
        if not completed or len(chunks) < 12:
            raise RuntimeError("incomplete SSE stream")
        print(json.dumps({
            "ok": True,
            "id": pid,
            "wav_b64": base64.b64encode(bytes(chunks)).decode("ascii"),
            "first_chunk_ms": first_ms,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }, ensure_ascii=False), flush=True)
    except Exception as exc:
        import re as _re
        msg = str(exc)
        msg = _re.sub(r'(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer ***', msg)
        msg = _re.sub(r'\bsk-[A-Za-z0-9._-]{4,}', 'sk-***', msg)
        msg = _re.sub(r'(?i)\b(Signature(?:-Input)?\s*[=:]\s*)[^\s,;]+', r'\1***', msg)
        print(json.dumps({
            "ok": False,
            "id": pid,
            "error": type(exc).__name__ + ": " + msg[:120],
        }, ensure_ascii=False), flush=True)
"""


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o644)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _has_streaming_size(wav_bytes: bytes) -> bool:
    if len(wav_bytes) < 44:
        return True
    riff_size = struct.unpack_from("<I", wav_bytes, 4)[0]
    data_size = struct.unpack_from("<I", wav_bytes, 40)[0]
    return riff_size == 0xFFFFFFFF or data_size == 0xFFFFFFFF


def _process_and_save(
    pid: str,
    raw_wav: bytes,
    out_path: Path,
    target_rate: int,
    first_chunk_ms: float,
    latency_ms: float,
) -> dict[str, object]:
    pcm, sr, ch, sw = parse_wav_bytes(raw_wav)
    if target_rate > 0 and target_rate != sr and ch == 1 and sw == 2:
        pcm = resample_pcm16(pcm, sr, target_rate)
        sr = target_rate
    clean_wav = build_wav_bytes(pcm, sample_rate=sr, channels=ch, sampwidth=sw)
    if _has_streaming_size(clean_wav):
        raise ValueError("canonical WAV still contains 0xFFFFFFFF header")
    duration_s = len(pcm) / float(max(1, sr * ch * sw))
    rms_db = compute_rms_db(pcm)
    if duration_s < 0.2 or duration_s > 12.0:
        raise ValueError(f"unexpected duration {duration_s:.2f}s")
    if rms_db <= -50.0:
        raise ValueError(f"audio appears silent ({rms_db:.1f} dBFS)")
    _atomic_write(out_path, clean_wav)
    return {
        "id": pid,
        "bytes": len(clean_wav),
        "sample_rate": sr,
        "duration_s": round(duration_s, 2),
        "rms_db": round(rms_db, 1),
        "first_chunk_ms": first_chunk_ms,
        "latency_ms": latency_ms,
        "path": str(out_path),
    }


def _select_specs(only_csv: str) -> list[tuple[str, str]]:
    if not only_csv.strip():
        return list(PROMPT_SPECS)
    wanted = {x.strip() for x in only_csv.split(",") if x.strip()}
    selected = [(pid, txt) for pid, txt in PROMPT_SPECS if pid in wanted]
    missing = wanted - {pid for pid, _ in selected}
    if missing:
        raise SystemExit(f"Unknown prompt id(s): {', '.join(sorted(missing))}")
    return selected


def _generate_remote(
    host: str,
    specs: list[tuple[str, str]],
    out_dir: Path,
    target_rate: int,
    timeout_s: float,
) -> tuple[list[dict[str, object]], list[str]]:
    target = host if "@" in host else f"root@{host}"
    payload = json.dumps([{"id": pid, "text": txt} for pid, txt in specs], ensure_ascii=False)
    remote_cmd = f"python3 -c {shlex.quote(_REMOTE_SCRIPT)} {shlex.quote(str(timeout_s))}"
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        target,
        remote_cmd,
    ]
    res = subprocess.run(
        cmd,
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        err = (res.stderr or "").strip().splitlines()
        msg = err[-1][:160] if err else f"ssh exited {res.returncode}"
        return [], [f"remote execution failed: {msg}"]

    results: list[dict[str, object]] = []
    errors: list[str] = []
    seen: set[str] = set()
    for line in (res.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        pid = str(obj.get("id") or "")
        if not obj.get("ok"):
            errors.append(f"{pid or 'remote'}: {obj.get('error') or 'failed'}")
            continue
        seen.add(pid)
        try:
            raw_wav = base64.b64decode(obj["wav_b64"], validate=True)
            info = _process_and_save(
                pid,
                raw_wav,
                out_dir / f"{pid}.wav",
                target_rate=target_rate,
                first_chunk_ms=float(obj.get("first_chunk_ms") or 0.0),
                latency_ms=float(obj.get("latency_ms") or 0.0),
            )
            results.append(info)
        except Exception as exc:
            errors.append(f"{pid}: {exc}")
    for pid, _ in specs:
        if pid not in seen and not any(e.startswith(f"{pid}:") for e in errors):
            errors.append(f"{pid}: no response returned")
    return results, errors


def _generate_local(
    specs: list[tuple[str, str]],
    out_dir: Path,
    target_rate: int,
    timeout_s: float,
) -> tuple[list[dict[str, object]], list[str]]:
    cfg = load_config(APP_ROOT, include_local=False)
    client = VoxCPMClient(cfg, timeout_s=timeout_s)
    if not client.configured:
        return [], [
            "VoxCPM2 credentials unavailable locally; set PINEA_VLM_API_KEY or use --remote-host root@192.168.9.32"
        ]
    results: list[dict[str, object]] = []
    errors: list[str] = []
    for pid, text in specs:
        try:
            synth = client.synthesize(
                text,
                timeout_s=timeout_s,
                target_sample_rate=target_rate if target_rate > 0 else None,
            )
            info = _process_and_save(
                pid,
                synth.wav_bytes,
                out_dir / f"{pid}.wav",
                target_rate=target_rate,
                first_chunk_ms=synth.first_chunk_ms,
                latency_ms=synth.latency_ms,
            )
            results.append(info)
        except Exception as exc:
            errors.append(f"{pid}: {exc}")
    return results, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate guard-mode static prompt WAVs using VoxCPM2")
    parser.add_argument("--dry-run", action="store_true", help="Print planned prompt list without calling API")
    parser.add_argument("--output-dir", default="assets/audio", help="Output directory (default: assets/audio)")
    parser.add_argument("--sample-rate", type=int, default=48000, help="Target sample rate (0 keeps native)")
    parser.add_argument("--only", default="", help="Comma-separated prompt IDs to generate")
    parser.add_argument("--force", action="store_true", help="Overwrite existing WAV files")
    parser.add_argument("--timeout", type=float, default=25.0, help="Per-prompt request timeout in seconds")
    parser.add_argument("--remote-host", default="", help="Optional MaixCAM2 SSH host to sign via on-board devsig")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = APP_ROOT / out_dir

    selected = _select_specs(args.only)
    if not args.force and not args.dry_run:
        pending = [(pid, txt) for pid, txt in selected if not (out_dir / f"{pid}.wav").is_file()]
    else:
        pending = selected

    if args.dry_run:
        print(f"[gen_prompt_wavs] dry-run output_dir={out_dir} sample_rate={args.sample_rate}")
        for pid, text in pending:
            print(f"  - {pid}.wav : {text}")
        return 0

    if not pending:
        print(f"[gen_prompt_wavs] all {len(selected)} WAV files already exist in {out_dir} (use --force to regenerate)")
        return 0

    if args.remote_host:
        results, errors = _generate_remote(
            args.remote_host, pending, out_dir, args.sample_rate, args.timeout
        )
    else:
        results, errors = _generate_local(pending, out_dir, args.sample_rate, args.timeout)

    total_bytes = 0
    if results:
        print(f"{'FILE':<24} {'RATE':>7} {'DUR':>6} {'RMS':>8} {'FIRST':>8} {'TOTAL':>8} {'BYTES':>9}")
        print("-" * 78)
        for info in results:
            b = int(info["bytes"])
            total_bytes += b
            print(
                f"{str(info['id']) + '.wav':<24} "
                f"{info['sample_rate']:>6}Hz "
                f"{info['duration_s']:>5.2f}s "
                f"{info['rms_db']:>6.1f}dB "
                f"{info['first_chunk_ms']:>6.1f}ms "
                f"{info['latency_ms']:>6.1f}ms "
                f"{b:>9}"
            )
        print("-" * 78)
        print(f"Generated {len(results)} files, total {total_bytes / 1024.0:.1f} KiB ({total_bytes / (1024.0 * 1024.0):.2f} MiB)")

    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
