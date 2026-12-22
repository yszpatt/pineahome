#!/usr/bin/env python3
"""Batch-generate canonical PCM16 static guard-mode prompt WAVs via VoxCPM2.

Usage:
  ./scripts/gen_prompt_wavs.py --dry-run
  ./scripts/gen_prompt_wavs.py --remote-host root@192.168.9.32 --sample-rate 48000 --force
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import math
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
from voice.voice_ref import DEFAULT_VOICE_REF, build_voxcpm_ref_audio_uri, load_reference_wav_bytes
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
import base64, http.client, json, re, socket, ssl, sys, time
from pathlib import Path
from urllib.parse import urlsplit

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

raw_in = json.loads(sys.stdin.read())
if isinstance(raw_in, dict):
    items = list(raw_in.get("items") or [])
    ref_audio_uri = str(raw_in.get("ref_audio") or "").strip()
else:
    items = list(raw_in)
    ref_audio_uri = ""

timeout_s = float(sys.argv[1])
url = "https://api.modelbest.cn/v1/audio/speech"
parts = urlsplit(url)
host = parts.hostname or "api.modelbest.cn"
port = parts.port or 443
target = parts.path or "/v1/audio/speech"

def _close_sock(s):
    if s is None:
        return
    try:
        s.close()
    except OSError:
        pass

def _open_https_ipv4(timeout_sec):
    conn = http.client.HTTPSConnection(host, port, timeout=timeout_sec)
    sock = None
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
        if infos:
            sock = socket.create_connection(infos[0][4], timeout=timeout_sec)
            conn.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            sock = None
    except TimeoutError:
        _close_sock(sock)
        _close_sock(getattr(conn, "sock", None))
        conn.sock = None
        raise
    except OSError:
        _close_sock(sock)
        _close_sock(getattr(conn, "sock", None))
        conn.sock = None
    except BaseException:
        _close_sock(sock)
        _close_sock(getattr(conn, "sock", None))
        conn.sock = None
        raise
    return conn

def _redact(exc):
    msg = str(exc)
    msg = re.sub(r'(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer ***', msg)
    msg = re.sub(r'\bsk-[A-Za-z0-9._-]{4,}', 'sk-***', msg)
    msg = re.sub(r'(?i)\b(Signature(?:-Input)?\s*[=:]\s*)[^\s,;]+', r'\1***', msg)
    return msg[:160]

for item in items:
    pid = str(item["id"])
    text = str(item["text"])
    last_exc = None
    for attempt in range(2):
        t0 = time.monotonic()
        first_ms = 0.0
        chunks = bytearray()
        completed = False
        conn = None
        try:
            payload = {"model": "VoxCPM2", "input": text, "response_format": "wav"}
            if ref_audio_uri:
                payload["ref_audio"] = ref_audio_uri
            signed = devsig.build(creds.signer, "POST", url, payload=payload, api_key=creds.api_key)
            headers = dict(signed.headers)
            headers["Accept"] = "text/event-stream"
            headers["Connection"] = "close"
            conn = _open_https_ipv4(timeout_s)
            conn.request("POST", target, body=signed.body, headers=headers)
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                raise RuntimeError(f"redirect refused ({resp.status})")
            if resp.status >= 400:
                err_txt = resp.read(512).decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status}: {err_txt[:120]}")
            while True:
                raw = resp.readline(2 * 1024 * 1024 + 1)
                if not raw:
                    break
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
            last_exc = None
            break
        except TimeoutError as exc:
            last_exc = exc
            break
        except (ConnectionError, OSError) as exc:
            last_exc = exc
            if attempt == 0:
                continue
        except Exception as exc:
            last_exc = exc
            break
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    if last_exc is not None:
        print(json.dumps({
            "ok": False,
            "id": pid,
            "error": type(last_exc).__name__ + ": " + _redact(last_exc),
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


def normalize_prompt_pcm16(
    pcm: bytes,
    sample_rate: int,
    *,
    target_rms_db: float = -18.0,
    max_peak_db: float = -2.0,
) -> tuple[bytes, float, float]:
    """Trim dead outer silence, normalize active speech RMS, and cap peak safely."""
    count = len(pcm) // 2
    if count <= 0:
        return b"", -60.0, 0.0
    sr = max(1, int(sample_rate))
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])

    # Trim outer silence below -48 dBFS in 20ms windows while keeping 60ms margin.
    win = max(1, int(sr * 0.02))
    margin = win * 3
    silence_lin = 10.0 ** (-48.0 / 20.0)
    active_gate_lin = 10.0 ** (-45.0 / 20.0)

    first_active = None
    last_active = None
    active_sq_sum = 0.0
    active_n = 0
    for off in range(0, count, win):
        seg = samples[off : min(count, off + win)]
        seg_sq = sum((s / 32768.0) ** 2 for s in seg)
        seg_rms = math.sqrt(seg_sq / float(len(seg)))
        if seg_rms >= silence_lin:
            if first_active is None:
                first_active = off
            last_active = min(count, off + len(seg))
        if seg_rms >= active_gate_lin:
            active_sq_sum += seg_sq
            active_n += len(seg)

    if first_active is not None and last_active is not None:
        lo = max(0, first_active - margin)
        hi = min(count, last_active + margin)
        trimmed = samples[lo:hi]
    else:
        trimmed = samples

    if not trimmed:
        return b"", -60.0, 0.0

    peak_lin = max(abs(s) for s in trimmed) / 32768.0
    if active_n > 0:
        active_rms = math.sqrt(max(active_sq_sum / float(active_n), 1e-12))
    else:
        active_rms = math.sqrt(
            max(sum((s / 32768.0) ** 2 for s in trimmed) / float(len(trimmed)), 1e-12)
        )
    active_rms_db = 20.0 * math.log10(max(active_rms, 1e-12))
    gain = 10.0 ** ((float(target_rms_db) - active_rms_db) / 20.0)
    max_peak_lin = 10.0 ** (float(max_peak_db) / 20.0)
    if peak_lin > 0.0:
        gain = min(gain, max_peak_lin / peak_lin)

    fade_n = max(1, min(len(trimmed) // 8, int(sr * 0.01)))
    out = array.array("h")
    total_n = len(trimmed)
    for i, s in enumerate(trimmed):
        env = 1.0
        if i < fade_n:
            env = i / float(fade_n)
        elif i >= total_n - fade_n:
            env = (total_n - 1 - i) / float(fade_n)
        val = int(round(s * gain * env))
        if val > 32767:
            val = 32767
        elif val < -32768:
            val = -32768
        out.append(val)
    if struct.pack("<h", 1) != b"\x01\x00":
        out.byteswap()
    norm_pcm = out.tobytes()
    final_rms_db = compute_rms_db(norm_pcm)
    final_peak_lin = max(abs(x) for x in out) / 32768.0 if out else 0.0
    return norm_pcm, final_rms_db, final_peak_lin


def _process_and_save(
    pid: str,
    raw_wav: bytes,
    out_path: Path,
    target_rate: int,
    first_chunk_ms: float,
    latency_ms: float,
    *,
    target_rms_db: float = -18.0,
    max_peak_db: float = -2.0,
) -> dict[str, object]:
    pcm, sr, ch, sw = parse_wav_bytes(raw_wav)
    if target_rate > 0 and target_rate != sr and ch == 1 and sw == 2:
        pcm = resample_pcm16(pcm, sr, target_rate)
        sr = target_rate
    peak_lin = 0.0
    if ch == 1 and sw == 2:
        pcm, rms_db, peak_lin = normalize_prompt_pcm16(
            pcm, sr, target_rms_db=target_rms_db, max_peak_db=max_peak_db
        )
    else:
        rms_db = compute_rms_db(pcm)
    clean_wav = build_wav_bytes(pcm, sample_rate=sr, channels=ch, sampwidth=sw)
    if _has_streaming_size(clean_wav):
        raise ValueError("canonical WAV still contains 0xFFFFFFFF header")
    duration_s = len(pcm) / float(max(1, sr * ch * sw))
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
        "peak": round(peak_lin, 3),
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
    *,
    ref_wav_bytes: bytes | None = None,
    target_rms_db: float = -18.0,
    max_peak_db: float = -2.0,
) -> tuple[list[dict[str, object]], list[str]]:
    target = host if "@" in host else f"root@{host}"
    ref_uri = build_voxcpm_ref_audio_uri(ref_wav_bytes) or ""
    payload = json.dumps(
        {
            "ref_audio": ref_uri,
            "items": [{"id": pid, "text": txt} for pid, txt in specs],
        },
        ensure_ascii=False,
    )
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
                target_rms_db=target_rms_db,
                max_peak_db=max_peak_db,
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
    *,
    ref_wav_bytes: bytes | None = None,
    target_rms_db: float = -18.0,
    max_peak_db: float = -2.0,
) -> tuple[list[dict[str, object]], list[str]]:
    cfg = load_config(APP_ROOT, include_local=False)
    client = VoxCPMClient(cfg, timeout_s=timeout_s, base_dir=APP_ROOT)
    if not client.configured:
        return [], [
            "VoxCPM2 credentials unavailable locally; set PINEA_VLM_API_KEY or use --remote-host root@192.168.9.32"
        ]
    results: list[dict[str, object]] = []
    errors: list[str] = []
    ref_arg: bytes = ref_wav_bytes if ref_wav_bytes is not None else b""
    for pid, text in specs:
        try:
            synth = client.synthesize(
                text,
                reference_wav=ref_arg,
                use_default_ref=False,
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
                target_rms_db=target_rms_db,
                max_peak_db=max_peak_db,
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
    parser.add_argument(
        "--ref-audio",
        default=DEFAULT_VOICE_REF,
        help="Fixed reference voice WAV (builtin:<name>.wav, path, or 'none' to disable)",
    )
    parser.add_argument("--target-rms-db", type=float, default=-18.0, help="Target active-speech RMS in dBFS")
    parser.add_argument("--max-peak-db", type=float, default=-2.0, help="Maximum safe peak ceiling in dBFS")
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

    ref_spec = str(args.ref_audio or "").strip()
    ref_wav_bytes: bytes | None = None
    if ref_spec.lower() not in ("", "none", "off", "disabled", "null"):
        ref_wav_bytes = load_reference_wav_bytes(ref_spec, base_dir=APP_ROOT)
        if ref_wav_bytes is None and not args.dry_run:
            print(f"[ERROR] Reference audio not found or invalid: {ref_spec}", file=sys.stderr)
            return 1

    if args.dry_run:
        print(
            f"[gen_prompt_wavs] dry-run output_dir={out_dir} sample_rate={args.sample_rate} "
            f"ref_audio={ref_spec or 'none'} ref_bytes={len(ref_wav_bytes) if ref_wav_bytes else 0} "
            f"target_rms_db={args.target_rms_db} max_peak_db={args.max_peak_db}"
        )
        for pid, text in pending:
            print(f"  - {pid}.wav : {text}")
        return 0

    if not pending:
        print(f"[gen_prompt_wavs] all {len(selected)} WAV files already exist in {out_dir} (use --force to regenerate)")
        return 0

    if args.remote_host:
        results, errors = _generate_remote(
            args.remote_host,
            pending,
            out_dir,
            args.sample_rate,
            args.timeout,
            ref_wav_bytes=ref_wav_bytes,
            target_rms_db=args.target_rms_db,
            max_peak_db=args.max_peak_db,
        )
    else:
        results, errors = _generate_local(
            pending,
            out_dir,
            args.sample_rate,
            args.timeout,
            ref_wav_bytes=ref_wav_bytes,
            target_rms_db=args.target_rms_db,
            max_peak_db=args.max_peak_db,
        )

    total_bytes = 0
    if results:
        print(f"{'FILE':<24} {'RATE':>7} {'DUR':>6} {'RMS':>8} {'PEAK':>6} {'FIRST':>8} {'TOTAL':>8} {'BYTES':>9}")
        print("-" * 86)
        for info in results:
            b = int(info["bytes"])
            total_bytes += b
            print(
                f"{str(info['id']) + '.wav':<24} "
                f"{info['sample_rate']:>6}Hz "
                f"{info['duration_s']:>5.2f}s "
                f"{info['rms_db']:>6.1f}dB "
                f"{float(info['peak']):>6.3f} "
                f"{info['first_chunk_ms']:>6.1f}ms "
                f"{info['latency_ms']:>6.1f}ms "
                f"{b:>9}"
            )
        print("-" * 86)
        print(f"Generated {len(results)} files, total {total_bytes / 1024.0:.1f} KiB ({total_bytes / (1024.0 * 1024.0):.2f} MiB)")

    if errors:
        for err in errors:
            print(f"[ERROR] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
