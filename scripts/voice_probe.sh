#!/usr/bin/env bash
# PineaHome 语音链路只读探针（零外放、零 amixer 写入、零密钥回显、零文件落盘）。
set -euo pipefail

TARGET_HOST="${PINEA_HOST:-root@192.168.9.32}"
if [[ "$TARGET_HOST" != *@* ]]; then
  TARGET_HOST="root@$TARGET_HOST"
fi
REMOTE_DIR="${PINEA_REMOTE_DIR:-/maixapp/apps/pinea_home}"
REMOTE_DIR="${REMOTE_DIR%/}"
ASR_URL="${PINEA_ASR_URL:-http://192.168.9.57:9991/v1}"
ASR_URL="${ASR_URL%/}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)
WITH_CLOUD=0

usage() {
  cat <<'EOF'
用法: ./scripts/voice_probe.sh [--with-cloud]
  --with-cloud   经设备 devsig 做只读 GET /v1/models 与 VoxCPM2 内存 SSE 首包探测（零外放、零落盘、零密钥回显）
  -h, --help     显示帮助
环境变量: PINEA_HOST（默认 root@192.168.9.32）、PINEA_REMOTE_DIR（默认 /maixapp/apps/pinea_home）、PINEA_ASR_URL
EOF
}

while (($# > 0)); do
  case "$1" in
    --with-cloud)
      WITH_CLOUD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[voice_probe] 未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATUSES=()
NAMES=()
DETAILS=()
PASS_N=0
WARN_N=0
FAIL_N=0

add_result() {
  local st="$1" name="$2" detail="${3:-}"
  detail="$(printf '%s' "$detail" | tr '\n' ' ' | cut -c1-200)"
  STATUSES+=("$st")
  NAMES+=("$name")
  DETAILS+=("$detail")
  case "$st" in
    PASS) PASS_N=$((PASS_N + 1)) ;;
    WARN) WARN_N=$((WARN_N + 1)) ;;
    FAIL) FAIL_N=$((FAIL_N + 1)) ;;
  esac
}

echo "[voice_probe] SSH=${TARGET_HOST}:${REMOTE_DIR} ASR=${ASR_URL} with_cloud=${WITH_CLOUD}"

# 1. 本地 assets/audio/*.wav 校验
local_wav_out="$(python3 - "${ROOT_DIR}/assets/audio" <<'PY'
import struct, sys
from pathlib import Path

d = Path(sys.argv[1])
if not d.is_dir():
    print("MISSING_DIR")
    raise SystemExit(0)
wavs = sorted(d.glob("*.wav"))
if not wavs:
    print("EMPTY")
    raise SystemExit(0)
total = 0
bad = []
for p in wavs:
    raw = p.read_bytes()
    total += len(raw)
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        bad.append(f"{p.name}:header")
        continue
    riff_sz = struct.unpack_from("<I", raw, 4)[0]
    data_sz = struct.unpack_from("<I", raw, 40)[0]
    if riff_sz == 0xFFFFFFFF or data_sz == 0xFFFFFFFF:
        bad.append(f"{p.name}:0xFFFFFFFF")
if bad:
    print(f"BAD count={len(wavs)} total_kb={total/1024:.1f} bad={','.join(bad)}")
else:
    print(f"OK count={len(wavs)} total_kb={total/1024:.1f}")
PY
)"
if [[ "$local_wav_out" == OK* ]]; then
  add_result PASS "local assets/audio/*.wav" "$local_wav_out"
elif [[ "$local_wav_out" == BAD* ]]; then
  add_result FAIL "local assets/audio/*.wav" "$local_wav_out"
else
  add_result WARN "local assets/audio/*.wav" "$local_wav_out"
fi

# 2. 合并 SSH 只读检查: amixer / /dev/snd 占用 / 工具路径 / 远端音频
ssh_out=""
remote_dir_q="$(printf '%q' "${REMOTE_DIR}")"
if ssh_out="$(ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "bash -s -- ${remote_dir_q}" <<'SH' 2>/dev/null
remote_dir="$1"
echo --AMIXER--
for ctrl in 'DAC MUTE' 'TX LEFT DIG GAIN' 'TX RIGHT DIG GAIN' 'ADC MUTE' 'RX LEFT DIG GAIN' 'RX RIGHT DIG GAIN'; do
  val="$(amixer sget "$ctrl" 2>/dev/null | grep -oE 'Mono:.*' | head -n 1 || echo 'N/A')"
  echo "$ctrl => $val"
done
echo --SND--
python3 - <<'PY_SND'
import os
targets = ["/dev/snd/pcmC0D0c", "/dev/snd/pcmC0D1p"]
found = {t: [] for t in targets}
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    fd_dir = f"/proc/{pid}/fd"
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        continue
    for fd in fds:
        try:
            tgt = os.readlink(f"{fd_dir}/{fd}")
        except OSError:
            continue
        if tgt in found:
            try:
                comm = open(f"/proc/{pid}/comm", "r", encoding="utf-8", errors="replace").read().strip()
            except OSError:
                comm = "?"
            found[tgt].append(f"{pid}({comm})")
            break
for t in targets:
    if not os.path.exists(t):
        print(f"{t} => MISSING")
    else:
        print(f"{t} => " + (",".join(found[t]) if found[t] else "FREE"))
PY_SND
echo --BINS--
echo "aplay=$(command -v aplay || echo MISSING)"
if [ -x /maixapp/modelbest/current/apps/map_omni_cam2/o5-hwref-capture ]; then echo 'hwref=OK'; else echo 'hwref=MISSING'; fi
echo --REMOTE_WAV--
ls -1 "${remote_dir}/assets/audio/"*.wav 2>/dev/null | wc -l
SH
)"; then
  dac_mute="$(printf '%s\n' "$ssh_out" | awk '/^DAC MUTE =>/ { print; exit }')"
  tx_l="$(printf '%s\n' "$ssh_out" | awk '/^TX LEFT DIG GAIN =>/ { print; exit }')"
  tx_r="$(printf '%s\n' "$ssh_out" | awk '/^TX RIGHT DIG GAIN =>/ { print; exit }')"
  if [[ "$dac_mute" == *"[off]"* ]]; then
    add_result PASS "SSH DAC MUTE" "${dac_mute} | ${tx_l} | ${tx_r}"
  else
    add_result WARN "SSH DAC MUTE" "${dac_mute:-N/A} (播报前由 AudioManager 安全解静音) | ${tx_l}"
  fi
  adc_info="$(printf '%s\n' "$ssh_out" | awk '/^(ADC MUTE|RX LEFT DIG GAIN|RX RIGHT DIG GAIN) =>/ { printf "%s; ", $0 }')"
  add_result PASS "SSH ADC 混音器" "${adc_info:-N/A}"
  cap_line="$(printf '%s\n' "$ssh_out" | awk '/^\/dev\/snd\/pcmC0D0c =>/ { print; exit }')"
  play_line="$(printf '%s\n' "$ssh_out" | awk '/^\/dev\/snd\/pcmC0D1p =>/ { print; exit }')"
  add_result PASS "SSH /dev/snd 占用" "${cap_line} | ${play_line}"
  bins_line="$(printf '%s\n' "$ssh_out" | awk '/^(aplay=|hwref=)/ { printf "%s ", $0 }')"
  if [[ "$bins_line" == *"aplay=/"* && "$bins_line" == *"hwref=OK"* ]]; then
    add_result PASS "SSH 音频工具" "$bins_line"
  else
    add_result WARN "SSH 音频工具" "${bins_line:-N/A}"
  fi
  rw_n="$(printf '%s\n' "$ssh_out" | awk '/^--REMOTE_WAV--$/ { getline; gsub(/[^0-9]/, ""); print; exit }')"
  add_result PASS "SSH 远端静态音频" "count=${rw_n:-0}"
else
  add_result FAIL "SSH 只读探针" "无法连接 ${TARGET_HOST}"
fi

# 3. LAN SenseVoice 健康探测（零音频外放）
asr_code="$(curl -sS --max-time 4 -o /dev/null -w '%{http_code}' "${ASR_URL}/models" 2>/dev/null || echo 000)"
if [[ "$asr_code" == "200" ]]; then
  add_result PASS "LAN SenseVoice" "HTTP 200 (${ASR_URL}/models)"
else
  add_result WARN "LAN SenseVoice" "HTTP ${asr_code} (${ASR_URL}/models)"
fi

# 4. 可选云端探针 (--with-cloud)：经 devsig 仅查模型列表与 VoxCPM2 内存 SSE 首包
if [[ "$WITH_CLOUD" -eq 1 ]]; then
  cloud_out="$(ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "python3 -" <<'PY' 2>/dev/null || echo '{"ok":false,"error":"ssh_cloud_probe_failed"}'
import base64, http.client, json, re, socket, ssl, struct, sys, time
from pathlib import Path

def redact(text):
    msg = str(text or '')
    msg = re.sub(r'(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer ***', msg)
    msg = re.sub(r'\bsk-[A-Za-z0-9._-]{4,}', 'sk-***', msg)
    msg = re.sub(r'(?i)\b(Signature(?:-Input)?\s*[=:]\s*)[^\s,;]+', r'\1***', msg)
    return msg[:160]

def _close_sock(s):
    if s is None:
        return
    try:
        s.close()
    except OSError:
        pass

def open_https_ipv4(host, port, timeout_s):
    conn = http.client.HTTPSConnection(host, port, timeout=timeout_s)
    sock = None
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
        if infos:
            sock = socket.create_connection(infos[0][4], timeout=timeout_s)
            conn.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            sock = None
    except TimeoutError:
        _close_sock(sock)
        _close_sock(getattr(conn, 'sock', None))
        conn.sock = None
        raise
    except OSError:
        _close_sock(sock)
        _close_sock(getattr(conn, 'sock', None))
        conn.sock = None
    except BaseException:
        _close_sock(sock)
        _close_sock(getattr(conn, 'sock', None))
        conn.sock = None
        raise
    return conn

try:
    app_dir = None
    for cand in (
        Path('/maixapp/modelbest/current/apps/map_voxcpm_cam2'),
        Path('/maixapp/modelbest/current/apps/map_omni_cam2'),
        Path('/maixapp/modelbest/current/apps/map_vision_cam2'),
    ):
        if (cand / 'map_demos' / 'config.py').is_file():
            app_dir = cand
            break
    if app_dir is None:
        print(json.dumps({'ok': False, 'error': 'map_demos not found'}))
        raise SystemExit(0)
    sys.path.insert(0, str(app_dir))
    from map_demos import config as md_cfg, devsig

    creds = md_cfg.credentials()
    out = {'ok': True}
    host = 'api.modelbest.cn'

    # 1) GET /v1/models (IPv4 preferred, 1 transient retry)
    data = None
    for attempt in range(2):
        conn = None
        try:
            t0 = time.monotonic()
            signed_m = devsig.build(creds.signer, 'GET', f'https://{host}/v1/models', api_key=creds.api_key)
            hdrs_m = dict(signed_m.headers)
            hdrs_m['Connection'] = 'close'
            conn = open_https_ipv4(host, 443, 10)
            conn.request('GET', '/v1/models', headers=hdrs_m)
            resp = conn.getresponse()
            if resp.status >= 400:
                raise RuntimeError(f'models HTTP {resp.status}')
            data = json.loads(resp.read().decode('utf-8'))
            out['models_ms'] = round((time.monotonic() - t0) * 1000.0, 1)
            break
        except TimeoutError:
            raise
        except (ConnectionError, OSError):
            if attempt == 0:
                continue
            raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    ids = [m.get('id') for m in ((data or {}).get('data') or []) if isinstance(m, dict)]
    out['has_o55'] = 'MiniCPM-o-5.5' in ids
    out['has_voxcpm2'] = 'VoxCPM2' in ids

    # Optional fixed reference voice check
    ref_uri = ''
    for ref_cand in (
        Path('/maixapp/apps/pinea_home/assets/voice/zh-female-calm.wav'),
        Path('/maixapp/modelbest/current/apps/map_omni_cam2/assets/zh-female-calm.wav'),
    ):
        try:
            if ref_cand.is_file():
                ref_bytes = ref_cand.read_bytes()
                if len(ref_bytes) >= 12 and ref_bytes[:4] == b'RIFF' and ref_bytes[8:12] == b'WAVE':
                    ref_uri = 'data:audio/wav;base64,' + base64.b64encode(ref_bytes).decode('ascii')
                    break
        except OSError:
            pass
    out['ref_audio_used'] = bool(ref_uri)

    # 2) POST /v1/audio/speech (in-memory SSE, zero playback, IPv4 preferred, 1 retry)
    payload = {'model': 'VoxCPM2', 'input': '你好', 'response_format': 'wav'}
    if ref_uri:
        payload['ref_audio'] = ref_uri
    buf = bytearray()
    first_ms = 0.0
    done = False
    t1 = time.monotonic()
    max_buf_bytes = 4 * 1024 * 1024
    max_line_bytes = 1024 * 1024
    for attempt in range(2):
        conn = None
        buf = bytearray()
        first_ms = 0.0
        done = False
        t1 = time.monotonic()
        deadline = t1 + 15.0
        try:
            signed_s = devsig.build(creds.signer, 'POST', f'https://{host}/v1/audio/speech', payload=payload, api_key=creds.api_key)
            hdrs = dict(signed_s.headers)
            hdrs['Accept'] = 'text/event-stream'
            hdrs['Connection'] = 'close'
            conn = open_https_ipv4(host, 443, 15)
            conn.request('POST', '/v1/audio/speech', body=signed_s.body, headers=hdrs)
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                raise RuntimeError(f'redirect refused ({resp.status})')
            if resp.status >= 400:
                raise RuntimeError(f'voxcpm HTTP {resp.status}')
            while True:
                if time.monotonic() >= deadline:
                    break
                raw = resp.readline(max_line_bytes + 1)
                if not raw:
                    break
                if len(raw) > max_line_bytes:
                    out['ok'] = False
                    out['error'] = 'sse_line_too_long'
                    break
                line = raw.decode('utf-8', errors='replace').strip()
                if not line.startswith('data:'):
                    continue
                s = line[5:].strip()
                if not s:
                    continue
                if s == '[DONE]':
                    done = True
                    break
                ev = json.loads(s)
                etype = ev.get('type')
                if etype == 'speech.audio.done':
                    done = True
                    break
                if etype == 'speech.audio.delta':
                    chunk = base64.b64decode(ev.get('audio') or ev.get('delta') or '', validate=True)
                    if not buf and chunk:
                        first_ms = round((time.monotonic() - t1) * 1000.0, 1)
                    if len(buf) + len(chunk) > max_buf_bytes:
                        out['ok'] = False
                        out['error'] = 'sse_buffer_exceeded'
                        break
                    buf.extend(chunk)
                elif etype == 'error':
                    out['ok'] = False
                    out['error'] = 'voxcpm_server_error'
                    break
            break
        except TimeoutError:
            raise
        except (ConnectionError, OSError):
            if attempt == 0:
                continue
            raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    out['voxcpm_done'] = done
    out['voxcpm_first_ms'] = first_ms
    out['voxcpm_total_ms'] = round((time.monotonic() - t1) * 1000.0, 1)
    out['voxcpm_bytes'] = len(buf)
    if len(buf) >= 44 and buf[:4] == b'RIFF' and buf[8:12] == b'WAVE':
        out['voxcpm_rate'] = struct.unpack_from('<I', buf, 24)[0]
        out['voxcpm_stream_hdr'] = (struct.unpack_from('<I', buf, 40)[0] == 0xFFFFFFFF)
    print(json.dumps(out))
except Exception as exc:
    print(json.dumps({'ok': False, 'error': type(exc).__name__ + ': ' + redact(exc)}))
PY
)"
  if python3 -c 'import json,sys; d=json.loads(sys.argv[1]); raise SystemExit(0 if d.get("ok") and d.get("has_o55") and d.get("has_voxcpm2") and d.get("voxcpm_done") else 1)' "$cloud_out" 2>/dev/null; then
    add_result PASS "云端 o5.5 + VoxCPM2" "$cloud_out"
  else
    add_result FAIL "云端 o5.5 + VoxCPM2" "$cloud_out"
  fi
fi

printf '\n%-6s %-28s %s\n' "STATUS" "CHECK" "DETAIL"
printf '%s\n' "------------------------------------------------------------------------------------------------------------"
for i in "${!STATUSES[@]}"; do
  printf '%-6s %-28s %s\n' "${STATUSES[$i]}" "${NAMES[$i]}" "${DETAILS[$i]}"
done
printf '%s\n' "------------------------------------------------------------------------------------------------------------"
echo "汇总: PASS=${PASS_N} WARN=${WARN_N} FAIL=${FAIL_N}"

if (( FAIL_N > 0 )); then
  exit 1
fi
exit 0
