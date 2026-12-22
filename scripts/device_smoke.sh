#!/usr/bin/env bash
# PineaHome 实机只读冒烟：HTTP 必检 + SSH 只读审计；仅 --with-ai 才发起云端探测。
set -euo pipefail

BASE_URL="${PINEA_URL:-http://192.168.9.32:8088}"
BASE_URL="${BASE_URL%/}"
TARGET_HOST="${PINEA_HOST:-root@192.168.9.32}"
if [[ "$TARGET_HOST" != *@* ]]; then
  TARGET_HOST="root@$TARGET_HOST"
fi
REMOTE_DIR="${PINEA_REMOTE_DIR:-/maixapp/apps/pinea_home}"
REMOTE_DIR="${REMOTE_DIR%/}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)
HTTP_TIMEOUT="${PINEA_HTTP_TIMEOUT:-10}"
CONCURRENT_TIMEOUT="${PINEA_CONCURRENT_TIMEOUT:-5}"
TOKEN="${PINEA_WEB_TOKEN:-}"
WITH_AI=0

usage() {
  cat <<'EOF'
用法: ./scripts/device_smoke.sh [--with-ai]
  --with-ai    显式开启云端探测（/api/test/realtime、/api/test/llm probe_vision、/api/vision/ask）
  -h, --help   显示帮助
环境变量: PINEA_URL（默认 http://192.168.9.32:8088）、PINEA_HOST（默认 root@192.168.9.32）、
          PINEA_REMOTE_DIR（默认 /maixapp/apps/pinea_home）、PINEA_WEB_TOKEN（可选，不打印）
EOF
}

while (($# > 0)); do
  case "$1" in
    --with-ai)
      WITH_AI=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[smoke] 未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$REMOTE_DIR" != /* || ! "$REMOTE_DIR" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
  echo "[smoke] REMOTE_DIR 非法（需为绝对安全路径）: $REMOTE_DIR" >&2
  exit 2
fi

for bin in curl ssh python3; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "[smoke] 缺少依赖命令: $bin" >&2
    exit 2
  fi
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pinea_smoke.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

STATUSES=()
NAMES=()
DETAILS=()
PASS_N=0
FAIL_N=0
WARN_N=0

add_result() {
  local st="$1" name="$2" detail="${3:-}"
  detail="$(printf '%s' "$detail" | tr '\n' ' ' | cut -c1-220)"
  STATUSES+=("$st")
  NAMES+=("$name")
  DETAILS+=("$detail")
  case "$st" in
    PASS) PASS_N=$((PASS_N + 1)) ;;
    FAIL) FAIL_N=$((FAIL_N + 1)) ;;
    WARN) WARN_N=$((WARN_N + 1)) ;;
  esac
}

AUTH_ARGS=()
if [[ -n "$TOKEN" ]]; then
  AUTH_ARGS=(-H "X-Pinea-Token: ${TOKEN}")
fi

http_call() {
  local out="$1" method="$2" url="$3"
  shift 3
  local code
  if ! code="$(curl -sS --max-time "$HTTP_TIMEOUT" -X "$method" -o "$out" -w '%{http_code}' \
    "${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"}" "$@" "$url" 2>"$TMP_DIR/curl.err")"; then
    code="000"
  fi
  printf '%s' "$code"
}

json_is_ok() {
  python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if isinstance(d, dict) and bool(d.get("ok")) else 1)
' "$1"
}

summarize_json() {
  python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print("invalid-json: {}".format(exc))
    raise SystemExit(0)
if not isinstance(d, dict):
    print("non-object-json")
    raise SystemExit(0)
keys = ("ok", "latency_ms", "error", "message", "model", "protocol", "reply", "cloud_upload_allowed")
parts = []
for k in keys:
    if k in d and d[k] not in (None, ""):
        parts.append("{}={}".format(k, str(d[k]).replace("\n", " ")))
print(" ".join(parts) if parts else "ok=unknown")
' "$1"
}

read_config_summary() {
  python3 -c '
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print("invalid-json: {}".format(exc))
    raise SystemExit(1)
ai = ((data.get("config") or {}).get("ai") or {})
ss = ((data.get("secret_status") or {}).get("ai.api_key") or {})
meta = (data.get("meta") or {})
configured = bool(ss.get("configured")) or str(meta.get("auth_mode") or "").strip().lower() == "modelbest_devsig"
print("ai.protocol={} ai.model={} configured={}".format(ai.get("protocol", ""), ai.get("model", ""), configured))
' "$1"
}

read_vision_context_summary() {
  python3 -c '
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print("invalid-json: {}".format(exc))
    raise SystemExit(1)
ring = data.get("frame_ring") or {}
rules = data.get("rules") or {}
on_rules = [k for k, v in rules.items() if v]
print("arming_mode={} mode={} fps={} frame_ring={} rules={}/{}[{}]".format(
    data.get("arming_mode", "?"),
    data.get("mode", "?"),
    data.get("fps", "?"),
    json.dumps(ring, ensure_ascii=False, separators=(",", ":")),
    len(on_rules),
    len(rules),
    ",".join(on_rules),
))
' "$1"
}

echo "[smoke] HTTP=${BASE_URL} SSH=${TARGET_HOST}:${REMOTE_DIR} with_ai=${WITH_AI}"

# 探测后台是否要求口令（用于区分 401/403 预期）。
AUTH_REQUIRED=0
auth_code="$(curl -sS --max-time "$HTTP_TIMEOUT" -o "$TMP_DIR/auth.json" -w '%{http_code}' \
  "${BASE_URL}/api/auth/status" 2>/dev/null || echo 000)"
if [[ "$auth_code" == "200" ]]; then
  AUTH_REQUIRED="$(python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
    print(1 if d.get("auth_required") else 0)
except Exception:
    print(0)
' "$TMP_DIR/auth.json")"
fi

# 1. GET / 与 GET /api/config
code="$(http_call "$TMP_DIR/root.html" GET "${BASE_URL}/")"
if [[ "$code" == "200" ]]; then
  add_result PASS "GET /" "HTTP 200"
else
  add_result FAIL "GET /" "HTTP ${code}（预期 200）"
fi

code="$(http_call "$TMP_DIR/config.json" GET "${BASE_URL}/api/config")"
if [[ "$code" == "200" ]]; then
  if summary="$(read_config_summary "$TMP_DIR/config.json")"; then
    add_result PASS "GET /api/config" "${summary}"
  else
    add_result FAIL "GET /api/config" "HTTP 200 但 JSON 解析失败"
  fi
else
  add_result FAIL "GET /api/config" "HTTP ${code}（预期 200）"
fi

# 2. GET /api/vision/context
code="$(http_call "$TMP_DIR/context.json" GET "${BASE_URL}/api/vision/context")"
if [[ "$code" == "200" ]]; then
  if summary="$(read_vision_context_summary "$TMP_DIR/context.json")"; then
    add_result PASS "GET /api/vision/context" "${summary}"
  else
    add_result FAIL "GET /api/vision/context" "HTTP 200 但 JSON 解析失败"
  fi
else
  add_result FAIL "GET /api/vision/context" "HTTP ${code}（预期 200）"
fi

# 3. 无令牌 GET /api/vision/snapshot（不带 AUTH_ARGS）
snap_code="$(curl -sS --max-time "$HTTP_TIMEOUT" -X GET -o "$TMP_DIR/snapshot.bin" -w '%{http_code}' \
  "${BASE_URL}/api/vision/snapshot" 2>/dev/null || echo 000)"
if [[ "$snap_code" == "403" || "$snap_code" == "401" ]]; then
  add_result PASS "GET /api/vision/snapshot 无令牌" "HTTP ${snap_code}（预期 403/401）"
else
  add_result FAIL "GET /api/vision/snapshot 无令牌" "HTTP ${snap_code}（预期 403/401）"
fi

# 4. CSRF：跨源 403 / text/plain 415
code="$(http_call "$TMP_DIR/arm_origin.json" POST "${BASE_URL}/api/vision/arm" \
  -H "Origin: http://evil.example" -H "Content-Type: application/json" \
  --data '{"arming_mode":"home"}')"
if [[ "$AUTH_REQUIRED" == "1" && -z "$TOKEN" && "$code" == "401" ]]; then
  add_result WARN "POST /api/vision/arm 跨源" "HTTP 401（需 PINEA_WEB_TOKEN 才能验证 403）"
elif [[ "$code" == "403" ]]; then
  add_result PASS "POST /api/vision/arm 跨源" "HTTP 403（预期）"
else
  add_result FAIL "POST /api/vision/arm 跨源" "HTTP ${code}（预期 403）"
fi

code="$(http_call "$TMP_DIR/arm_ctype.json" POST "${BASE_URL}/api/vision/arm" \
  -H "Content-Type: text/plain" --data '{"arming_mode":"home"}')"
if [[ "$AUTH_REQUIRED" == "1" && -z "$TOKEN" && "$code" == "401" ]]; then
  add_result WARN "POST /api/vision/arm text/plain" "HTTP 401（需 PINEA_WEB_TOKEN 才能验证 415）"
elif [[ "$code" == "415" ]]; then
  add_result PASS "POST /api/vision/arm text/plain" "HTTP 415（预期）"
else
  add_result FAIL "POST /api/vision/arm text/plain" "HTTP ${code}（预期 415）"
fi

# 5. SSH 只读审计
SSH_OK=0
ssh_out=""
if ssh_out="$(ssh "${SSH_OPTS[@]}" "$TARGET_HOST" \
  'echo --PIDS--;
if [ -d /proc ]; then
  for p in /proc/[0-9]*; do
    [ -r "$p/cmdline" ] || continue
    cmd="$(tr "\0" " " < "$p/cmdline" 2>/dev/null || true)"
    set -- $cmd
    [ "$#" -ge 2 ] || continue
    case "${1##*/}" in
      python*)
        case "$cmd" in
          *"/main.py"*|*" main.py"*) echo "${p##*/}" ;;
        esac
        ;;
    esac
  done
elif ps -ef >/dev/null 2>&1; then
  ps -ef | awk "\$8 ~ /(^|\/)python/ && \$0 ~ /main\.py/ { print \$2 }"
else
  ps | awk "/main\.py/ && !/awk/ { print \$1 }"
fi
echo --ZOMBIES--;
if [ -d /proc ]; then
  z=0
  for p in /proc/[0-9]*; do
    [ -r "$p/stat" ] || continue
    IFS= read -r s < "$p/stat" 2>/dev/null || continue
    s="${s##*) }"
    case "$s" in Z\ *|Z) z=$((z + 1)) ;; esac
  done
  echo "$z"
elif ps -ef >/dev/null 2>&1; then
  ps -ef | awk "/defunct/ && !/awk/ { c++ } END { print c + 0 }"
else
  ps | awk "/defunct/ && !/awk/ { c++ } END { print c + 0 }"
fi
echo --MEM--; grep MemAvailable /proc/meminfo;
echo --TEMP--; cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || true' \
  2>"$TMP_DIR/ssh.err")"; then
  SSH_OK=1
else
  ssh_err="$(tr '\n' ' ' < "$TMP_DIR/ssh.err" | cut -c1-120)"
  add_result FAIL "SSH 只读审计" "SSH 失败: ${ssh_err:-unknown}"
fi

if [[ "$SSH_OK" -eq 1 ]]; then
  pid_list="$(printf '%s\n' "$ssh_out" | awk '
    /^--PIDS--$/ { inpids=1; next }
    /^--ZOMBIES--$/ { inpids=0 }
    inpids && /^[0-9]+$/ { print $1 }
  ' | tr '\n' ',' | sed 's/,$//')"
  mem_avail="$(printf '%s\n' "$ssh_out" | awk '/^MemAvailable:/ { print $2 " kB"; exit }')"
  temp_raw="$(printf '%s\n' "$ssh_out" | awk '/^--TEMP--$/ { getline; gsub(/[^0-9]/, ""); print; exit }')"
  if [[ -n "$temp_raw" && "$temp_raw" =~ ^[0-9]+$ ]]; then
    temp_str="$(awk -v t="$temp_raw" 'BEGIN { printf "%.1f C", t / 1000 }')"
  else
    temp_str="N/A"
  fi
  if [[ -n "$pid_list" && -n "$mem_avail" && "$temp_str" != "N/A" ]]; then
    add_result PASS "SSH 资源" "PID=${pid_list} MemAvailable=${mem_avail} SoC=${temp_str}"
  else
    add_result WARN "SSH 资源" "PID=${pid_list:-N/A} MemAvailable=${mem_avail:-N/A} SoC=${temp_str}"
  fi

  zombie_n="$(printf '%s\n' "$ssh_out" | awk '
    /^--ZOMBIES--$/ { getline; gsub(/[^0-9]/, ""); print ($0 == "" ? 0 : $0); exit }
  ')"
  zombie_n="${zombie_n:-0}"
  if [[ "$zombie_n" == "0" ]]; then
    add_result PASS "SSH 无僵尸进程" "defunct=0"
  else
    add_result FAIL "SSH 无僵尸进程" "发现 ${zombie_n} 个 defunct"
  fi
fi

img_out=""
if [[ "$SSH_OK" -eq 1 ]]; then
  if img_out="$(ssh "${SSH_OPTS[@]}" "$TARGET_HOST" \
    "find '${REMOTE_DIR}/data' /tmp -type f \\( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.mp4' \\) 2>/dev/null | head -n 20" \
    2>/dev/null)"; then
    img_n="$(printf '%s\n' "$img_out" | awk 'NF { c++ } END { print c + 0 }')"
    if [[ "$img_n" == "0" ]]; then
      add_result PASS "抓拍零落盘" "data/ 与 /tmp 无 jpg/jpeg/png/mp4"
    else
      sample="$(printf '%s\n' "$img_out" | head -n 3 | tr '\n' ' ')"
      add_result FAIL "抓拍零落盘" "发现 ${img_n} 个媒体文件: ${sample}"
    fi
  else
    add_result FAIL "抓拍零落盘" "远端 find 审计失败"
  fi
else
  add_result FAIL "抓拍零落盘" "SSH 不可用，无法审计"
fi

# 6. 可选：--with-ai 云端探测
if [[ "$WITH_AI" -eq 1 ]]; then
  code="$(http_call "$TMP_DIR/test_rt.json" POST "${BASE_URL}/api/test/realtime" \
    -H "Content-Type: application/json" --data '{}')"
  if [[ "$code" == "200" ]] && json_is_ok "$TMP_DIR/test_rt.json"; then
    add_result PASS "POST /api/test/realtime" "$(summarize_json "$TMP_DIR/test_rt.json")"
  else
    add_result FAIL "POST /api/test/realtime" "HTTP ${code} $(summarize_json "$TMP_DIR/test_rt.json")"
  fi

  code="$(http_call "$TMP_DIR/test_llm.json" POST "${BASE_URL}/api/test/llm" \
    -H "Content-Type: application/json" --data '{"probe_vision": true}')"
  if [[ "$code" == "200" ]] && json_is_ok "$TMP_DIR/test_llm.json"; then
    add_result PASS "POST /api/test/llm probe_vision" "$(summarize_json "$TMP_DIR/test_llm.json")"
  else
    add_result FAIL "POST /api/test/llm probe_vision" "HTTP ${code} $(summarize_json "$TMP_DIR/test_llm.json")"
  fi

  ask_code_file="$TMP_DIR/ask.code"
  (
    curl -sS --max-time "$HTTP_TIMEOUT" -X POST -o "$TMP_DIR/ask.json" -w '%{http_code}' \
      "${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"}" -H "Content-Type: application/json" \
      --data '{"question":"客厅里现在能看到什么？"}' \
      "${BASE_URL}/api/vision/ask" >"$ask_code_file" 2>"$TMP_DIR/ask.err"
  ) &
  ask_pid=$!
  sleep 0.1
  ask_inflight="no"
  if kill -0 "$ask_pid" 2>/dev/null; then
    ask_inflight="yes"
  fi
  ctx_start_ns="$(date +%s%N)"
  if ! ctx_code="$(curl -sS --max-time "$CONCURRENT_TIMEOUT" -o "$TMP_DIR/ctx_concurrent.json" -w '%{http_code}' \
    "${AUTH_ARGS[@]+"${AUTH_ARGS[@]}"}" "${BASE_URL}/api/vision/context" 2>/dev/null)"; then
    ctx_code="000"
  fi
  ctx_end_ns="$(date +%s%N)"
  ctx_ms=$(( (ctx_end_ns - ctx_start_ns) / 1000000 ))
  wait "$ask_pid" || true
  ask_code="$(cat "$ask_code_file" 2>/dev/null || echo 000)"

  if [[ "$ctx_code" == "200" && "$ctx_ms" -le $((CONCURRENT_TIMEOUT * 1000)) ]]; then
    add_result PASS "并发 GET /api/vision/context" "HTTP 200 ${ctx_ms}ms (ask_inflight=${ask_inflight})"
  else
    add_result FAIL "并发 GET /api/vision/context" "HTTP ${ctx_code} ${ctx_ms}ms (ask_inflight=${ask_inflight})"
  fi

  if [[ "$ask_code" == "200" ]] && json_is_ok "$TMP_DIR/ask.json"; then
    add_result PASS "POST /api/vision/ask 只读" "$(summarize_json "$TMP_DIR/ask.json")"
  else
    add_result FAIL "POST /api/vision/ask 只读" "HTTP ${ask_code} $(summarize_json "$TMP_DIR/ask.json")"
  fi
fi

printf '\n%-6s %-34s %s\n' "STATUS" "CHECK" "DETAIL"
printf '%s\n' "------------------------------------------------------------------------------------------------------------"
for i in "${!STATUSES[@]}"; do
  printf '%-6s %-34s %s\n' "${STATUSES[$i]}" "${NAMES[$i]}" "${DETAILS[$i]}"
done
printf '%s\n' "------------------------------------------------------------------------------------------------------------"
echo "汇总: PASS=${PASS_N} WARN=${WARN_N} FAIL=${FAIL_N}"

if (( FAIL_N > 0 )); then
  exit 1
fi
exit 0
