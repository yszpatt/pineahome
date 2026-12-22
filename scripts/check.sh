#!/usr/bin/env bash
# PineaHome 本地检查入口：编译、JS 语法与单测。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-/tmp/pinea_pycache}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

usage() {
  cat <<'EOF'
用法: ./scripts/check.sh [--quick | --target <path_or_module> ...]
  无参数       compileall + node --check web/static/app.js + 全量 unittest
  --quick      仅 compileall + node --check
  --target X   仅跑定向单测（可重复；支持 tests/test_x.py 或 tests.test_x）
  -h, --help   显示帮助
EOF
}

MODE="full"
TARGETS=()

while (($# > 0)); do
  case "$1" in
    --quick)
      if [[ ${#TARGETS[@]} -gt 0 ]]; then
        echo "[check] --quick 不能与 --target 混用" >&2
        exit 2
      fi
      MODE="quick"
      shift
      ;;
    --target)
      if (($# < 2)); then
        echo "[check] --target 需要参数" >&2
        exit 2
      fi
      if [[ "$MODE" == "quick" ]]; then
        echo "[check] --quick 不能与 --target 混用" >&2
        exit 2
      fi
      MODE="target"
      TARGETS+=("$2")
      shift 2
      ;;
    --target=*)
      if [[ "$MODE" == "quick" ]]; then
        echo "[check] --quick 不能与 --target 混用" >&2
        exit 2
      fi
      MODE="target"
      TARGETS+=("${1#--target=}")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[check] 未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

CURRENT_STEP="init"
on_err() {
  local rc=$?
  echo "[check] 汇总: FAIL (step=${CURRENT_STEP}, exit=${rc})" >&2
  exit "$rc"
}
trap on_err ERR

normalize_target() {
  local t="$1"
  if [[ -f "$t" || "$t" == *.py ]]; then
    t="${t#./}"
    t="${t%.py}"
    t="${t//\//.}"
  fi
  printf '%s\n' "$t"
}

run_compile() {
  CURRENT_STEP="compileall"
  echo "[check] compileall ..."
  "$PYTHON_BIN" -m compileall -q .
}

run_js() {
  CURRENT_STEP="node-check"
  echo "[check] node --check web/static/app.js ..."
  if ! command -v node >/dev/null 2>&1; then
    echo "[check] 未找到 node，无法检查 web/static/app.js" >&2
    return 127
  fi
  node --check web/static/app.js
}

if [[ "$MODE" == "target" ]]; then
  MODULES=()
  for t in "${TARGETS[@]}"; do
    MODULES+=("$(normalize_target "$t")")
  done
  CURRENT_STEP="unittest-target"
  echo "[check] targeted unittest: ${MODULES[*]}"
  "$PYTHON_BIN" -m unittest -v "${MODULES[@]}"
  trap - ERR
  echo "[check] 汇总: PASS (mode=target, count=${#MODULES[@]})"
  exit 0
fi

run_compile
run_js

if [[ "$MODE" == "quick" ]]; then
  trap - ERR
  echo "[check] 汇总: PASS (mode=quick, compileall + node --check)"
  exit 0
fi

CURRENT_STEP="unittest-full"
echo "[check] unittest discover -s tests -v ..."
"$PYTHON_BIN" -m unittest discover -s tests -v
trap - ERR
echo "[check] 汇总: PASS (mode=full, compileall + node --check + unittest)"
