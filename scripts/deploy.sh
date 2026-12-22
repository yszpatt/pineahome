#!/usr/bin/env bash
# PineaHome 实机同步/备份/重启入口。默认执行同步；建议先加 --dry-run 预览。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TARGET_HOST="${PINEA_HOST:-root@192.168.9.32}"
if [[ "$TARGET_HOST" != *@* ]]; then
  TARGET_HOST="root@$TARGET_HOST"
fi
REMOTE_DIR="${PINEA_REMOTE_DIR:-/maixapp/apps/pinea_home}"
REMOTE_DIR="${REMOTE_DIR%/}"
if [[ -z "$REMOTE_DIR" ]]; then
  REMOTE_DIR="/"
fi

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=5)
RSYNC_SSH="ssh -o BatchMode=yes -o ConnectTimeout=5"

DRY_RUN=0
RESTART=0
BACKUP_TAG="$(date +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
用法: ./scripts/deploy.sh [--dry-run] [--restart] [--backup-tag <tag>]
  --dry-run            仅预览 rsync 清单与远端 stat，不写入设备、不创建备份
  --restart            同步后经 auto_start.txt + systemctl 重启 launcher.service
  --backup-tag <tag>   指定远端备份标签（默认日期时间戳；已存在不覆盖）
  -h, --help           显示帮助
环境变量: PINEA_HOST（默认 root@192.168.9.32）、PINEA_REMOTE_DIR（默认 /maixapp/apps/pinea_home）
EOF
}

while (($# > 0)); do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --restart)
      RESTART=1
      shift
      ;;
    --backup-tag)
      if (($# < 2)); then
        echo "[deploy] --backup-tag 需要参数" >&2
        exit 2
      fi
      BACKUP_TAG="$2"
      shift 2
      ;;
    --backup-tag=*)
      BACKUP_TAG="${1#--backup-tag=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[deploy] 未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$REMOTE_DIR" != /* || ! "$REMOTE_DIR" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
  echo "[deploy] REMOTE_DIR 非法（需为绝对安全路径）: $REMOTE_DIR" >&2
  exit 2
fi
if [[ ! "$BACKUP_TAG" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "[deploy] backup-tag 非法（仅允许字母数字 . _ -）: $BACKUP_TAG" >&2
  exit 2
fi

if [[ "$REMOTE_DIR" == */* ]]; then
  BACKUP_PARENT="${REMOTE_DIR%/*}"
  if [[ -z "$BACKUP_PARENT" ]]; then
    BACKUP_PARENT="/"
  fi
else
  BACKUP_PARENT="."
fi
BACKUP_PARENT="${BACKUP_PARENT%/}"
if [[ -z "$BACKUP_PARENT" ]]; then
  BACKUP_PARENT="/"
fi
BACKUP_DIR="${BACKUP_PARENT%/}/pinea_home.backup-${BACKUP_TAG}"

ROLLBACK_CMD="ssh ${SSH_OPTS[*]} ${TARGET_HOST} \"rsync -a --delete --exclude='config.local.yaml' --exclude='data/' --exclude='tmp/' '${BACKUP_DIR}/' '${REMOTE_DIR}/'\""

EXCLUDES=(
  --exclude=config.local.yaml
  --exclude=data/
  --exclude=tmp/
  --exclude=tests/
  --exclude=scripts/
  --exclude=.git
  --exclude=.git*
  --exclude=__pycache__/
  --exclude=*.pyc
  --exclude=.DS_Store
)

remote_cfg_stat() {
  ssh "${SSH_OPTS[@]}" "$TARGET_HOST" \
    "if [ -e '${REMOTE_DIR}/config.local.yaml' ]; then stat -c '%s|%a|%U:%G|%Y' '${REMOTE_DIR}/config.local.yaml'; else echo MISSING; fi"
}

echo "[deploy] 目标: ${TARGET_HOST}:${REMOTE_DIR}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[deploy] 模式: DRY-RUN（仅预览，不写入设备）"
else
  echo "[deploy] 模式: SYNC$([[ "$RESTART" -eq 1 ]] && echo ' + RESTART')"
fi

echo "[deploy] 记录远端 config.local.yaml stat（仅元数据，不读内容）..."
if ! CFG_STAT_BEFORE="$(remote_cfg_stat)"; then
  echo "[deploy] 无法连接目标主机或读取 config.local.yaml stat" >&2
  exit 1
fi
echo "[deploy] 同步前 config.local.yaml stat: ${CFG_STAT_BEFORE}"

if ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "test -e '${BACKUP_DIR}'"; then
  echo "[deploy] 备份目录已存在，拒绝覆盖: ${BACKUP_DIR}" >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[deploy] [dry-run] 计划备份路径: ${BACKUP_DIR}"
else
  echo "[deploy] 创建远端备份: ${BACKUP_DIR}"
  ssh "${SSH_OPTS[@]}" "$TARGET_HOST" \
    "set -e; test ! -e '${BACKUP_DIR}'; mkdir -p '${BACKUP_PARENT}'; rsync -a --exclude='config.local.yaml' --exclude='data/' --exclude='tmp/' --exclude='.git' --exclude='.git*' --exclude='__pycache__/' --exclude='*.pyc' --exclude='.DS_Store' '${REMOTE_DIR}/' '${BACKUP_DIR}/'"
  ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "mkdir -p '${REMOTE_DIR}'"
fi

RSYNC_ARGS=(-rlthvz -e "$RSYNC_SSH" "${EXCLUDES[@]}")
if [[ "$DRY_RUN" -eq 1 ]]; then
  RSYNC_ARGS+=(-n --itemize-changes)
fi

echo "[deploy] rsync -rlthvz 同步 ..."
rsync "${RSYNC_ARGS[@]}" "${ROOT_DIR}/" "${TARGET_HOST}:${REMOTE_DIR}/"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[deploy] DRY-RUN 完成：未写入设备、未创建备份、未重启。"
  echo "[deploy] 计划备份路径: ${BACKUP_DIR}"
  exit 0
fi

echo "[deploy] 校验远端 config.local.yaml stat ..."
if ! CFG_STAT_AFTER="$(remote_cfg_stat)"; then
  echo "[deploy] 无法读取同步后 config.local.yaml stat" >&2
  echo "[deploy] 一键回滚: ${ROLLBACK_CMD}" >&2
  exit 1
fi
if [[ "${CFG_STAT_AFTER}" != "${CFG_STAT_BEFORE}" ]]; then
  echo "[deploy] 严重: config.local.yaml stat 发生变化！" >&2
  echo "[deploy] 同步前: ${CFG_STAT_BEFORE}" >&2
  echo "[deploy] 同步后: ${CFG_STAT_AFTER}" >&2
  echo "[deploy] 一键回滚: ${ROLLBACK_CMD}" >&2
  exit 1
fi
echo "[deploy] config.local.yaml stat 一致: ${CFG_STAT_AFTER}"

if ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "test -e '${REMOTE_DIR}/.git'"; then
  echo "[deploy] 严重: 远端存在 .git 指针/目录，疑似误同步！" >&2
  echo "[deploy] 一键回滚: ${ROLLBACK_CMD}" >&2
  exit 1
fi
echo "[deploy] 已确认远端无 .git 指针"

echo "[deploy] 远端编译检查 ..."
if ! ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "python3 -m compileall -q '${REMOTE_DIR}'"; then
  echo "[deploy] 严重: 远端 compileall 失败！" >&2
  echo "[deploy] 一键回滚: ${ROLLBACK_CMD}" >&2
  exit 1
fi

if [[ "$RESTART" -eq 1 ]]; then
  echo "[deploy] 触发设备应用重启 ..."
  ssh "${SSH_OPTS[@]}" "$TARGET_HOST" \
    "set -e; trap 'rm -f /maixapp/auto_start.txt' EXIT; echo pinea_home > /maixapp/auto_start.txt; systemctl restart launcher.service"
  echo "[deploy] 已重启 launcher.service（临时 auto_start.txt 已清理）"
fi

echo "[deploy] 完成: 已同步到 ${TARGET_HOST}:${REMOTE_DIR}"
echo "[deploy] 备份路径: ${BACKUP_DIR}"
echo "[deploy] 一键回滚: ${ROLLBACK_CMD}"
