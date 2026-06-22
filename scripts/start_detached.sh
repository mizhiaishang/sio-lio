#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
LOG_DIR="${WORKTREE_ROOT}/runtime/logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_FILE:-${LOG_DIR}/detached_start_$(date +%Y%m%d_%H%M%S).log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/detached_start.pid}"

cd "${WORKTREE_ROOT}"

setsid bash -lc "cd '${WORKTREE_ROOT}' && exec bash scripts/restart_all.sh" >"${LOG_FILE}" 2>&1 < /dev/null &
pid="$!"
printf '%s\n' "${pid}" >"${PID_FILE}"

echo "detached_start_pid=${pid}"
echo "log=${LOG_FILE}"
