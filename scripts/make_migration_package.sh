#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PACKAGE_DIR="${PACKAGE_DIR:-$(dirname "${WORKTREE_ROOT}")}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
ZIP_PATH="${ZIP_PATH:-${PACKAGE_DIR}/WMNavigation_Worktree_migration_${STAMP}.zip}"
ZIP_COMPRESSION_LEVEL="${ZIP_COMPRESSION_LEVEL:-0}"

cd "$(dirname "${WORKTREE_ROOT}")"
ROOT_NAME="$(basename "${WORKTREE_ROOT}")"

bash "${WORKTREE_ROOT}/scripts/prepare_local_paths.sh"

rm -f "${ZIP_PATH}"
zip -r -q "-${ZIP_COMPRESSION_LEVEL}" -y "${ZIP_PATH}" "${ROOT_NAME}" \
  -x "${ROOT_NAME}/runtime/logs/*" \
  -x "${ROOT_NAME}/runtime/cache/*" \
  -x "${ROOT_NAME}/remote-desktop/logs/*" \
  -x "${ROOT_NAME}/workspaces/gazebo_office_validation/runtime_logs/*" \
  -x "${ROOT_NAME}/workspaces/gazebo_office_validation/autonomous_search_logs/latest/*" \
  -x "${ROOT_NAME}/workspaces/gazebo_office_validation/conceptgraph_native_online/runs/*" \
  -x "${ROOT_NAME}/openclaw/.openclaw/logs/*" \
  -x "${ROOT_NAME}/openclaw/.openclaw/openclaw.json.bak*" \
  -x "${ROOT_NAME}/openclaw/.openclaw/openclaw.json.last-good" \
  -x "${ROOT_NAME}/openclaw/.openclaw/agents/main/sessions/*" \
  -x "${ROOT_NAME}/openclaw/.openclaw/tasks/*.sqlite-wal" \
  -x "${ROOT_NAME}/openclaw/.openclaw/tasks/*.sqlite-shm" \
  -x "${ROOT_NAME}/openclaw/.openclaw/flows/*.sqlite-wal" \
  -x "${ROOT_NAME}/openclaw/.openclaw/flows/*.sqlite-shm" \
  -x "${ROOT_NAME}/openclaw/.openclaw/gateway.pid" \
  -x "${ROOT_NAME}/openclaw/.openclaw/gateway-child.pid" \
  -x "${ROOT_NAME}/**/__pycache__/*" \
  -x "${ROOT_NAME}/**/*.pyc" \
  -x "${ROOT_NAME}/**/.pytest_cache/*" \
  -x "${ROOT_NAME}/**/.DS_Store"

printf '%s\n' "${ZIP_PATH}"
