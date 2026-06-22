#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
source "${WORKTREE_ROOT}/configs/runtime/runtime.env"
"${WORKTREE_ROOT}/scripts/prepare_local_paths.sh"

mkdir -p "${WORKTREE_ROOT}/runtime/logs" "${REMOTE_DESKTOP_ROOT}/logs" "${OFFICE_WS}/runtime_logs"

if [[ -x "${OPENCLAW_ROOT}/bin/start-gateway" ]]; then
  cd "${OPENCLAW_ROOT}"
  nohup ./bin/start-gateway >"${WORKTREE_ROOT}/runtime/logs/openclaw_gateway.log" 2>&1 &
fi

rm -f /tmp/openclaw_qqbot_instruction_bridge_seen.json

cd "${PKG}"
exec bash tools/run_mapping_semantic_planning_demo.sh
