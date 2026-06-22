#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
"${WORKTREE_ROOT}/scripts/stop_all.sh" --include-openclaw || true
sleep 2
exec "${WORKTREE_ROOT}/scripts/start_all.sh"
