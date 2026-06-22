#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

set +u
source /opt/ros/noetic/setup.bash
set -u
export PATH="/usr/bin:/bin:${PATH}"
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://127.0.0.1:11311}"
export ROS_IP="${ROS_IP:-127.0.0.1}"
export ROS_HOSTNAME="${ROS_HOSTNAME:-127.0.0.1}"

ss -ltnp | rg '(:5903|:5904|:11311|:11345|:8765|:18789)' || true
timeout 5 rostopic echo -n 1 /semantic_lio_fusion/search_status || true

if [[ -x "${WORKTREE_ROOT}/openclaw/bin/openclaw" ]]; then
  cd "${WORKTREE_ROOT}/openclaw"
  ./bin/openclaw channels status --probe || true
fi
