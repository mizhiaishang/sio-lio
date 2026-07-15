#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
source "${WORKTREE_ROOT}/configs/runtime/runtime.env"

mkdir -p \
  "${WORKTREE_ROOT}/runtime/logs" \
  "${WORKTREE_ROOT}/runtime/cache" \
  "${REMOTE_DESKTOP_ROOT}/logs" \
  "${OFFICE_WS}/runtime_logs" \
  "${OFFICE_WS}/autonomous_search_logs/latest" \
  "${OFFICE_WS}/conceptgraph_native_online/runs"

OPENCLAW_CONFIG="${OPENCLAW_CONFIG:-${OPENCLAW_ROOT}/.openclaw/openclaw.json}"
if [[ -f "${OPENCLAW_CONFIG}" ]]; then
  python3 - "${WORKTREE_ROOT}" "${OPENCLAW_CONFIG}" <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
config_path = Path(sys.argv[2])
data = json.loads(config_path.read_text(encoding="utf-8"))
agents = data.setdefault("agents", {})
defaults = agents.setdefault("defaults", {})
defaults["workspace"] = str(root / "openclaw" / ".openclaw" / "workspace")
channels = data.get("channels") or {}
qqbot = channels.get("qqbot") or {}
prompt = qqbot.get("systemPrompt")
if isinstance(prompt, str):
    prompt = prompt.replace("/zhuanyi/WMNavigation_Worktree", str(root))
    prompt = prompt.replace("/root/jingsaiwenjianjia", str(root))
    prompt = prompt.replace("/root/Downloads/WMNavigation", str(root))
    qqbot["systemPrompt"] = prompt
tmp = config_path.with_name(config_path.name + f".tmp.{os.getpid()}")
tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
tmp.replace(config_path)
PY
fi

chmod +x "${WORKTREE_ROOT}/deps/micromamba-bin/micromamba" 2>/dev/null || true
find "${WORKTREE_ROOT}/src/semantic_lio_fusion/tools" -maxdepth 1 -type f -name '*.sh' -exec chmod +x {} \;

if [[ -x "${OPENCLAW_ROOT}/bin/start-gateway" ]]; then
  cd "${OPENCLAW_ROOT}"
  nohup ./bin/start-gateway >"${WORKTREE_ROOT}/runtime/logs/openclaw_gateway.log" 2>&1 &
fi

rm -f /tmp/openclaw_qqbot_instruction_bridge_seen.json

cd "${PKG}"
exec bash tools/run_mapping_semantic_planning_demo.sh
