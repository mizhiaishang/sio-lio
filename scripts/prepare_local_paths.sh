#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
OPENCLAW_CONFIG="${OPENCLAW_CONFIG:-${WORKTREE_ROOT}/openclaw/.openclaw/openclaw.json}"

mkdir -p \
  "${WORKTREE_ROOT}/runtime/logs" \
  "${WORKTREE_ROOT}/runtime/cache" \
  "${WORKTREE_ROOT}/remote-desktop/logs" \
  "${WORKTREE_ROOT}/workspaces/gazebo_office_validation/runtime_logs" \
  "${WORKTREE_ROOT}/workspaces/gazebo_office_validation/autonomous_search_logs/latest" \
  "${WORKTREE_ROOT}/workspaces/gazebo_office_validation/conceptgraph_native_online/runs"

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
    prompt = prompt.replace(
        "/zhuanyi/WMNavigation_Worktree/docs/handoff/HANDOFF_2026-05-04.md",
        str(root / "docs" / "MIGRATION_PACKAGE_GUIDE.md"),
    )
    prompt = prompt.replace("/zhuanyi/WMNavigation_Worktree", str(root))
    prompt = prompt.replace("/root/jingsaiwenjianjia", str(root))
    prompt = prompt.replace("/root/Downloads/WMNavigation", str(root))
    qqbot["systemPrompt"] = prompt

tmp = config_path.with_name(config_path.name + f".tmp.{os.getpid()}")
tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
tmp.replace(config_path)
PY
fi

if [[ -x "${WORKTREE_ROOT}/deps/micromamba-bin/micromamba" ]]; then
  chmod +x "${WORKTREE_ROOT}/deps/micromamba-bin/micromamba" || true
fi

find "${WORKTREE_ROOT}/scripts" "${WORKTREE_ROOT}/src/semantic_lio_fusion/tools" -maxdepth 1 -type f -name '*.sh' -exec chmod +x {} \;
