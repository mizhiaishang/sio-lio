#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

pass=0
warn=0
fail=0

ok() { printf '[OK] %s\n' "$*"; pass=$((pass + 1)); }
note() { printf '[WARN] %s\n' "$*"; warn=$((warn + 1)); }
bad() { printf '[FAIL] %s\n' "$*"; fail=$((fail + 1)); }

check_file() {
  local path="$1"
  [[ -e "${path}" ]] && ok "${path}" || bad "missing ${path}"
}

check_exec() {
  local path="$1"
  [[ -x "${path}" ]] && ok "${path}" || bad "not executable or missing ${path}"
}

check_cmd() {
  local name="$1"
  command -v "${name}" >/dev/null 2>&1 && ok "command ${name}" || bad "missing command ${name}"
}

printf 'worktree=%s\n' "${WORKTREE_ROOT}"

bash "${WORKTREE_ROOT}/scripts/prepare_local_paths.sh" || bad "prepare_local_paths failed"

if [[ -f /opt/ros/noetic/setup.bash ]]; then
  set +u
  # shellcheck disable=SC1091
  source /opt/ros/noetic/setup.bash
  set -u
fi
if [[ -f /usr/share/gazebo-11/setup.bash ]]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/share/gazebo-11/setup.bash
  set -u
fi

check_file "${WORKTREE_ROOT}/README.md"
check_file "${WORKTREE_ROOT}/configs/runtime/runtime.env"
if [[ -e "${WORKTREE_ROOT}/configs/vnc/passwd" ]]; then
  ok "${WORKTREE_ROOT}/configs/vnc/passwd"
else
  note "missing ${WORKTREE_ROOT}/configs/vnc/passwd; create it with x11vnc -storepasswd before VNC use"
fi
check_file "${WORKTREE_ROOT}/assets/gazebo_office_dataset/extracted/service.world"
check_file "${WORKTREE_ROOT}/workspaces/gazebo_office_validation/nonlight_models/smart_car/model.sdf"
check_file "${WORKTREE_ROOT}/workspaces/gazebo_office_validation/planning/office_patrol_route_move_base_executable.yaml"
check_file "${WORKTREE_ROOT}/src/semantic_lio_fusion/package.xml"
check_file "${WORKTREE_ROOT}/src/semantic_lio_fusion/tools/run_mapping_semantic_planning_demo.sh"
for dep_path in \
  "${WORKTREE_ROOT}/deps/Grounded-Segment-Anything/groundingdino_swint_ogc.pth" \
  "${WORKTREE_ROOT}/deps/Grounded-Segment-Anything/sam_vit_h_4b8939.pth" \
  "${WORKTREE_ROOT}/deps/conceptgraph_weights/open_clip_pytorch_model.bin"; do
  if [[ -e "${dep_path}" ]]; then
    ok "${dep_path}"
  else
    note "missing ${dep_path}; GitHub source checkout needs local model/dependency restore"
  fi
done
check_file "${WORKTREE_ROOT}/openclaw/package.json"
if [[ -e "${WORKTREE_ROOT}/openclaw/.openclaw/openclaw.json" ]]; then
  ok "${WORKTREE_ROOT}/openclaw/.openclaw/openclaw.json"
else
  note "missing ${WORKTREE_ROOT}/openclaw/.openclaw/openclaw.json; initialize OpenClaw/QQBot local state before QQ input"
fi

check_exec "${WORKTREE_ROOT}/scripts/restart_all.sh"
check_exec "${WORKTREE_ROOT}/scripts/verify_runtime.sh"
check_exec "${WORKTREE_ROOT}/openclaw/bin/openclaw"
if [[ -x "${WORKTREE_ROOT}/deps/micromamba-bin/micromamba" ]]; then
  ok "${WORKTREE_ROOT}/deps/micromamba-bin/micromamba"
else
  note "missing executable ${WORKTREE_ROOT}/deps/micromamba-bin/micromamba; restore deps before ConceptGraph runtime"
fi

check_cmd bash
check_cmd python3
check_cmd node
check_cmd npm
check_cmd roslaunch
check_cmd roscore
check_cmd gazebo
check_cmd gzserver
check_cmd Xvfb
check_cmd x11vnc
check_cmd openbox

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi >/dev/null 2>&1 && ok "nvidia-smi" || note "nvidia-smi exists but cannot query GPU"
else
  note "nvidia-smi not found; CPU-only mode will be too slow for Grounded-SAM/ConceptGraph"
fi

if [[ -f /opt/ros/noetic/setup.bash ]]; then
  ok "/opt/ros/noetic/setup.bash"
else
  bad "ROS Noetic setup not found at /opt/ros/noetic/setup.bash"
fi

if [[ -f /usr/share/gazebo-11/setup.bash ]]; then
  ok "/usr/share/gazebo-11/setup.bash"
else
  bad "Gazebo 11 setup not found at /usr/share/gazebo-11/setup.bash"
fi

python3 -m py_compile \
  "${WORKTREE_ROOT}/src/semantic_lio_fusion/ros/scripts/autonomous_search_node.py" \
  "${WORKTREE_ROOT}/src/semantic_lio_fusion/ros/scripts/online_semantic_observer.py" \
  "${WORKTREE_ROOT}/src/semantic_lio_fusion/ros/scripts/lightweight_scan_mapper.py" \
  "${WORKTREE_ROOT}/src/semantic_lio_fusion/semantic_lio_fusion/perception/grounded_sam_service.py" \
  >/dev/null 2>&1 && ok "python syntax check" || bad "python syntax check failed"

bash -n \
  "${WORKTREE_ROOT}/scripts/start_all.sh" \
  "${WORKTREE_ROOT}/scripts/restart_all.sh" \
  "${WORKTREE_ROOT}/scripts/stop_all.sh" \
  "${WORKTREE_ROOT}/src/semantic_lio_fusion/tools/run_mapping_semantic_planning_demo.sh" \
  >/dev/null 2>&1 && ok "shell syntax check" || bad "shell syntax check failed"

printf 'summary: ok=%d warn=%d fail=%d\n' "${pass}" "${warn}" "${fail}"
exit "${fail}"
