#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

python3 - "$$" "${BASHPID:-$$}" <<'PY'
import os
import signal
import subprocess
import sys
import time

explicit_keep = {
    int(value)
    for value in sys.argv[1:]
    if str(value).isdigit()
}
patterns = [
    "run_mapping_semantic_planning_demo.sh",
    "run_gazebo_office_object_search_test.sh",
    "run_gazebo_office_full_patrol_test.sh",
    "run_unknown_environment_full_test.sh",
    "run_unknown_environment_dynamic_patrol_test.sh",
    "roslaunch semantic_lio_fusion",
    "online_semantic_observer.py",
    "autonomous_search_node.py",
    "openclaw_qqbot_instruction_bridge.py",
    "mapping_semantic_planning_dashboard.py",
    "bt_llm_feedback_dashboard.py",
    "grounded_sam_service",
    "run_grounded_sam_perception_service.sh",
    "conceptgraph_native_online",
    "generate_gsa_results.py",
    "generate_cfslam_results.py",
    "generate_scenegraph.py",
    "gzserver",
    "gzclient",
    "rosmaster --core -p 11311",
    "/opt/ros/noetic/bin/roscore",
    "/opt/ros/noetic/lib/rosout/rosout",
    "smart_car_velocity_controller.py",
    "scan_to_8line_cloud.py",
    "gazebo_model_state_pose_bridge.py",
    "/opt/ros/noetic/lib/move_base/move_base",
    "x11vnc",
    "Xvfb :3",
    "Xvfb :4",
    "Xtigervnc :3",
    "Xtigervnc :4",
]

self_pid = os.getpid()
parents = {}
rows = []
out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,args="], text=True, errors="ignore")
for line in out.splitlines():
    parts = line.strip().split(None, 2)
    if len(parts) != 3:
        continue
    pid = int(parts[0])
    ppid = int(parts[1])
    args = parts[2]
    parents[pid] = ppid
    rows.append((pid, args))

keep = {self_pid, os.getppid(), *explicit_keep}
pid = self_pid
while pid in parents:
    pid = parents[pid]
    if pid <= 1:
        break
    keep.add(pid)

pids = []
for pid, args in rows:
    if pid in keep:
        continue
    if "scripts/stop_all.sh" in args or "scripts/restart_all.sh" in args or "scripts/start_detached.sh" in args:
        continue
    if any(pattern in args for pattern in patterns):
        pids.append(pid)

for pid in pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except Exception:
        pass
time.sleep(1.5)
for pid in pids:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue
    try:
        os.kill(pid, signal.SIGKILL)
    except Exception:
        pass

if pids:
    print("stopped", sorted(pids))
PY

if [[ "${1:-}" == "--include-openclaw" && -x "${WORKTREE_ROOT}/openclaw/bin/stop-gateway" ]]; then
  cd "${WORKTREE_ROOT}/openclaw"
  ./bin/stop-gateway || true
fi
