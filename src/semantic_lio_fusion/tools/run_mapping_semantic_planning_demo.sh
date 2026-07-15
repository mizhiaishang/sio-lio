#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_ROOT="${WORKTREE_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
PKG="${PKG:-${WORKTREE_ROOT}/src/semantic_lio_fusion}"
ROS2_INSTALL="${ROS2_INSTALL:-${WORKTREE_ROOT}/install_ros2}"
OFFICE_WS="${OFFICE_WS:-${WORKTREE_ROOT}/workspaces/gazebo_office_validation}"
REMOTE_DESKTOP_ROOT="${REMOTE_DESKTOP_ROOT:-${WORKTREE_ROOT}/remote-desktop}"
OPENCLAW_ROOT="${OPENCLAW_ROOT:-${WORKTREE_ROOT}/openclaw}"
EXTERNAL_DEPS_ROOT="${EXTERNAL_DEPS_ROOT:-${WORKTREE_ROOT}/deps}"
LOG_DIR="${LOG_DIR:-${OFFICE_WS}/runtime_logs/mapping_semantic_planning_demo}"
PID_FILE="${PID_FILE:-${OFFICE_WS}/runtime_logs/run_mapping_semantic_planning_demo.pid}"

GAZEBO_OFFICE_DATASET_ROOT="${GAZEBO_OFFICE_DATASET_ROOT:-${WORKTREE_ROOT}/assets/gazebo_office_dataset}"
GAZEBO_OFFICE_EXTRACTED_DIR="${GAZEBO_OFFICE_EXTRACTED_DIR:-${GAZEBO_OFFICE_DATASET_ROOT}/extracted}"
WORLD_FILE="${WORLD_FILE:-${GAZEBO_OFFICE_EXTRACTED_DIR}/service.world}"
SMART_CAR_MODEL="${SMART_CAR_MODEL:-${OFFICE_WS}/nonlight_models/smart_car/model.sdf}"
SMART_CAR_SOURCE_MODEL="${SMART_CAR_SOURCE_MODEL:-${SMART_CAR_MODEL}}"
SMART_CAR_START_X="${SMART_CAR_START_X:-0.0}"
SMART_CAR_START_Y="${SMART_CAR_START_Y:-0.8}"
SMART_CAR_START_Z="${SMART_CAR_START_Z:-0.0}"
SMART_CAR_START_YAW="${SMART_CAR_START_YAW:-0.0}"
SMART_CAR_SPAWN_TIMEOUT_SEC="${SMART_CAR_SPAWN_TIMEOUT_SEC:-90}"

POINTCLOUD_TOPIC="${POINTCLOUD_TOPIC:-/smart_car/lidar_8line/points}"
SCAN_TO_8LINE_INPUT_TOPIC="${SCAN_TO_8LINE_INPUT_TOPIC:-/smart_car/scan}"
SCAN_TO_8LINE_OUTPUT_TOPIC="${SCAN_TO_8LINE_OUTPUT_TOPIC:-${POINTCLOUD_TOPIC}}"
SCAN_TO_8LINE_ALIAS_TOPIC="${SCAN_TO_8LINE_ALIAS_TOPIC:-}"
SCAN_TO_8LINE_N_SCAN="${SCAN_TO_8LINE_N_SCAN:-8}"
SCAN_TO_8LINE_PLANAR_Z="${SCAN_TO_8LINE_PLANAR_Z:-true}"
SCAN_TO_8LINE_Z_STEP="${SCAN_TO_8LINE_Z_STEP:-0.0}"
SCAN_TO_8LINE_DROP_MAX_RANGE_POINTS="${SCAN_TO_8LINE_DROP_MAX_RANGE_POINTS:-true}"
SCAN_TO_8LINE_MAX_RANGE_MARGIN="${SCAN_TO_8LINE_MAX_RANGE_MARGIN:-0.05}"
SCAN_TO_8LINE_RANGE_NOISE="${SCAN_TO_8LINE_RANGE_NOISE:-0.0}"

DISPLAY_NUM="${DISPLAY_NUM:-3}"
DISPLAY=":${DISPLAY_NUM}"
VNC_PORT="${VNC_PORT:-590${DISPLAY_NUM}}"
VNC_LISTEN_HOST="${VNC_LISTEN_HOST:-0.0.0.0}"
VNC_PASSWORD_FILE="${VNC_PASSWORD_FILE:-${WORKTREE_ROOT}/configs/vnc/passwd}"
VNC_GEOMETRY="${VNC_GEOMETRY:-2000x1280}"
DASHBOARD_SCRIPT="${DASHBOARD_SCRIPT:-${PKG}/ros/scripts/mapping_semantic_planning_dashboard.py}"

BT_LLM_FEEDBACK_DISPLAY="${BT_LLM_FEEDBACK_DISPLAY:-:4}"
BT_LLM_FEEDBACK_DISPLAY_NUM="${BT_LLM_FEEDBACK_DISPLAY#:}"
BT_LLM_FEEDBACK_VNC_PORT="${BT_LLM_FEEDBACK_VNC_PORT:-590${BT_LLM_FEEDBACK_DISPLAY_NUM}}"
BT_LLM_FEEDBACK_VNC_LISTEN_HOST="${BT_LLM_FEEDBACK_VNC_LISTEN_HOST:-0.0.0.0}"
BT_LLM_FEEDBACK_VNC_PASSWORD_FILE="${BT_LLM_FEEDBACK_VNC_PASSWORD_FILE:-${VNC_PASSWORD_FILE}}"
BT_LLM_FEEDBACK_GEOMETRY="${BT_LLM_FEEDBACK_GEOMETRY:-800x1280}"
BT_LLM_FEEDBACK_WINDOW_TITLE="${BT_LLM_FEEDBACK_WINDOW_TITLE:-BT + LLM Feedback Dashboard}"
BT_LLM_FEEDBACK_DASHBOARD_SCRIPT="${BT_LLM_FEEDBACK_DASHBOARD_SCRIPT:-${PKG}/ros/scripts/bt_llm_feedback_dashboard.py}"

SCENE_STORE="${SCENE_STORE:-${OFFICE_WS}/semantic_lio_store/scene_graph}"
INITIAL_OCCUPANCY_MAP="${INITIAL_OCCUPANCY_MAP:-}"
START_ONLINE_SEMANTIC_OBSERVER="${START_ONLINE_SEMANTIC_OBSERVER:-true}"

ONLINE_SEMANTIC_OBSERVER_INTERVAL_SEC="${ONLINE_SEMANTIC_OBSERVER_INTERVAL_SEC:-2.0}"
ONLINE_SEMANTIC_OBSERVER_SEGMENTATION_INTERVAL_SEC="${ONLINE_SEMANTIC_OBSERVER_SEGMENTATION_INTERVAL_SEC:-12.0}"
ONLINE_SEMANTIC_OBSERVER_FORCE_SEGMENTATION_EVERY_FRAME="${ONLINE_SEMANTIC_OBSERVER_FORCE_SEGMENTATION_EVERY_FRAME:-false}"
ONLINE_SEMANTIC_OBSERVER_SEGMENTATION_FIRST_FRAME="${ONLINE_SEMANTIC_OBSERVER_SEGMENTATION_FIRST_FRAME:-false}"
ONLINE_SEMANTIC_OBSERVER_BBOX_MIN_CONFIDENCE="${ONLINE_SEMANTIC_OBSERVER_BBOX_MIN_CONFIDENCE:-0.50}"
ONLINE_SEMANTIC_OBSERVER_DEPTH_MAX_M="${ONLINE_SEMANTIC_OBSERVER_DEPTH_MAX_M:-30.0}"
ONLINE_SEMANTIC_OBSERVER_ENV_FILE="${ONLINE_SEMANTIC_OBSERVER_ENV_FILE:-${EXTERNAL_DEPS_ROOT}/conceptgraph/env_vars.semantic_lio.bash}"
ONLINE_SEMANTIC_OBSERVER_LOG_DIR="${ONLINE_SEMANTIC_OBSERVER_LOG_DIR:-${OFFICE_WS}/runtime_logs/online_semantic_observer}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_PATH="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_PATH:-${EXTERNAL_DEPS_ROOT}/Grounded-Segment-Anything}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_USE_SERVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_USE_SERVICE:-true}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SERVICE_URL="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SERVICE_URL:-http://127.0.0.1:8765}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_BOX_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_BOX_THRESHOLD:-0.50}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_TEXT_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_TEXT_THRESHOLD:-0.25}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_NMS_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_NMS_THRESHOLD:-0.50}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_DINO_DEVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_DINO_DEVICE:-cuda}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SAM_DEVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SAM_DEVICE:-cuda}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_CLIP_DEVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_CLIP_DEVICE:-cuda}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_ENABLE_SAM="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_ENABLE_SAM:-true}"
ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_WARMUP="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_WARMUP:-true}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_BUILD_SCENEGRAPH="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_BUILD_SCENEGRAPH:-true}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_LIVE_DETECTION="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_LIVE_DETECTION:-true}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_MIN_KEYFRAMES="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_MIN_KEYFRAMES:-6}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_RUN_EVERY_KEYFRAMES="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_RUN_EVERY_KEYFRAMES:-1}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_MASK_CONF_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_MASK_CONF_THRESHOLD:-0.20}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_TIMEOUT_SEC="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_TIMEOUT_SEC:-1200.0}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_PRECOMPUTE_DETECTIONS_WITH_SERVICE="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_PRECOMPUTE_DETECTIONS_WITH_SERVICE:-true}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_DETECTION_SERVICE_TIMEOUT_SEC="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_DETECTION_SERVICE_TIMEOUT_SEC:-120.0}"
ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_SCENEGRAPH_TIMEOUT_SEC="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_SCENEGRAPH_TIMEOUT_SEC:-1800.0}"
GROUNDED_SAM_SERVICE_PORT="${GROUNDED_SAM_SERVICE_PORT:-8765}"

START_AUTONOMOUS_SEARCH="${START_AUTONOMOUS_SEARCH:-true}"
AUTONOMOUS_SEARCH_INSTRUCTION="${AUTONOMOUS_SEARCH_INSTRUCTION:-}"
AUTONOMOUS_SEARCH_GOAL="${AUTONOMOUS_SEARCH_GOAL:-printer}"
AUTONOMOUS_SEARCH_WAIT_FOR_RUNTIME_INSTRUCTION="${AUTONOMOUS_SEARCH_WAIT_FOR_RUNTIME_INSTRUCTION:-true}"
AUTONOMOUS_SEARCH_EXECUTE="${AUTONOMOUS_SEARCH_EXECUTE:-true}"
AUTONOMOUS_SEARCH_VERIFY="${AUTONOMOUS_SEARCH_VERIFY:-true}"
AUTONOMOUS_SEARCH_REASONER_TYPE="${AUTONOMOUS_SEARCH_REASONER_TYPE:-conceptgraph_native_vlm}"
AUTONOMOUS_SEARCH_VERIFICATION_TYPE="${AUTONOMOUS_SEARCH_VERIFICATION_TYPE:-vlm}"
AUTONOMOUS_SEARCH_LOG_DIR="${AUTONOMOUS_SEARCH_LOG_DIR:-${OFFICE_WS}/autonomous_search_logs/latest}"
AUTONOMOUS_SEARCH_LLM_MODEL="${AUTONOMOUS_SEARCH_LLM_MODEL:-glm-5.1}"
AUTONOMOUS_SEARCH_VLM_MODEL="${AUTONOMOUS_SEARCH_VLM_MODEL:-qwen3-vl-235b-a22b-instruct}"
AUTONOMOUS_SEARCH_API_BASE="${AUTONOMOUS_SEARCH_API_BASE:-https://cloud.infini-ai.com/maas/v1}"
AUTONOMOUS_SEARCH_TASK_MAX_NAVIGATION_FAILURES="${AUTONOMOUS_SEARCH_TASK_MAX_NAVIGATION_FAILURES:-6}"
AUTONOMOUS_SEARCH_TASK_MAX_VERIFICATION_FAILURES="${AUTONOMOUS_SEARCH_TASK_MAX_VERIFICATION_FAILURES:-4}"
AUTONOMOUS_SEARCH_TASK_MAX_TOTAL_TICKS="${AUTONOMOUS_SEARCH_TASK_MAX_TOTAL_TICKS:-0}"
AUTONOMOUS_SEARCH_TASK_MAX_RUNTIME_SEC="${AUTONOMOUS_SEARCH_TASK_MAX_RUNTIME_SEC:-0.0}"
AUTONOMOUS_SEARCH_AUTO_PATROL_ENABLED="${AUTONOMOUS_SEARCH_AUTO_PATROL_ENABLED:-true}"
START_OPENCLAW_QQBOT_INSTRUCTION_BRIDGE="${START_OPENCLAW_QQBOT_INSTRUCTION_BRIDGE:-true}"
OPENCLAW_QQBOT_SESSIONS_DIR="${OPENCLAW_QQBOT_SESSIONS_DIR:-${OPENCLAW_ROOT}/.openclaw/agents/main/sessions}"
OPENCLAW_QQBOT_BRIDGE_STATE_PATH="${OPENCLAW_QQBOT_BRIDGE_STATE_PATH:-/tmp/openclaw_qqbot_instruction_bridge_seen.json}"
OPENCLAW_QQBOT_BRIDGE_REQUIRE_PREFIX="${OPENCLAW_QQBOT_BRIDGE_REQUIRE_PREFIX:-false}"

SEND_DEMO_GOAL="${SEND_DEMO_GOAL:-false}"
DEMO_GOAL_X="${DEMO_GOAL_X:-6.2}"
DEMO_GOAL_Y="${DEMO_GOAL_Y:-8.7}"
DEMO_GOAL_YAW="${DEMO_GOAL_YAW:-0.0}"

mkdir -p "${LOG_DIR}" "${REMOTE_DESKTOP_ROOT}/logs" "${WORKTREE_ROOT}/runtime/logs"

set +u
source /opt/ros/humble/setup.bash
if [[ -f /usr/share/gazebo/setup.sh ]]; then
  source /usr/share/gazebo/setup.sh
elif [[ -f /usr/share/gazebo-11/setup.bash ]]; then
  source /usr/share/gazebo-11/setup.bash
fi
set -u
if [[ ! -f "${ROS2_INSTALL}/setup.bash" ]]; then
  log_build_dir="${WORKTREE_ROOT}/runtime/logs"
  mkdir -p "${log_build_dir}"
  (cd "${WORKTREE_ROOT}" && colcon --log-base log_ros2 build --base-paths "${PKG}" --build-base build_ros2 --install-base install_ros2) \
    >"${log_build_dir}/colcon_build_semantic_lio_fusion.log" 2>&1
fi
set +u
source "${ROS2_INSTALL}/setup.bash"
set -u
export PATH="/usr/bin:/bin:${PATH}"
export DISPLAY
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export GAZEBO_MASTER_URI="${GAZEBO_MASTER_URI:-http://127.0.0.1:11345}"
export QT_X11_NO_MITSHM=1
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export GAZEBO_MODEL_DATABASE_URI=""
export PYTHONPATH="${PKG}:${PYTHONPATH:-}"

WORLD_DIR="$(dirname "${WORLD_FILE}")"
export GAZEBO_MODEL_PATH="${WORLD_DIR}/models:${GAZEBO_MODEL_PATH:-}"
export GAZEBO_RESOURCE_PATH="${WORLD_DIR}:${GAZEBO_RESOURCE_PATH:-}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_DIR}/demo.log"
}

ensure_x11_vnc() {
  local display="$1"
  local display_num="${display#:}"
  local geometry="$2"
  local port="$3"
  local label="$4"
  if DISPLAY="${display}" xdpyinfo >/dev/null 2>&1; then
    log "${label} display ${display} is ready"
  else
    log "${label} display ${display} is not ready; starting Xvfb"
    rm -f "/tmp/.X${display_num}-lock" "/tmp/.X11-unix/X${display_num}" 2>/dev/null || true
    nohup Xvfb "${display}" -screen 0 "${geometry}x24" +extension GLX +render -noreset -ac \
      >"${REMOTE_DESKTOP_ROOT}/logs/xvfb-${display_num}.log" 2>&1 </dev/null &
    for _ in $(seq 1 20); do
      DISPLAY="${display}" xdpyinfo >/dev/null 2>&1 && break
      sleep 0.5
    done
    DISPLAY="${display}" xdpyinfo >/dev/null
    if command -v openbox >/dev/null 2>&1; then
      nohup env DISPLAY="${display}" openbox \
        >"${REMOTE_DESKTOP_ROOT}/logs/openbox-${display_num}.log" 2>&1 </dev/null &
    fi
  fi

  if command -v x11vnc >/dev/null 2>&1 && ! ss -ltn 2>/dev/null | rg -q "${port}\\b"; then
    log "starting ${label} x11vnc on ${VNC_LISTEN_HOST}:${port}"
    pkill -f "[x]11vnc .* -rfbport ${port}" 2>/dev/null || true
    sleep 1
    nohup x11vnc -display "${display}" -forever -shared -rfbauth "${VNC_PASSWORD_FILE}" \
      -listen "${VNC_LISTEN_HOST}" -rfbport "${port}" -noxdamage -repeat -xkb -cursor arrow \
      >"${REMOTE_DESKTOP_ROOT}/logs/x11vnc-${port}.log" 2>&1 </dev/null &
    sleep 2
  fi
  ss -ltn 2>/dev/null | rg -q "${port}\\b" && log "${label} x11vnc is listening on ${VNC_LISTEN_HOST}:${port}"
}

kill_matching() {
  python3 - "$@" <<'PY'
import os
import signal
import subprocess
import sys
import time

patterns = sys.argv[1:]
self_pid = os.getpid()
explicit_keep = {
    int(value)
    for value in os.environ.get("KILL_MATCHING_KEEP_PIDS", "").replace(",", " ").split()
    if value.isdigit()
}
rows = []
parents = {}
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
    print("killed", sorted(pids))
PY
}

cleanup_existing() {
  if [[ -f "${PID_FILE}" ]]; then
    local previous_pid=""
    previous_pid="$(tr -dc '0-9' < "${PID_FILE}" || true)"
    if [[ -n "${previous_pid}" && "${previous_pid}" != "$$" && "${previous_pid}" != "${BASHPID:-}" ]]; then
      kill "${previous_pid}" 2>/dev/null || true
      sleep 1
      kill -9 "${previous_pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
  fi
  log "stopping previous runtime processes"
  KILL_MATCHING_KEEP_PIDS="$$ ${BASHPID:-}" kill_matching \
    "run_mapping_semantic_planning_demo.sh" \
    "ros2 launch semantic_lio_fusion" \
    "online_semantic_observer.py" \
    "autonomous_search_node.py" \
    "openclaw_qqbot_instruction_bridge.py" \
    "execute_patrol_route.py" \
    "grounded_sam_service" \
    "run_grounded_sam_perception_service.sh" \
    "gazebo_model_state_pose_bridge.py" \
    "mapping_semantic_planning_dashboard.py" \
    "bt_llm_feedback_dashboard.py" \
    "scan_to_8line_cloud.py" \
    "smart_car_velocity_controller.py" \
    "/opt/ros/humble/lib/nav2_" \
    "controller_server" \
    "planner_server" \
    "bt_navigator" \
    "gzserver" \
    "gzclient" \
    "x11vnc" \
    "Xvfb :3" \
    "Xvfb :4" \
    "openbox"
}

wait_topic_once() {
  local topic="$1"
  local timeout_sec="$2"
  local deadline=$((SECONDS + timeout_sec))
  while [[ "${SECONDS}" -lt "${deadline}" ]]; do
    if timeout 2 ros2 topic echo --once "${topic}" >/dev/null 2>&1; then
      log "topic ready: ${topic}"
      return 0
    fi
    sleep 1
  done
  log "topic not ready: ${topic}"
  return 1
}

publish_zero_cmd_vel() {
  timeout 2 ros2 topic pub --rate 10 /smart_car/cmd_vel geometry_msgs/msg/Twist \
    '{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}' \
    >/dev/null 2>&1 || true
}

start_grounded_sam_service() {
  if [[ "${START_ONLINE_SEMANTIC_OBSERVER}" != "true" || "${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_USE_SERVICE}" != "true" ]]; then
    return 0
  fi
  log "starting Grounded-SAM perception service"
  GROUNDED_SAM_SERVICE_PORT="${GROUNDED_SAM_SERVICE_PORT}" \
  GSA_PATH="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_PATH}" \
  GROUNDED_SAM_BOX_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_BOX_THRESHOLD}" \
  GROUNDED_SAM_TEXT_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_TEXT_THRESHOLD}" \
  GROUNDED_SAM_NMS_THRESHOLD="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_NMS_THRESHOLD}" \
  GROUNDED_SAM_DINO_DEVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_DINO_DEVICE}" \
  GROUNDED_SAM_SAM_DEVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SAM_DEVICE}" \
  GROUNDED_SAM_CLIP_DEVICE="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_CLIP_DEVICE}" \
  GROUNDED_SAM_ENABLE_SAM="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_ENABLE_SAM}" \
  GROUNDED_SAM_WARMUP="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_WARMUP}" \
  "${PKG}/tools/run_grounded_sam_perception_service.sh" \
    >"${LOG_DIR}/grounded_sam_perception_service.log" 2>&1 &

  for _ in $(seq 1 90); do
    if python3 - "${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SERVICE_URL}" <<'PY' >/dev/null 2>&1; then
import json
import sys
import urllib.request

url = sys.argv[1].rstrip("/") + "/health"
with urllib.request.urlopen(url, timeout=2.0) as response:
    payload = json.loads(response.read().decode("utf-8"))
if not payload.get("ok"):
    raise SystemExit(1)
PY
      log "Grounded-SAM perception service ready"
      return 0
    fi
    sleep 2
  done
  log "Grounded-SAM perception service did not become ready; continuing for ROS-side diagnostics"
}

write_scene_graph() {
  log "initializing empty scene graph"
  rm -rf "${SCENE_STORE}"
  PYTHONPATH="${PKG}:${PYTHONPATH:-}" python3 "${PKG}/tools/write_empty_scene_graph.py" \
    --store-root "${SCENE_STORE}" \
    --graph-id "unknown_display_empty" \
    >"${LOG_DIR}/write_empty_scene_graph.log" 2>&1
}

send_goal() {
  if [[ "${SEND_DEMO_GOAL}" != "true" ]]; then
    return 0
  fi
  python3 - "${DEMO_GOAL_X}" "${DEMO_GOAL_Y}" "${DEMO_GOAL_YAW}" <<'PY'
import sys
import rclpy
import tf_transformations as tft
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose

x, y, yaw = map(float, sys.argv[1:4])
rclpy.init()
node = rclpy.create_node("mapping_semantic_planning_demo_goal")
client = ActionClient(node, NavigateToPose, "navigate_to_pose")
if not client.wait_for_server(timeout_sec=10.0):
    raise SystemExit("Nav2 navigate_to_pose action server is not available")
goal = NavigateToPose.Goal()
goal.pose.header.frame_id = "world"
goal.pose.header.stamp = node.get_clock().now().to_msg()
goal.pose.pose.position.x = x
goal.pose.pose.position.y = y
q = tft.quaternion_from_euler(0.0, 0.0, yaw)
goal.pose.pose.orientation.x, goal.pose.pose.orientation.y, goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = q
future = client.send_goal_async(goal)
rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
node.destroy_node()
rclpy.shutdown()
PY
}

main() {
  : >"${LOG_DIR}/demo.log"
  cleanup_existing
  printf '%s\n' "$$" > "${PID_FILE}"
  trap 'rm -f "${PID_FILE}"' EXIT

  ensure_x11_vnc "${DISPLAY}" "${VNC_GEOMETRY}" "${VNC_PORT}" "5903"
  ensure_x11_vnc "${BT_LLM_FEEDBACK_DISPLAY}" "${BT_LLM_FEEDBACK_GEOMETRY}" "${BT_LLM_FEEDBACK_VNC_PORT}" "5904"

  if [[ ! -f "${WORLD_FILE}" ]]; then
    log "Gazebo world file does not exist: ${WORLD_FILE}"
    return 1
  fi
  if [[ ! -d "${WORLD_DIR}/models" ]]; then
    log "Gazebo model directory does not exist: ${WORLD_DIR}/models"
    return 1
  fi

  log "starting Gazebo world: ${WORLD_FILE}"
  (
    cd "${WORLD_DIR}"
    exec setsid gzserver --verbose \
      -s libgazebo_ros_init.so \
      -s libgazebo_ros_factory.so \
      -s libgazebo_ros_state.so \
      "${WORLD_FILE}"
  ) >"${LOG_DIR}/gzserver.log" 2>&1 < /dev/null &
  wait_topic_once /clock 90

  log "spawning smart_car"
  python3 "${PKG}/tools/create_nonlight_smart_car_model.py" \
    --source "${SMART_CAR_SOURCE_MODEL}" \
    --output "${SMART_CAR_MODEL}" \
    --drive-mode sensor_only \
    --lidar-mode scan_only \
    >"${LOG_DIR}/smart_car_nonlight_model.txt" 2>&1
  timeout 5 ros2 service call /delete_entity gazebo_msgs/srv/DeleteEntity "{name: smart_car}" >/dev/null 2>&1 || true
  timeout "${SMART_CAR_SPAWN_TIMEOUT_SEC}" ros2 run gazebo_ros spawn_entity.py \
    -file "${SMART_CAR_MODEL}" \
    -entity smart_car \
    -x "${SMART_CAR_START_X}" \
    -y "${SMART_CAR_START_Y}" \
    -z "${SMART_CAR_START_Z}" \
    -Y "${SMART_CAR_START_YAW}" \
    >"${LOG_DIR}/smart_car_spawn.log" 2>&1

  log "starting sensor bridges"
  nohup "${PKG}/tools/run_with_respawn.sh" \
    --name gazebo_model_state_pose_bridge \
    --log "${LOG_DIR}/gazebo_model_state_pose_bridge.log" \
    -- \
    python3 "${PKG}/tools/gazebo_model_state_pose_bridge.py" \
      --model-name smart_car \
      --odom-topic /smart_car/odom \
      --world-frame world \
      --base-frame smart_car/base_link \
      --planar true \
      --ros-args -p use_sim_time:=true \
    >/dev/null 2>&1 &

  nohup "${PKG}/tools/run_with_respawn.sh" \
    --name smart_car_velocity_controller \
    --log "${LOG_DIR}/smart_car_velocity.log" \
    -- \
    env SMART_CAR_VELOCITY_CONTROLLER_PUBLISH_ODOM=false \
    python3 "${REMOTE_DESKTOP_ROOT}/smart_car_velocity_controller.py" \
    >/dev/null 2>&1 &

  nohup "${PKG}/tools/run_with_respawn.sh" \
    --name scan_to_8line_cloud \
    --log "${LOG_DIR}/scan_to_8line_cloud.log" \
    -- \
    python3 "${PKG}/ros/scripts/scan_to_8line_cloud.py" \
      --ros-args \
      -p use_sim_time:=true \
      -p input_topic:="${SCAN_TO_8LINE_INPUT_TOPIC}" \
      -p output_topic:="${SCAN_TO_8LINE_OUTPUT_TOPIC}" \
      -p alias_topic:="${SCAN_TO_8LINE_ALIAS_TOPIC}" \
      -p n_scan:="${SCAN_TO_8LINE_N_SCAN}" \
      -p planar_z:="${SCAN_TO_8LINE_PLANAR_Z}" \
      -p z_step:="${SCAN_TO_8LINE_Z_STEP}" \
      -p drop_max_range_points:="${SCAN_TO_8LINE_DROP_MAX_RANGE_POINTS}" \
      -p max_range_margin:="${SCAN_TO_8LINE_MAX_RANGE_MARGIN}" \
      -p range_noise:="${SCAN_TO_8LINE_RANGE_NOISE}" \
    >/dev/null 2>&1 &

  wait_topic_once /smart_car/odom 30
  wait_topic_once /smart_car/scan 30
  wait_topic_once "${POINTCLOUD_TOPIC}" 30

  write_scene_graph
  start_grounded_sam_service

  log "starting online grid, semantic map, Nav2, QQ bridge, and autonomous search"
  ros2 launch semantic_lio_fusion gazebo_semantic_search_runtime.launch.py \
    start_pointcloud_bev_navigation:=true \
    pointcloud_bev_global_map_topic:=/semantic_lio_fusion/lio_occupancy_grid \
    start_autonomous_search:="${START_AUTONOMOUS_SEARCH}" \
    autonomous_search_instruction:="${AUTONOMOUS_SEARCH_INSTRUCTION}" \
    autonomous_search_goal:="${AUTONOMOUS_SEARCH_GOAL}" \
    autonomous_search_wait_for_runtime_instruction:="${AUTONOMOUS_SEARCH_WAIT_FOR_RUNTIME_INSTRUCTION}" \
    autonomous_search_execute:="${AUTONOMOUS_SEARCH_EXECUTE}" \
    autonomous_search_verify:="${AUTONOMOUS_SEARCH_VERIFY}" \
    autonomous_search_reasoner_type:="${AUTONOMOUS_SEARCH_REASONER_TYPE}" \
    autonomous_search_verification_type:="${AUTONOMOUS_SEARCH_VERIFICATION_TYPE}" \
    autonomous_search_llm_env_file:="${ONLINE_SEMANTIC_OBSERVER_ENV_FILE}" \
    autonomous_search_vlm_env_file:="${ONLINE_SEMANTIC_OBSERVER_ENV_FILE}" \
    autonomous_search_llm_model:="${AUTONOMOUS_SEARCH_LLM_MODEL}" \
    autonomous_search_vlm_model:="${AUTONOMOUS_SEARCH_VLM_MODEL}" \
    autonomous_search_api_base:="${AUTONOMOUS_SEARCH_API_BASE}" \
    autonomous_search_task_max_navigation_failures:="${AUTONOMOUS_SEARCH_TASK_MAX_NAVIGATION_FAILURES}" \
    autonomous_search_task_max_verification_failures:="${AUTONOMOUS_SEARCH_TASK_MAX_VERIFICATION_FAILURES}" \
    autonomous_search_task_max_total_ticks:="${AUTONOMOUS_SEARCH_TASK_MAX_TOTAL_TICKS}" \
    autonomous_search_task_max_runtime_sec:="${AUTONOMOUS_SEARCH_TASK_MAX_RUNTIME_SEC}" \
    autonomous_search_auto_patrol_enabled:="${AUTONOMOUS_SEARCH_AUTO_PATROL_ENABLED}" \
    autonomous_search_log_dir:="${AUTONOMOUS_SEARCH_LOG_DIR}" \
    start_openclaw_qqbot_instruction_bridge:="${START_OPENCLAW_QQBOT_INSTRUCTION_BRIDGE}" \
    openclaw_qqbot_sessions_dir:="${OPENCLAW_QQBOT_SESSIONS_DIR}" \
    openclaw_qqbot_bridge_state_path:="${OPENCLAW_QQBOT_BRIDGE_STATE_PATH}" \
    openclaw_qqbot_bridge_require_prefix:="${OPENCLAW_QQBOT_BRIDGE_REQUIRE_PREFIX}" \
    start_online_semantic_observer:="${START_ONLINE_SEMANTIC_OBSERVER}" \
    online_semantic_observer_interval_sec:="${ONLINE_SEMANTIC_OBSERVER_INTERVAL_SEC}" \
    online_semantic_observer_segmentation_interval_sec:="${ONLINE_SEMANTIC_OBSERVER_SEGMENTATION_INTERVAL_SEC}" \
    online_semantic_observer_force_segmentation_every_frame:="${ONLINE_SEMANTIC_OBSERVER_FORCE_SEGMENTATION_EVERY_FRAME}" \
    online_semantic_observer_segmentation_first_frame:="${ONLINE_SEMANTIC_OBSERVER_SEGMENTATION_FIRST_FRAME}" \
    online_semantic_observer_bbox_min_confidence:="${ONLINE_SEMANTIC_OBSERVER_BBOX_MIN_CONFIDENCE}" \
    online_semantic_observer_depth_max_m:="${ONLINE_SEMANTIC_OBSERVER_DEPTH_MAX_M}" \
    online_semantic_observer_env_file:="${ONLINE_SEMANTIC_OBSERVER_ENV_FILE}" \
    online_semantic_observer_log_dir:="${ONLINE_SEMANTIC_OBSERVER_LOG_DIR}" \
    online_semantic_observer_grounded_sam_box_threshold:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_BOX_THRESHOLD}" \
    online_semantic_observer_grounded_sam_text_threshold:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_TEXT_THRESHOLD}" \
    online_semantic_observer_grounded_sam_nms_threshold:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_NMS_THRESHOLD}" \
    online_semantic_observer_grounded_sam_enable_sam:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_ENABLE_SAM}" \
    online_semantic_observer_grounded_sam_service_url:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SERVICE_URL}" \
    online_semantic_observer_conceptgraph_native_build_scenegraph:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_BUILD_SCENEGRAPH}" \
    online_semantic_observer_conceptgraph_native_live_detection:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_LIVE_DETECTION}" \
    online_semantic_observer_conceptgraph_native_min_keyframes:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_MIN_KEYFRAMES}" \
    online_semantic_observer_conceptgraph_native_run_every_keyframes:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_RUN_EVERY_KEYFRAMES}" \
    online_semantic_observer_conceptgraph_native_mask_conf_threshold:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_MASK_CONF_THRESHOLD}" \
    online_semantic_observer_conceptgraph_native_timeout_sec:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_TIMEOUT_SEC}" \
    online_semantic_observer_conceptgraph_native_precompute_detections_with_service:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_PRECOMPUTE_DETECTIONS_WITH_SERVICE}" \
    online_semantic_observer_conceptgraph_native_detection_service_url:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_SERVICE_URL}" \
    online_semantic_observer_conceptgraph_native_detection_service_timeout_sec:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_DETECTION_SERVICE_TIMEOUT_SEC}" \
    online_semantic_observer_conceptgraph_native_detection_service_box_threshold:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_BOX_THRESHOLD}" \
    online_semantic_observer_conceptgraph_native_detection_service_text_threshold:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_TEXT_THRESHOLD}" \
    online_semantic_observer_conceptgraph_native_detection_service_nms_threshold:="${ONLINE_SEMANTIC_OBSERVER_GROUNDED_SAM_NMS_THRESHOLD}" \
    online_semantic_observer_conceptgraph_native_detection_service_min_confidence:="${ONLINE_SEMANTIC_OBSERVER_BBOX_MIN_CONFIDENCE}" \
    online_semantic_observer_conceptgraph_native_scenegraph_timeout_sec:="${ONLINE_SEMANTIC_OBSERVER_CONCEPTGRAPH_NATIVE_SCENEGRAPH_TIMEOUT_SEC}" \
    scene_graph_store_root:="${SCENE_STORE}" \
    lightweight_scan_topic:="${SCAN_TO_8LINE_INPUT_TOPIC}" \
    initial_occupancy_map:="${INITIAL_OCCUPANCY_MAP}" \
    raytrace_free_space:=true \
    >"${LOG_DIR}/online_mapping_nav2.launch.log" 2>&1 &

  wait_topic_once /semantic_lio_fusion/lio_occupancy_grid 45
  wait_topic_once /semantic_lio_fusion/semantic_object_costmap 45
  wait_topic_once /semantic_lio_fusion/object_markers 45
  wait_topic_once /local_costmap/costmap 60

  DISPLAY="${DISPLAY}" \
  DASHBOARD_SEARCH_EVENTS_LOG="${AUTONOMOUS_SEARCH_LOG_DIR}/search_events.jsonl" \
    python3 "${DASHBOARD_SCRIPT}" >"${LOG_DIR}/mapping_semantic_planning_dashboard.log" 2>&1 &
  sleep 2
  DISPLAY="${DISPLAY}" wmctrl -r "Lightweight Mapping + ConceptGraph 实时地图" -e 0,0,27,1980,1035 2>/dev/null || true

  DISPLAY="${BT_LLM_FEEDBACK_DISPLAY}" \
    python3 "${BT_LLM_FEEDBACK_DASHBOARD_SCRIPT}" >"${LOG_DIR}/bt_llm_feedback_dashboard.log" 2>&1 &
  sleep 2
  DISPLAY="${BT_LLM_FEEDBACK_DISPLAY}" wmctrl -r "${BT_LLM_FEEDBACK_WINDOW_TITLE}" -e 0,0,0,800,1280 2>/dev/null || true

  send_goal
  log "runtime is ready: 5903 dashboard, 5904 BT/LLM dashboard, QQ instruction bridge waiting"
  while true; do
    sleep 5
  done
}

main "$@"
