from __future__ import annotations

import json
import math
import threading
from typing import Iterable, List, Optional, Tuple

import numpy as np

from semantic_lio_fusion.navigation.search_controller import RobotAdapter
from semantic_lio_fusion.navigation.world_model import NavigationGoal, Pose2D, SemanticObject2D, WorldModel


class ROS1WorldModelBridge:
    """ROS1 subscriber bridge that updates the semantic_lio_fusion WorldModel."""

    def __init__(
        self,
        world: WorldModel,
        occupancy_topic: str,
        odom_topic: str,
        semantic_json_topic: str,
        marker_topic: str,
        use_marker_semantics: bool = True,
    ):
        import rospy
        from nav_msgs.msg import OccupancyGrid, Odometry
        from std_msgs.msg import String
        from visualization_msgs.msg import MarkerArray

        self.rospy = rospy
        self.world = world
        self.lock = threading.RLock()
        self.occupancy_sub = rospy.Subscriber(occupancy_topic, OccupancyGrid, self._on_occupancy, queue_size=1)
        self.odom_sub = rospy.Subscriber(odom_topic, Odometry, self._on_odom, queue_size=5)
        self.semantic_json_sub = rospy.Subscriber(semantic_json_topic, String, self._on_semantic_json, queue_size=5)
        self.marker_sub = None
        if use_marker_semantics:
            self.marker_sub = rospy.Subscriber(marker_topic, MarkerArray, self._on_marker_array, queue_size=2)

    def _on_occupancy(self, msg) -> None:
        width = int(msg.info.width)
        height = int(msg.info.height)
        if width <= 0 or height <= 0:
            return
        grid = np.asarray(msg.data, dtype=np.int16).reshape((height, width))
        origin = (float(msg.info.origin.position.x), float(msg.info.origin.position.y))
        with self.lock:
            self.world.update_occupancy_grid(grid, resolution=float(msg.info.resolution), origin=origin)

    def _on_odom(self, msg) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        with self.lock:
            self.world.update_pose(Pose2D(float(p.x), float(p.y), yaw, timestamp=msg.header.stamp.to_sec()))

    def _on_semantic_json(self, msg) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        objects = parse_semantic_payload(payload)
        graph_version = str(payload.get("graph_version") or "") if isinstance(payload, dict) else ""
        with self.lock:
            self.world.add_semantic_objects(objects, graph_version=graph_version)

    def _on_marker_array(self, msg) -> None:
        labels = {}
        for marker in msg.markers:
            if marker.type != marker.TEXT_VIEW_FACING:
                continue
            label = marker_label_text(marker.text or marker.ns)
            if not label or noisy_marker_label(label):
                continue
            labels[marker.id] = label
            if marker.id > 0:
                labels[marker.id - 1] = label

        objects = []
        for marker in msg.markers:
            if marker.type not in (marker.CUBE, marker.SPHERE, marker.CYLINDER):
                continue
            label = labels.get(marker.id) or marker_label_text(marker.text or marker.ns or "")
            if not label or noisy_marker_label(label):
                continue
            objects.append(
                SemanticObject2D(
                    id="marker_%s_%s" % (marker.ns, marker.id),
                    label=label,
                    position=(float(marker.pose.position.x), float(marker.pose.position.y)),
                    confidence=1.0,
                    caption=label,
                    source="marker_array",
                )
            )
        with self.lock:
            self.world.add_semantic_objects(objects)


class ROS1MoveBaseAdapter(RobotAdapter):
    """ROS1 move_base adapter used only by execute=true mode."""

    def __init__(self, action_name: str = "move_base", timeout_sec: float = 120.0):
        import actionlib
        import rospy
        from move_base_msgs.msg import MoveBaseAction

        self.rospy = rospy
        self.timeout_sec = timeout_sec
        self.client = actionlib.SimpleActionClient(action_name, MoveBaseAction)
        if not self.client.wait_for_server(rospy.Duration(timeout_sec)):
            raise RuntimeError("move_base action server is not available")
        self._state_names = {
            0: "pending",
            1: "active",
            2: "preempted",
            3: "succeeded",
            4: "aborted",
            5: "rejected",
            6: "preempting",
            7: "recalling",
            8: "recalled",
            9: "lost",
        }
        self._active_goal: Optional[NavigationGoal] = None
        self._goal_sent_at = rospy.Time(0)

    def navigate_to(self, goal: NavigationGoal, wait: bool = False) -> dict:
        import tf.transformations as tft
        from move_base_msgs.msg import MoveBaseGoal

        msg = MoveBaseGoal()
        msg.target_pose.header.frame_id = goal.frame_id
        msg.target_pose.header.stamp = self.rospy.Time.now()
        msg.target_pose.pose.position.x = goal.x
        msg.target_pose.pose.position.y = goal.y
        qx, qy, qz, qw = tft.quaternion_from_euler(0.0, 0.0, goal.yaw)
        msg.target_pose.pose.orientation.x = qx
        msg.target_pose.pose.orientation.y = qy
        msg.target_pose.pose.orientation.z = qz
        msg.target_pose.pose.orientation.w = qw
        self.client.send_goal(msg)
        self._active_goal = goal
        self._goal_sent_at = msg.target_pose.header.stamp

        result = None
        state_code = None
        if wait:
            finished = self.client.wait_for_result(self.rospy.Duration(self.timeout_sec))
            if finished:
                state_code = int(self.client.get_state())
                result = self._state_names.get(state_code, str(state_code))
            else:
                result = "timeout"
        return {"status": "sent_to_move_base", "wait": wait, "result": result or "active", "state_code": state_code, "goal": goal.as_dict()}

    def navigation_status(self) -> dict:
        state_code = int(self.client.get_state())
        result = self._state_names.get(state_code, str(state_code))
        status = "navigation_in_progress" if result in {"pending", "active"} else "navigation_finished"
        goal = self._active_goal.as_dict() if self._active_goal is not None else None
        elapsed = None
        if self._goal_sent_at and self._goal_sent_at.to_sec() > 0.0:
            elapsed = max(0.0, (self.rospy.Time.now() - self._goal_sent_at).to_sec())
        if elapsed is not None and self.timeout_sec > 0.0 and elapsed > self.timeout_sec and result in {"pending", "active"}:
            result = "timeout"
            status = "navigation_finished"
            self.client.cancel_goal()
        return {
            "status": status,
            "wait": False,
            "result": result,
            "state_code": state_code,
            "elapsed_sec": elapsed,
            "goal": goal,
        }

    def stop(self) -> None:
        self.client.cancel_all_goals()


class ROS1LatestImageProvider:
    def __init__(self, image_topic: str):
        import rospy
        from sensor_msgs.msg import Image

        self.lock = threading.RLock()
        self.image: Optional[np.ndarray] = None
        self.sub = rospy.Subscriber(image_topic, Image, self._on_image, queue_size=1)

    def latest_images(self) -> List[np.ndarray]:
        with self.lock:
            if self.image is None:
                return []
            return [self.image.copy()]

    def _on_image(self, msg) -> None:
        image = image_msg_to_rgb_array(msg)
        if image is None:
            return
        with self.lock:
            self.image = image


def parse_semantic_payload(payload) -> Iterable[SemanticObject2D]:
    rows = payload.get("objects", payload) if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return []
    objects = []
    for idx, item in enumerate(rows):
        if not isinstance(item, dict):
            continue
        position = _extract_xy(item)
        if position is None:
            continue
        label = str(item.get("label", item.get("class", item.get("name", "object"))))
        if is_excluded_marker_label(label):
            continue
        class_candidates = item.get("class_candidates") if isinstance(item.get("class_candidates"), list) else []
        class_names = []
        for candidate in class_candidates:
            if isinstance(candidate, dict) and candidate.get("name"):
                class_names.append(str(candidate.get("name")))
            elif candidate:
                class_names.append(str(candidate))
        feature = item.get("feature") if isinstance(item.get("feature"), dict) else {}
        bbox = item.get("bbox_map") if isinstance(item.get("bbox_map"), dict) else {}
        bbox_center = _extract_xyz_from_value(bbox.get("center"), fallback=(position[0], position[1], 0.0))
        bbox_extent = _extract_xyz_from_value(bbox.get("size"), fallback=(0.0, 0.0, 0.0))
        position_3d = _extract_xyz_from_value(item.get("position_3d"), fallback=bbox_center)
        objects.append(
            SemanticObject2D(
                id=str(item.get("id", "obj_%04d" % idx)),
                label=label,
                position=position,
                confidence=float(item.get("confidence", item.get("score", 1.0))),
                caption=str(item.get("caption", label)),
                status=str(item.get("status", "active")),
                source=str(item.get("source", "json_topic")),
                class_names=class_names,
                feature_path=str(item.get("feature_path") or feature.get("path") or ""),
                feature_model=str(item.get("feature_model") or feature.get("model") or ""),
                num_observations=int(item.get("num_observations", 0) or 0),
                bbox_center=bbox_center,
                bbox_extent=bbox_extent,
                position_3d=position_3d,
            )
        )
    return objects


def marker_label_text(text: object) -> str:
    label = str(text or "").strip()
    if ":" in label:
        label = label.split(":", 1)[-1].strip()
    return label


def is_excluded_marker_label(label: object) -> bool:
    text = str(label or "").strip().lower()
    normalized = text.replace("-", "_").replace(" ", "_")
    tokens = {token for token in normalized.split("_") if token}
    return "门" in text or bool(tokens & {"door", "doors", "doorway", "entryway"})


def noisy_marker_label(label: object) -> bool:
    text = str(label or "").strip().lower()
    if not text:
        return True
    noisy = {
        "semantic_lio_fusion_objects",
        "semantic_lio_fusion_labels",
        "object_markers",
        "objects",
        "labels",
        "door",
    }
    return text in noisy or is_excluded_marker_label(text) or text.startswith("marker_") or text.startswith("search_")


def _extract_xy(item) -> Optional[Tuple[float, float]]:
    if "position" in item and isinstance(item["position"], (list, tuple)) and len(item["position"]) >= 2:
        return float(item["position"][0]), float(item["position"][1])
    if "center" in item and isinstance(item["center"], (list, tuple)) and len(item["center"]) >= 2:
        return float(item["center"][0]), float(item["center"][1])
    if "x" in item and "y" in item:
        return float(item["x"]), float(item["y"])
    return None


def _extract_xyz_from_value(value, fallback: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            return float(value[0]), float(value[1]), float(value[2])
        except (TypeError, ValueError):
            return fallback
    return fallback


def image_msg_to_rgb_array(msg) -> Optional[np.ndarray]:
    height = int(msg.height)
    width = int(msg.width)
    if height <= 0 or width <= 0:
        return None
    encoding = str(msg.encoding).lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8uc1": 1}.get(encoding)
    if channels is None:
        return None
    row_step = int(getattr(msg, "step", width * channels))
    expected = height * row_step
    if raw.size < expected or row_step < width * channels:
        return None
    try:
        image = raw[:expected].reshape((height, row_step))[:, : width * channels]
    except ValueError:
        return None
    if channels == 1:
        gray = image.reshape((height, width))
        return np.repeat(gray[:, :, None], 3, axis=2)
    image = image.reshape((height, width, channels))[:, :, :3]
    if encoding in {"bgr8", "bgra8"}:
        image = image[:, :, ::-1]
    return image.copy()


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)
