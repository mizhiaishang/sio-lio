#!/usr/bin/env python3
"""Execute a patrol route through Nav2 or direct cmd_vel control."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

from semantic_lio_fusion import rclpy_compat as ros
import tf_transformations as tft
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


@dataclass
class RouteGoal:
    index: int
    goal_id: str
    name: str
    goal_type: str
    x: float
    y: float
    z: float
    yaw: float
    dwell_sec: float


@dataclass
class RobotPose:
    x: float
    y: float
    yaw: float


def wait_for_ros_time(timeout: float = 10.0) -> None:
    if not ros.get_param("/use_sim_time", False):
        return
    deadline = time.time() + timeout
    while not ros.is_shutdown() and ros.Time.now().to_sec() == 0.0:
        if time.time() > deadline:
            raise RuntimeError("/use_sim_time is true, but /clock did not initialize")
        ros.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", required=True, type=Path)
    parser.add_argument("--mode", choices=["auto", "nav2", "cmd_vel"], default="auto")
    parser.add_argument("--use-path-points", action="store_true", default=True)
    parser.add_argument("--waypoints-only", dest="use_path_points", action="store_false")
    parser.add_argument("--start-index", default=0, type=int)
    parser.add_argument("--max-goals", default=0, type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--nav2-action", dest="nav2_action", default="navigate_to_pose")
    parser.add_argument("--cmd-vel-topic", default="/smart_car/cmd_vel")
    parser.add_argument("--odom-topic", default="/smart_car/odom")
    parser.add_argument("--status-topic", default="/semantic_map/patrol_execution_status")
    parser.add_argument("--active-goal-topic", default="/semantic_map/active_patrol_goal")
    parser.add_argument("--goal-tolerance", default=0.55, type=float)
    parser.add_argument("--yaw-tolerance", default=0.25, type=float)
    parser.add_argument("--linear-speed", default=0.35, type=float)
    parser.add_argument("--angular-speed", default=0.9, type=float)
    parser.add_argument("--control-rate", default=20.0, type=float)
    parser.add_argument("--goal-timeout", default=45.0, type=float)
    parser.add_argument("--dwell-scale", default=1.0, type=float)
    args, unknown = parser.parse_known_args()

    ros.init_node("execute_patrol_route", anonymous=True)
    wait_for_ros_time()
    executor = PatrolRouteExecutor(args)
    executor.execute()


class PatrolRouteExecutor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        if not args.route.exists():
            raise RuntimeError("patrol route does not exist: %s" % args.route)
        self.route = yaml.safe_load(args.route.read_text(encoding="utf-8"))
        self.goals = self.load_goals()
        if not self.goals:
            raise RuntimeError("patrol route has no executable goals: %s" % args.route)
        self.pose: Optional[RobotPose] = None
        self.cmd_pub = ros.Publisher(args.cmd_vel_topic, Twist, queue_size=1)
        self.status_pub = ros.Publisher(args.status_topic, String, queue_size=5, latch=True)
        self.marker_pub = ros.Publisher(args.active_goal_topic, MarkerArray, queue_size=1, latch=True)
        ros.Subscriber(args.odom_topic, Odometry, self.odom_callback, queue_size=20)
        self.mode = self.resolve_mode()
        self.nav2_client = None
        if self.mode == "nav2":
            self.nav2_client = self.make_nav2_client()

    def load_goals(self) -> List[RouteGoal]:
        items = self.route.get("path_points") if self.args.use_path_points else self.route.get("waypoints")
        if not items:
            items = self.route["waypoints"]
        selected = list(items)[self.args.start_index :]
        if self.args.max_goals > 0:
            selected = selected[: self.args.max_goals]
        goals = []
        for idx, item in enumerate(selected, start=self.args.start_index):
            pose = item["pose"]
            dwell_sec = 0.0
            if "inspection" in item:
                dwell_sec = float(item["inspection"].get("dwell_sec", 0.0))
            elif item.get("id", "").startswith("wp_"):
                dwell_sec = 1.0
            goals.append(
                RouteGoal(
                    index=idx,
                    goal_id=item.get("id", "goal_%03d" % idx),
                    name=item.get("name", "goal_%03d" % idx),
                    goal_type=item.get("type", "patrol"),
                    x=float(pose["x"]),
                    y=float(pose["y"]),
                    z=float(pose.get("z", 0.0)),
                    yaw=float(pose.get("yaw", 0.0)),
                    dwell_sec=dwell_sec * self.args.dwell_scale,
                )
            )
        return goals

    def resolve_mode(self) -> str:
        if self.args.mode != "auto":
            return self.args.mode
        if self.wait_for_nav2(timeout=0.8):
            return "nav2"
        return "cmd_vel"

    def wait_for_nav2(self, timeout: float) -> bool:
        client = ActionClient(ros.get_node(), NavigateToPose, self.args.nav2_action)
        try:
            return client.wait_for_server(timeout_sec=float(timeout))
        finally:
            try:
                client.destroy()
            except Exception:
                pass

    def make_nav2_client(self):
        client = ActionClient(ros.get_node(), NavigateToPose, self.args.nav2_action)
        if not client.wait_for_server(timeout_sec=30.0):
            raise RuntimeError("Nav2 NavigateToPose action server is not available: %s" % self.args.nav2_action)
        return client

    def odom_callback(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        _, _, yaw = tft.euler_from_quaternion(quat)
        self.pose = RobotPose(pose.position.x, pose.position.y, yaw)

    def execute(self) -> None:
        self.publish_status(
            "route_start mode=%s goals=%d frame=%s route=%s odom_topic=%s cmd_vel_topic=%s goal_timeout=%.1f goal_tolerance=%.2f"
            % (
                self.mode,
                len(self.goals),
                self.route.get("frame_id", "world"),
                self.args.route,
                self.args.odom_topic,
                self.args.cmd_vel_topic,
                self.args.goal_timeout,
                self.args.goal_tolerance,
            )
        )
        if self.args.dry_run:
            for goal in self.goals:
                self.publish_status("dry_run goal=%s x=%.2f y=%.2f" % (goal.name, goal.x, goal.y))
            return
        if self.mode == "nav2":
            self.execute_nav2()
        else:
            self.execute_cmd_vel()
        self.stop_robot()
        self.publish_status("route_complete")

    def execute_nav2(self) -> None:
        for goal in self.goals:
            if ros.is_shutdown():
                break
            self.publish_active_goal(goal)
            self.publish_status("nav2_goal_start index=%d name=%s" % (goal.index, goal.name))
            msg = NavigateToPose.Goal()
            msg.pose.header.frame_id = self.route.get("frame_id", "world")
            msg.pose.header.stamp = ros.Time.now()
            msg.pose.pose.position.x = goal.x
            msg.pose.pose.position.y = goal.y
            msg.pose.pose.position.z = goal.z
            quat = tft.quaternion_from_euler(0.0, 0.0, goal.yaw)
            msg.pose.pose.orientation.x = quat[0]
            msg.pose.pose.orientation.y = quat[1]
            msg.pose.pose.orientation.z = quat[2]
            msg.pose.pose.orientation.w = quat[3]
            send_future = self.nav2_client.send_goal_async(msg)
            if not ros.spin_until_future_complete(send_future, timeout_sec=10.0):
                self.publish_status("nav2_goal_send_timeout index=%d name=%s" % (goal.index, goal.name))
                continue
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                self.publish_status("nav2_goal_rejected index=%d name=%s" % (goal.index, goal.name))
                continue
            result_future = goal_handle.get_result_async()
            state = self.wait_for_nav2_goal(goal, goal_handle, result_future)
            if state is None:
                try:
                    cancel_future = goal_handle.cancel_goal_async()
                    ros.spin_until_future_complete(cancel_future, timeout_sec=2.0)
                except Exception:
                    pass
                distance = self.distance_to_goal(goal)
                self.publish_status(
                    "nav2_goal_timeout index=%d name=%s distance=%s"
                    % (goal.index, goal.name, format_optional_float(distance))
                )
                continue
            if state != GoalStatus.STATUS_SUCCEEDED:
                self.publish_status(
                    "nav2_goal_failed index=%d name=%s state=%d"
                    % (goal.index, goal.name, state)
                )
                continue
            self.publish_status("nav2_goal_done index=%d name=%s" % (goal.index, goal.name))
            self.dwell(goal)

    def wait_for_nav2_goal(self, goal: RouteGoal, goal_handle, result_future) -> Optional[int]:
        start = time.time()
        rate = ros.Rate(10.0)
        while not ros.is_shutdown():
            if result_future.done():
                state = int(result_future.result().status)
                return state
            close_enough = self.nav2_close_enough(goal)
            if close_enough is not None:
                try:
                    cancel_future = goal_handle.cancel_goal_async()
                    ros.spin_until_future_complete(cancel_future, timeout_sec=2.0)
                except Exception:
                    pass
                self.publish_status(
                    "nav2_goal_close_enough index=%d name=%s distance=%.3f tolerance=%.3f"
                    % (goal.index, goal.name, close_enough, self.args.goal_tolerance)
                )
                return GoalStatus.STATUS_SUCCEEDED
            if time.time() - start > self.args.goal_timeout:
                return None
            rate.sleep()
        return None

    def nav2_close_enough(self, goal: RouteGoal) -> Optional[float]:
        distance = self.distance_to_goal(goal)
        if distance is None:
            return None
        if distance <= self.args.goal_tolerance:
            return distance
        return None

    def distance_to_goal(self, goal: RouteGoal) -> Optional[float]:
        pose = self.pose
        if pose is None:
            return None
        return math.hypot(goal.x - pose.x, goal.y - pose.y)

    def execute_cmd_vel(self) -> None:
        deadline = time.time() + 10.0
        while self.pose is None and not ros.is_shutdown() and time.time() < deadline:
            ros.sleep(0.05)
        if self.pose is None:
            raise RuntimeError("No odometry received on %s" % self.args.odom_topic)
        rate = ros.Rate(self.args.control_rate)
        for goal in self.goals:
            if ros.is_shutdown():
                break
            self.publish_active_goal(goal)
            self.publish_status("cmd_vel_goal_start index=%d name=%s" % (goal.index, goal.name))
            ok = self.drive_to_goal(goal, rate)
            self.stop_robot()
            if ok:
                self.publish_status("cmd_vel_goal_reached index=%d name=%s" % (goal.index, goal.name))
                self.dwell(goal)
            else:
                distance = self.distance_to_goal(goal)
                self.publish_status(
                    "cmd_vel_goal_timeout index=%d name=%s distance=%s"
                    % (goal.index, goal.name, format_optional_float(distance))
                )

    def drive_to_goal(self, goal: RouteGoal, rate: ros.Rate) -> bool:
        start = time.time()
        while not ros.is_shutdown():
            pose = self.pose
            if pose is None:
                rate.sleep()
                continue
            dx = goal.x - pose.x
            dy = goal.y - pose.y
            distance = math.hypot(dx, dy)
            if distance <= self.args.goal_tolerance:
                return self.align_yaw(goal, rate)
            if time.time() - start > self.args.goal_timeout:
                return False
            target_yaw = math.atan2(dy, dx)
            yaw_error = shortest_angle(target_yaw - pose.yaw)
            cmd = Twist()
            cmd.angular.z = clamp(1.8 * yaw_error, -self.args.angular_speed, self.args.angular_speed)
            if abs(yaw_error) < 1.0:
                cmd.linear.x = clamp(0.8 * distance, 0.08, self.args.linear_speed)
            self.cmd_pub.publish(cmd)
            rate.sleep()
        return False

    def align_yaw(self, goal: RouteGoal, rate: ros.Rate) -> bool:
        start = time.time()
        while not ros.is_shutdown():
            pose = self.pose
            if pose is None:
                rate.sleep()
                continue
            yaw_error = shortest_angle(goal.yaw - pose.yaw)
            if abs(yaw_error) <= self.args.yaw_tolerance:
                return True
            if time.time() - start > min(8.0, self.args.goal_timeout):
                return True
            cmd = Twist()
            cmd.angular.z = clamp(1.8 * yaw_error, -self.args.angular_speed, self.args.angular_speed)
            self.cmd_pub.publish(cmd)
            rate.sleep()
        return False

    def dwell(self, goal: RouteGoal) -> None:
        if goal.dwell_sec <= 0.0:
            return
        self.publish_status("dwell_start index=%d name=%s sec=%.1f" % (goal.index, goal.name, goal.dwell_sec))
        end = time.time() + goal.dwell_sec
        while not ros.is_shutdown() and time.time() < end:
            self.stop_robot()
            ros.sleep(0.1)
        self.publish_status("dwell_done index=%d name=%s" % (goal.index, goal.name))

    def stop_robot(self) -> None:
        self.cmd_pub.publish(Twist())

    def publish_status(self, text: str) -> None:
        ros.loginfo(text)
        self.status_pub.publish(String(data=text))

    def publish_active_goal(self, goal: RouteGoal) -> None:
        markers = MarkerArray()
        delete_all = Marker()
        delete_all.action = Marker.DELETEALL
        markers.markers.append(delete_all)
        marker = Marker()
        marker.header.frame_id = self.route.get("frame_id", "world")
        marker.header.stamp = ros.Time.now()
        marker.ns = "active_patrol_goal"
        marker.id = 1
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = goal.x
        marker.pose.position.y = goal.y
        marker.pose.position.z = 0.45
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.7
        marker.scale.y = 0.7
        marker.scale.z = 0.7
        marker.color = ColorRGBA(0.1, 1.0, 0.25, 0.95)
        markers.markers.append(marker)
        label = Marker()
        label.header = marker.header
        label.ns = "active_patrol_goal_label"
        label.id = 2
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = goal.x
        label.pose.position.y = goal.y
        label.pose.position.z = 1.1
        label.pose.orientation.w = 1.0
        label.scale.z = 0.35
        label.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
        label.text = "%02d %s" % (goal.index + 1, goal.name)
        markers.markers.append(label)
        self.marker_pub.publish(markers)


def shortest_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def format_optional_float(value: Optional[float]) -> str:
    if value is None:
        return "unknown"
    return "%.3f" % value


if __name__ == "__main__":
    try:
        main()
    except ros.ROSInterruptException:
        pass
