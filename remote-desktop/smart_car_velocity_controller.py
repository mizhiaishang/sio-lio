#!/usr/bin/env python3
import math
import os
import threading

import rospy
import tf.transformations as tft
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class SmartCarVelocityController:
    def __init__(self):
        self.model_name = rospy.get_param("~model_name", "smart_car")
        self.frame_id = rospy.get_param("~frame_id", "smart_car/odom")
        self.child_frame_id = rospy.get_param("~child_frame_id", "smart_car/base_link")
        self.timeout = rospy.Duration(rospy.get_param("~cmd_timeout", 0.5))
        self.rate_hz = rospy.get_param("~rate", 30.0)
        self.sync_state_interval = rospy.Duration(rospy.get_param("~sync_state_interval", 0.5))
        self.service_retry_interval = rospy.Duration(rospy.get_param("~service_retry_interval", 1.0))
        self.max_dt = float(rospy.get_param("~max_dt", 0.25))
        self.angular_scale = float(rospy.get_param("~angular_scale", 0.5))
        publish_odom_default = os.environ.get("SMART_CAR_VELOCITY_CONTROLLER_PUBLISH_ODOM", "true")
        self.publish_odom_enabled = rospy.get_param(
            "~publish_odom",
            publish_odom_default.strip().lower() not in ("0", "false", "no", "off"),
        )

        self.lock = threading.Lock()
        self.cmd = Twist()
        self.last_cmd = rospy.Time(0)
        self.last_sync = rospy.Time(0)
        self.last_service_refresh = rospy.Time(0)

        self.get_model_state = None
        self.set_model_state = None
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self._connect_services()
        initial = self._get_state(blocking=True)
        if initial is None or not getattr(initial, "success", True):
            raise RuntimeError("failed to query initial Gazebo state for %s" % self.model_name)
        self._sync_from_response(initial)

        self.odom_pub = None
        if self.publish_odom_enabled:
            self.odom_pub = rospy.Publisher("/smart_car/odom", Odometry, queue_size=10)
        rospy.Subscriber("/smart_car/cmd_vel", Twist, self.cmd_callback, queue_size=1)
        rospy.loginfo("smart_car velocity controller publish_odom=%s", self.publish_odom_enabled)

    @staticmethod
    def normalize_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def _connect_services(self):
        rospy.loginfo("Waiting for Gazebo model state services.")
        rospy.wait_for_service("/gazebo/get_model_state")
        rospy.wait_for_service("/gazebo/set_model_state")
        self.get_model_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        self.set_model_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.last_service_refresh = rospy.Time.now()

    def _refresh_services_if_needed(self):
        now = rospy.Time.now()
        if self.last_service_refresh and now - self.last_service_refresh < self.service_retry_interval:
            return
        try:
            rospy.wait_for_service("/gazebo/get_model_state", timeout=2.0)
            rospy.wait_for_service("/gazebo/set_model_state", timeout=2.0)
        except rospy.ROSException as exc:
            if not rospy.is_shutdown():
                rospy.logwarn_throttle(2.0, "Gazebo services not ready yet: %s", exc)
            return
        self.get_model_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        self.set_model_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.last_service_refresh = now

    def _get_state(self, blocking=False):
        while not rospy.is_shutdown():
            try:
                return self.get_model_state(self.model_name, "world")
            except Exception as exc:
                if not blocking:
                    rospy.logwarn_throttle(2.0, "Failed to read Gazebo smart_car state: %s", exc)
                    self._refresh_services_if_needed()
                    return None
                rospy.logwarn("Failed to read Gazebo smart_car state; retrying: %s", exc)
                self._refresh_services_if_needed()
                rospy.sleep(0.5)
        return None

    def _sync_from_response(self, response):
        self.x = response.pose.position.x
        self.y = response.pose.position.y
        self.z = response.pose.position.z
        quat = response.pose.orientation
        _, _, self.yaw = tft.euler_from_quaternion([quat.x, quat.y, quat.z, quat.w])
        self.yaw = self.normalize_angle(self.yaw)

    def _maybe_sync_from_gazebo(self, now):
        if self.last_sync and now - self.last_sync < self.sync_state_interval:
            return
        response = self._get_state(blocking=False)
        if response is not None and getattr(response, "success", True):
            self._sync_from_response(response)
        self.last_sync = now

    def cmd_callback(self, msg):
        with self.lock:
            self.cmd = msg
            self.last_cmd = rospy.Time.now()

    def current_cmd(self):
        with self.lock:
            if rospy.Time.now() - self.last_cmd > self.timeout:
                return 0.0, 0.0
            return self.cmd.linear.x, self.cmd.angular.z * self.angular_scale

    def spin(self):
        rate = rospy.Rate(self.rate_hz)
        last = rospy.Time.now()
        while not rospy.is_shutdown():
            now = rospy.Time.now()
            dt = (now - last).to_sec()
            last = now
            if dt <= 0.0:
                try:
                    rate.sleep()
                except rospy.ROSInterruptException:
                    break
                continue
            if dt > self.max_dt:
                dt = min(dt, 1.0 / max(self.rate_hz, 1.0))

            self._maybe_sync_from_gazebo(now)

            linear_x, angular_z = self.current_cmd()
            self.yaw = self.normalize_angle(self.yaw + angular_z * dt)
            self.x += math.cos(self.yaw) * linear_x * dt
            self.y += math.sin(self.yaw) * linear_x * dt

            quat = tft.quaternion_from_euler(0.0, 0.0, self.yaw)
            state = ModelState()
            state.model_name = self.model_name
            state.reference_frame = "world"
            state.pose.position.x = self.x
            state.pose.position.y = self.y
            state.pose.position.z = self.z
            state.pose.orientation.x = quat[0]
            state.pose.orientation.y = quat[1]
            state.pose.orientation.z = quat[2]
            state.pose.orientation.w = quat[3]
            state.twist.linear.x = math.cos(self.yaw) * linear_x
            state.twist.linear.y = math.sin(self.yaw) * linear_x
            state.twist.linear.z = 0.0
            state.twist.angular.x = 0.0
            state.twist.angular.y = 0.0
            state.twist.angular.z = angular_z

            try:
                response = self.set_model_state(state)
                if hasattr(response, "success") and not response.success:
                    rospy.logwarn_throttle(2.0, "Gazebo rejected smart_car state update: %s", response.status_message)
            except Exception as exc:
                if rospy.is_shutdown():
                    break
                rospy.logwarn_throttle(2.0, "Failed to set smart_car state: %s", exc)
                self._refresh_services_if_needed()

            if self.publish_odom_enabled:
                self.publish_odom(now, state)
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break

    def publish_odom(self, stamp, state):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.frame_id
        odom.child_frame_id = self.child_frame_id
        odom.pose.pose = state.pose
        odom.twist.twist = state.twist
        self.odom_pub.publish(odom)


if __name__ == "__main__":
    rospy.init_node("smart_car_velocity_controller")
    SmartCarVelocityController().spin()
