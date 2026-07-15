#!/usr/bin/env python3
import math
import os
import threading

from semantic_lio_fusion import rclpy_compat as ros
import tf_transformations as tft
from gazebo_msgs.msg import EntityState, ModelState
from gazebo_msgs.srv import GetEntityState, GetModelState, SetEntityState, SetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class SmartCarVelocityController:
    def __init__(self):
        self.model_name = ros.get_param("~model_name", "smart_car")
        self.frame_id = ros.get_param("~frame_id", "smart_car/odom")
        self.child_frame_id = ros.get_param("~child_frame_id", "smart_car/base_link")
        self.timeout = ros.Duration(ros.get_param("~cmd_timeout", 0.5))
        self.rate_hz = ros.get_param("~rate", 30.0)
        self.sync_state_interval = ros.Duration(ros.get_param("~sync_state_interval", 0.5))
        self.service_retry_interval = ros.Duration(ros.get_param("~service_retry_interval", 1.0))
        self.max_dt = float(ros.get_param("~max_dt", 0.25))
        self.angular_scale = float(ros.get_param("~angular_scale", 0.5))
        self.get_model_state_service = ros.get_param("~get_model_state_service", "/get_model_state")
        self.set_model_state_service = ros.get_param("~set_model_state_service", "/set_model_state")
        self.get_entity_state_service = ros.get_param("~get_entity_state_service", "/get_entity_state")
        self.set_entity_state_service = ros.get_param("~set_entity_state_service", "/set_entity_state")
        publish_odom_default = os.environ.get("SMART_CAR_VELOCITY_CONTROLLER_PUBLISH_ODOM", "true")
        self.publish_odom_enabled = ros.get_param(
            "~publish_odom",
            publish_odom_default.strip().lower() not in ("0", "false", "no", "off"),
        )

        self.lock = threading.Lock()
        self.cmd = Twist()
        self.last_cmd = ros.Time(0)
        self.last_sync = ros.Time(0)
        self.last_service_refresh = ros.Time(0)
        self.use_entity_state = False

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
            self.odom_pub = ros.Publisher("/smart_car/odom", Odometry, queue_size=10)
        ros.Subscriber("/smart_car/cmd_vel", Twist, self.cmd_callback, queue_size=1)
        ros.loginfo("smart_car velocity controller publish_odom=%s", self.publish_odom_enabled)

    @staticmethod
    def normalize_angle(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def _connect_services(self):
        ros.loginfo("Waiting for Gazebo state services.")
        model_get = self._first_available_service([self.get_model_state_service, "/get_model_state", "/gazebo/get_model_state"])
        model_set = self._first_available_service([self.set_model_state_service, "/set_model_state", "/gazebo/set_model_state"])
        if model_get and model_set:
            self.use_entity_state = False
            self.get_model_state = ros.ServiceProxy(model_get, GetModelState)
            self.set_model_state = ros.ServiceProxy(model_set, SetModelState)
            ros.loginfo("Using Gazebo model state services: %s %s", model_get, model_set)
        else:
            entity_get = self._first_available_service([self.get_entity_state_service, "/get_entity_state", "/gazebo/get_entity_state"])
            entity_set = self._first_available_service([self.set_entity_state_service, "/set_entity_state", "/gazebo/set_entity_state"])
            if not entity_get or not entity_set:
                raise RuntimeError("Gazebo state services are not available")
            self.use_entity_state = True
            self.get_model_state = ros.ServiceProxy(entity_get, GetEntityState)
            self.set_model_state = ros.ServiceProxy(entity_set, SetEntityState)
            ros.loginfo("Using Gazebo entity state services: %s %s", entity_get, entity_set)
        self.last_service_refresh = ros.Time.now()

    def _first_available_service(self, names, timeout=2.0):
        deadline = ros.Time.now().to_sec() + timeout
        seen = []
        for name in names:
            if name and name not in seen:
                seen.append(name)
        while not ros.is_shutdown() and ros.Time.now().to_sec() < deadline:
            for name in seen:
                try:
                    ros.wait_for_service(name, timeout=0.05)
                    return name
                except ros.ROSException:
                    pass
        return None

    def _refresh_services_if_needed(self):
        now = ros.Time.now()
        if self.last_service_refresh and now - self.last_service_refresh < self.service_retry_interval:
            return
        try:
            self._connect_services()
        except ros.ROSException as exc:
            if not ros.is_shutdown():
                ros.logwarn_throttle(2.0, "Gazebo services not ready yet: %s", exc)
            return
        self.last_service_refresh = now

    def _get_state(self, blocking=False):
        while not ros.is_shutdown():
            try:
                return self.get_model_state(self.model_name, "world")
            except Exception as exc:
                if not blocking:
                    ros.logwarn_throttle(2.0, "Failed to read Gazebo smart_car state: %s", exc)
                    self._refresh_services_if_needed()
                    return None
                ros.logwarn("Failed to read Gazebo smart_car state; retrying: %s", exc)
                self._refresh_services_if_needed()
                ros.sleep(0.5)
        return None

    def _sync_from_response(self, response):
        pose = response.state.pose if hasattr(response, "state") else response.pose
        self.x = pose.position.x
        self.y = pose.position.y
        self.z = pose.position.z
        quat = pose.orientation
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
            self.last_cmd = ros.Time.now()

    def current_cmd(self):
        with self.lock:
            if ros.Time.now() - self.last_cmd > self.timeout:
                return 0.0, 0.0
            return self.cmd.linear.x, self.cmd.angular.z * self.angular_scale

    def spin(self):
        rate = ros.Rate(self.rate_hz)
        last = ros.Time.now()
        while not ros.is_shutdown():
            now = ros.Time.now()
            dt = (now - last).to_sec()
            last = now
            if dt <= 0.0:
                try:
                    rate.sleep()
                except ros.ROSInterruptException:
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
                response = self._set_state(state)
                if hasattr(response, "success") and not response.success:
                    ros.logwarn_throttle(2.0, "Gazebo rejected smart_car state update: %s", response.status_message)
            except Exception as exc:
                if ros.is_shutdown():
                    break
                ros.logwarn_throttle(2.0, "Failed to set smart_car state: %s", exc)
                self._refresh_services_if_needed()

            if self.publish_odom_enabled:
                self.publish_odom(now, state)
            try:
                rate.sleep()
            except ros.ROSInterruptException:
                break

    def _set_state(self, state):
        if not self.use_entity_state:
            return self.set_model_state(state)
        entity = EntityState()
        entity.name = state.model_name
        entity.reference_frame = state.reference_frame
        entity.pose = state.pose
        entity.twist = state.twist
        return self.set_model_state(entity)

    def publish_odom(self, stamp, state):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.frame_id
        odom.child_frame_id = self.child_frame_id
        odom.pose.pose = state.pose
        odom.twist.twist = state.twist
        self.odom_pub.publish(odom)


if __name__ == "__main__":
    ros.init_node("smart_car_velocity_controller")
    SmartCarVelocityController().spin()
