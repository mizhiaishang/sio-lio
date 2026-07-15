#!/usr/bin/env python3
"""Publish odometry and TF for a Gazebo model from /gazebo/model_states."""

from __future__ import annotations

import argparse


def parse_bool_arg(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="smart_car")
    parser.add_argument("--model-states-topic", default="/model_states")
    parser.add_argument("--legacy-model-states-topic", default="/gazebo/model_states")
    parser.add_argument("--odom-topic", default="/smart_car/odom")
    parser.add_argument("--world-frame", default="world")
    parser.add_argument("--odom-frame", default="smart_car/odom")
    parser.add_argument("--base-frame", default="smart_car/base_link")
    parser.add_argument("--base-z-offset", type=float, default=0.12)
    parser.add_argument("--planar", default="true")
    parser.add_argument("--fixed-z", type=float, default=None)
    args, _unknown = parser.parse_known_args()
    from semantic_lio_fusion import rclpy_compat as ros
    import tf_transformations as tft
    import tf2_ros
    from gazebo_msgs.msg import ModelStates
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry

    planar = parse_bool_arg(args.planar)

    ros.init_node("gazebo_model_state_pose_bridge", anonymous=False)
    odom_pub = ros.Publisher(args.odom_topic, Odometry, queue_size=10)
    tf_pub = tf2_ros.TransformBroadcaster(ros.get_node())
    last_stamp = ros.Time(0)

    def callback(msg: ModelStates) -> None:
        nonlocal last_stamp
        if args.model_name not in msg.name:
            return
        idx = msg.name.index(args.model_name)
        pose = msg.pose[idx]
        twist = msg.twist[idx]
        stamp = ros.Time.now()
        if stamp <= last_stamp:
            stamp = last_stamp + ros.Duration.from_sec(1e-6)
        last_stamp = stamp
        quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        _, _, yaw = tft.euler_from_quaternion(quat)
        planar_quat = tft.quaternion_from_euler(0.0, 0.0, yaw)
        pose_z = args.fixed_z if args.fixed_z is not None else pose.position.z

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = args.world_frame
        odom.child_frame_id = args.base_frame
        odom.pose.pose.position.x = pose.position.x
        odom.pose.pose.position.y = pose.position.y
        odom.pose.pose.position.z = pose_z
        if planar:
            odom.pose.pose.orientation.x = planar_quat[0]
            odom.pose.pose.orientation.y = planar_quat[1]
            odom.pose.pose.orientation.z = planar_quat[2]
            odom.pose.pose.orientation.w = planar_quat[3]
        else:
            odom.pose.pose.orientation = pose.orientation
        odom.twist.twist.linear.x = twist.linear.x
        odom.twist.twist.linear.y = twist.linear.y
        odom.twist.twist.linear.z = 0.0 if planar else twist.linear.z
        odom.twist.twist.angular.x = 0.0 if planar else twist.angular.x
        odom.twist.twist.angular.y = 0.0 if planar else twist.angular.y
        odom.twist.twist.angular.z = twist.angular.z
        odom_pub.publish(odom)

        transform = TransformStamped()
        transform.header.stamp = stamp
        transform.header.frame_id = args.world_frame
        transform.child_frame_id = args.base_frame
        transform.transform.translation.x = pose.position.x
        transform.transform.translation.y = pose.position.y
        transform.transform.translation.z = pose_z + args.base_z_offset
        if planar:
            transform.transform.rotation.x = planar_quat[0]
            transform.transform.rotation.y = planar_quat[1]
            transform.transform.rotation.z = planar_quat[2]
            transform.transform.rotation.w = planar_quat[3]
        else:
            transform.transform.rotation = pose.orientation
        tf_pub.sendTransform(transform)

    ros.Subscriber(args.model_states_topic, ModelStates, callback, queue_size=1)
    if args.legacy_model_states_topic and args.legacy_model_states_topic != args.model_states_topic:
        ros.Subscriber(args.legacy_model_states_topic, ModelStates, callback, queue_size=1)
    ros.loginfo(
        "Publishing %s odom and TF from Gazebo model states (planar=%s fixed_z=%s)",
        args.model_name,
        planar,
        args.fixed_z,
    )
    ros.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
