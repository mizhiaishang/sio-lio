#!/usr/bin/env python3
"""Convert a planar LaserScan into an 8-ring planar PointCloud2.

The Gazebo office block-laser cloud is useful for raw sensor debugging, but it
contains many high/low and near-max-range returns. For patrol mapping we want a
clean 2D geometric source while keeping the PointCloud2 fields expected by the
rest of the stack. This node duplicates each valid scan beam across 8 ring IDs
with z kept planar by default.
"""

from __future__ import annotations

import math
import struct
from typing import List

import rospy
from sensor_msgs.msg import LaserScan, PointCloud2, PointField


class ScanTo8LineCloud:
    def __init__(self) -> None:
        self.input_topic = rospy.get_param("~input_topic", "/smart_car/scan")
        self.output_topic = rospy.get_param("~output_topic", "/smart_car/lidar_8line/points")
        self.alias_topic = str(rospy.get_param("~alias_topic", "")).strip()
        self.frame_id = rospy.get_param("~frame_id", "smart_car/lidar_link")
        self.n_scan = int(rospy.get_param("~n_scan", 8))
        self.scan_period = float(rospy.get_param("~scan_period", 0.1))
        self.min_range = float(rospy.get_param("~min_range", 0.0))
        self.max_range = float(rospy.get_param("~max_range", 0.0))
        self.drop_max_range_points = parse_bool(rospy.get_param("~drop_max_range_points", True))
        self.max_range_margin = float(rospy.get_param("~max_range_margin", 0.05))
        self.planar_z = parse_bool(rospy.get_param("~planar_z", True))
        self.z_step = float(rospy.get_param("~z_step", 0.0))
        self.range_noise = float(rospy.get_param("~range_noise", 0.0))
        self.base_intensity = float(rospy.get_param("~base_intensity", 180.0))
        self.ring_intensity_step = float(rospy.get_param("~ring_intensity_step", 8.0))

        if self.n_scan <= 0:
            raise ValueError("~n_scan must be positive")

        self.output_pub = rospy.Publisher(self.output_topic, PointCloud2, queue_size=2)
        self.alias_pub = (
            rospy.Publisher(self.alias_topic, PointCloud2, queue_size=2)
            if self.alias_topic
            else None
        )
        rospy.Subscriber(self.input_topic, LaserScan, self.callback, queue_size=1)
        rospy.loginfo(
            "Publishing %d-ring planar cloud from %s to %s%s",
            self.n_scan,
            self.input_topic,
            self.output_topic,
            " and %s" % self.alias_topic if self.alias_topic else "",
        )

    def callback(self, scan: LaserScan) -> None:
        packed = bytearray()
        count = 0
        angle = scan.angle_min
        min_range = self.min_range if self.min_range > 0.0 else float(scan.range_min)
        max_range = self.max_range if self.max_range > 0.0 else float(scan.range_max)
        no_return_threshold = max_range - max(0.0, self.max_range_margin)

        for column, base_range in enumerate(scan.ranges):
            if self._valid_range(float(base_range), min_range, max_range, no_return_threshold):
                for ring in range(self.n_scan):
                    r = self._range_for_ring(float(base_range), angle, ring)
                    x = r * math.cos(angle)
                    y = r * math.sin(angle)
                    z = self._z_for_ring(ring)
                    intensity = self.base_intensity + self.ring_intensity_step * float(ring)
                    rel_time = self.scan_period * float(column) / float(max(len(scan.ranges) - 1, 1))
                    packed.extend(struct.pack("<ffffH2xf", x, y, z, intensity, ring, rel_time))
                    count += 1
            angle += scan.angle_increment

        if count <= 0:
            return
        cloud = self._cloud_message(scan, packed, count)
        self.output_pub.publish(cloud)
        if self.alias_pub is not None:
            self.alias_pub.publish(cloud)

    def _valid_range(self, value: float, min_range: float, max_range: float, no_return_threshold: float) -> bool:
        if not math.isfinite(value):
            return False
        if value < min_range or value > max_range:
            return False
        if self.drop_max_range_points and value >= no_return_threshold:
            return False
        return True

    def _range_for_ring(self, value: float, angle: float, ring: int) -> float:
        if self.range_noise <= 0.0:
            return value
        return value + self.range_noise * math.sin(angle * 5.0 + float(ring))

    def _z_for_ring(self, ring: int) -> float:
        if self.planar_z:
            return self.z_step * (float(ring) - 0.5 * float(self.n_scan - 1))
        return self.z_step * float(ring)

    def _cloud_message(self, scan: LaserScan, packed: bytearray, count: int) -> PointCloud2:
        cloud = PointCloud2()
        cloud.header.stamp = scan.header.stamp
        cloud.header.frame_id = self.frame_id or scan.header.frame_id
        cloud.height = 1
        cloud.width = count
        cloud.fields = point_fields()
        cloud.is_bigendian = False
        cloud.point_step = 24
        cloud.row_step = cloud.point_step * cloud.width
        cloud.is_dense = True
        cloud.data = bytes(packed)
        return cloud


def point_fields() -> List[PointField]:
    return [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name="ring", offset=16, datatype=PointField.UINT16, count=1),
        PointField(name="time", offset=20, datatype=PointField.FLOAT32, count=1),
    ]


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    rospy.init_node("scan_to_8line_cloud")
    ScanTo8LineCloud()
    rospy.spin()
