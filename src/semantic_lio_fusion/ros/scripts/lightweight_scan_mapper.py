#!/usr/bin/env python3
"""Lightweight real-time 2D occupancy mapper from LaserScan + odometry."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rospy
import tf.transformations as tft
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WORKTREE_ROOT = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))

from semantic_lio_fusion.domain import SceneGraph
from semantic_lio_fusion.planning.semantic_costmap import SemanticCostmapProjector
from semantic_lio_fusion.store.scene_graph_store import SceneGraphStore


Cell = Tuple[int, int]


class LightweightScanMapper:
    def __init__(self) -> None:
        self.scan_topic = rospy.get_param("~scan_topic", "/smart_car/scan")
        self.odom_topic = rospy.get_param("~odom_topic", "/smart_car/odom")
        self.map_topic = rospy.get_param("~map_topic", "/semantic_lio_fusion/lio_occupancy_grid")
        self.fused_map_topic = rospy.get_param("~fused_map_topic", "/semantic_lio_fusion/fused_costmap")
        self.semantic_map_topic = rospy.get_param(
            "~semantic_map_topic",
            "/semantic_lio_fusion/semantic_object_costmap",
        )
        self.object_markers_topic = rospy.get_param(
            "~object_markers_topic",
            "/semantic_lio_fusion/object_markers",
        )
        self.semantic_objects_topic = rospy.get_param(
            "~semantic_objects_topic",
            "/semantic_lio_fusion/semantic_objects",
        )
        self.status_topic = rospy.get_param("~status_topic", "/semantic_lio_fusion/status")

        self.map_frame = rospy.get_param("~map_frame", "world")
        self.resolution = float(rospy.get_param("~map_resolution", rospy.get_param("~resolution", 0.10)))
        self.origin_x = float(rospy.get_param("~origin_x", -30.0))
        self.origin_y = float(rospy.get_param("~origin_y", -2.0))
        self.width = int(rospy.get_param("~width", 560))
        self.height = int(rospy.get_param("~height", 280))
        self.publish_rate_hz = float(rospy.get_param("~publish_rate_hz", 5.0))
        self.initial_occupancy_map = str(rospy.get_param("~initial_occupancy_map", "")).strip()
        self.store_root = Path(
            rospy.get_param(
                "~scene_graph_store_root",
                str(WORKTREE_ROOT / "workspaces" / "gazebo_office_validation" / "semantic_lio_store" / "scene_graph"),
            )
        )
        self.semantic_reload_sec = float(rospy.get_param("~semantic_reload_sec", 1.0))
        self.semantic_inflation_m = float(rospy.get_param("~semantic_inflation_m", 0.35))
        self.scene_graph_merge_radius_m = float(rospy.get_param("~scene_graph_merge_radius_m", 0.9))

        self.base_to_lidar_x = float(rospy.get_param("~base_to_lidar_x", 0.10))
        self.base_to_lidar_y = float(rospy.get_param("~base_to_lidar_y", 0.0))
        self.base_to_lidar_yaw = float(rospy.get_param("~base_to_lidar_yaw", 0.0))

        self.min_range = float(rospy.get_param("~min_range", 0.0))
        self.max_range = float(rospy.get_param("~max_range", 0.0))
        self.occupied_max_range = float(rospy.get_param("~occupied_max_range", 12.0))
        self.drop_max_range_points = parse_bool(rospy.get_param("~drop_max_range_points", True))
        self.clear_no_return_rays = parse_bool(rospy.get_param("~clear_no_return_rays", True))
        self.clear_infinite_rays = parse_bool(rospy.get_param("~clear_infinite_rays", True))
        self.max_range_margin = float(rospy.get_param("~max_range_margin", 0.05))
        self.raytrace_free_space = parse_bool(rospy.get_param("~raytrace_free_space", True))
        self.raytrace_max_range = float(rospy.get_param("~raytrace_max_range", 12.0))
        self.max_beams_per_scan = int(rospy.get_param("~max_beams_per_scan", 0))
        self.max_odom_age_sec = float(rospy.get_param("~max_odom_age_sec", 1.0))
        self.clear_robot_radius = float(rospy.get_param("~clear_robot_radius", 0.28))

        self.hit_update = int(rospy.get_param("~hit_update", 12))
        self.free_update = int(rospy.get_param("~free_update", 3))
        self.hit_saturation = int(rospy.get_param("~hit_saturation", 80))
        self.free_saturation = int(rospy.get_param("~free_saturation", 40))
        self.occupied_threshold = int(rospy.get_param("~occupied_threshold", 8))
        self.free_threshold = int(rospy.get_param("~free_threshold", -1))
        self.free_updates_occupied = parse_bool(rospy.get_param("~free_updates_occupied", True))
        self.seed_free_score = int(rospy.get_param("~seed_free_score", -18))
        self.seed_occupied_score = int(rospy.get_param("~seed_occupied_score", 32))
        self.publish_empty_semantic_map = parse_bool(rospy.get_param("~publish_empty_semantic_map", True))

        if self.width <= 0 or self.height <= 0:
            raise ValueError("~width and ~height must be positive")
        if self.resolution <= 0.0:
            raise ValueError("~map_resolution must be positive")
        if self.publish_rate_hz <= 0.0:
            self.publish_rate_hz = 5.0

        self.lock = threading.RLock()
        self.odom: Optional[Odometry] = None
        self.scores = np.zeros((self.height, self.width), dtype=np.int16)
        self.initial_occupancy_error = ""
        self.initial_occupancy_known_cells = 0
        self.initial_occupancy_free_cells = 0
        self.initial_occupancy_occupied_cells = 0
        self._seed_initial_map()

        self.started_wall_time = time.time()
        self.received_scans = 0
        self.processed_scans = 0
        self.skipped_scans_no_odom = 0
        self.skipped_scans_stale_odom = 0
        self.processed_beams = 0
        self.last_scan_beams = 0
        self.last_valid_ray_beams = 0
        self.last_occupied_beams = 0
        self.last_no_return_beams = 0
        self.last_out_of_map_endpoints = 0
        self.last_clipped_rays = 0
        self.last_scan_stamp = ""
        self.last_odom_stamp = ""
        self.last_pose = None
        self.last_scene_graph_version = ""
        self.scene_graph: Optional[SceneGraph] = None
        self.last_scene_graph_load_time = 0.0
        self.last_scene_graph_error = ""

        self.store = SceneGraphStore(self.store_root)
        self.semantic_projector = SemanticCostmapProjector(
            resolution_m=self.resolution,
            inflation_m=self.semantic_inflation_m,
        )

        self.map_pub = rospy.Publisher(self.map_topic, OccupancyGrid, queue_size=1, latch=True)
        self.fused_pub = (
            rospy.Publisher(self.fused_map_topic, OccupancyGrid, queue_size=1, latch=True)
            if self.fused_map_topic
            else None
        )
        self.semantic_pub = (
            rospy.Publisher(self.semantic_map_topic, OccupancyGrid, queue_size=1, latch=True)
            if self.semantic_map_topic
            else None
        )
        self.marker_pub = rospy.Publisher(self.object_markers_topic, MarkerArray, queue_size=1, latch=True)
        self.semantic_objects_pub = rospy.Publisher(self.semantic_objects_topic, String, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher(self.status_topic, String, queue_size=2, latch=True)

        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=10)
        rospy.Subscriber(self.scan_topic, LaserScan, self.scan_callback, queue_size=1)
        rospy.Timer(rospy.Duration(1.0 / self.publish_rate_hz), self.publish_timer)
        rospy.Timer(rospy.Duration(max(self.semantic_reload_sec, 0.2)), self.semantic_reload_timer)

        rospy.loginfo(
            "lightweight_scan_mapper: %s + %s -> %s (%dx%d @ %.3fm)",
            self.scan_topic,
            self.odom_topic,
            self.map_topic,
            self.width,
            self.height,
            self.resolution,
        )

    def semantic_reload_timer(self, _event: rospy.timer.TimerEvent) -> None:
        try:
            version_id = self.store.active_version_id()
            if version_id == self.last_scene_graph_version:
                return
            graph = self.store.load(version_id)
            with self.lock:
                self.scene_graph = self._merge_scene_graph_locked(graph)
                self.last_scene_graph_version = version_id
                self.last_scene_graph_load_time = time.time()
                self.last_scene_graph_error = ""
            rospy.loginfo(
                "lightweight_scan_mapper loaded ConceptGraph scene graph %s with %d objects",
                version_id,
                0 if self.scene_graph is None else len(self.scene_graph.objects),
            )
        except Exception as exc:
            with self.lock:
                self.last_scene_graph_error = str(exc)
            rospy.logwarn_throttle(10.0, "lightweight_scan_mapper scene graph not available: %s", exc)

    def _merge_scene_graph_locked(self, incoming: SceneGraph) -> SceneGraph:
        current = self.scene_graph
        if current is None or not current.objects:
            return incoming
        incoming_objects = list(incoming.objects)
        preserved = [
            item
            for item in current.objects
            if not any(self._scene_graph_objects_match(item, other) for other in incoming_objects)
        ]
        if not preserved:
            return incoming
        merged_objects = incoming_objects + preserved
        version = replace(incoming.version, object_count=len(merged_objects), relation_count=len(incoming.relations))
        return SceneGraph(
            version=version,
            objects=merged_objects,
            relations=list(incoming.relations),
            fragments=list(incoming.fragments),
            keyframes=list(incoming.keyframes),
        )

    def _scene_graph_objects_match(self, left, right) -> bool:
        if left.object_id == right.object_id:
            return True
        left_label = (left.caption or best_class_label(left) or "").strip().lower()
        right_label = (right.caption or best_class_label(right) or "").strip().lower()
        if not left_label or left_label != right_label:
            return False
        left_xy = np.asarray(left.centroid_map[:2], dtype=float)
        right_xy = np.asarray(right.centroid_map[:2], dtype=float)
        return float(np.linalg.norm(left_xy - right_xy)) <= self.scene_graph_merge_radius_m

    def odom_callback(self, msg: Odometry) -> None:
        with self.lock:
            self.odom = msg
            self.last_odom_stamp = stamp_text(msg.header.stamp)

    def scan_callback(self, scan: LaserScan) -> None:
        with self.lock:
            self.received_scans += 1
            self.last_scan_beams = len(scan.ranges)
            self.last_scan_stamp = stamp_text(scan.header.stamp)
            odom = self.odom
            if odom is None:
                self.skipped_scans_no_odom += 1
                return
            if self._odom_is_stale(scan, odom):
                self.skipped_scans_stale_odom += 1
                return

            pose = pose2d_from_odom(odom)
            sensor_xy, lidar_yaw = self._sensor_pose(pose)
            sensor_cell = self._world_to_cell(sensor_xy[0], sensor_xy[1])
            if sensor_cell is None:
                self.skipped_scans_no_odom += 1
                return

            if self.clear_robot_radius > 0.0:
                self._clear_disc_locked(sensor_cell, self.clear_robot_radius)

            valid_rays = 0
            occupied_beams = 0
            no_return_beams = 0
            out_of_map_endpoints = 0
            clipped_rays = 0
            stride = self._beam_stride(scan)
            min_range = self.min_range if self.min_range > 0.0 else float(scan.range_min)
            max_range = self.max_range if self.max_range > 0.0 else float(scan.range_max)
            if self.occupied_max_range > 0.0:
                occupied_max_range = min(max_range, self.occupied_max_range)
            else:
                occupied_max_range = max_range
            no_return_threshold = max_range - max(0.0, self.max_range_margin)

            for beam_idx in range(0, len(scan.ranges), stride):
                raw_range = float(scan.ranges[beam_idx])
                beam = self._classify_beam(raw_range, min_range, max_range, occupied_max_range, no_return_threshold)
                if beam is None:
                    continue
                ray_range, mark_occupied, is_no_return = beam
                if is_no_return:
                    no_return_beams += 1

                angle = scan.angle_min + float(beam_idx) * scan.angle_increment
                ray_endpoint = self._beam_endpoint(sensor_xy, lidar_yaw, angle, ray_range)
                ray_cell, ray_was_clipped = self._ray_endpoint_cell(sensor_xy, ray_endpoint)
                if ray_cell is None:
                    continue
                if ray_was_clipped:
                    clipped_rays += 1
                valid_rays += 1

                occupied_cell = None
                if mark_occupied:
                    occupied_endpoint = self._beam_endpoint(sensor_xy, lidar_yaw, angle, raw_range)
                    occupied_cell = self._world_to_cell(occupied_endpoint[0], occupied_endpoint[1])
                    if occupied_cell is None:
                        out_of_map_endpoints += 1
                        mark_occupied = False
                    else:
                        occupied_beams += 1

                if self.raytrace_free_space:
                    self._mark_ray_free_locked(
                        sensor_cell,
                        ray_cell,
                        include_endpoint=not mark_occupied or occupied_cell != ray_cell,
                    )
                if mark_occupied and occupied_cell is not None:
                    self._mark_occupied_locked(occupied_cell)

            self.last_valid_ray_beams = valid_rays
            self.last_occupied_beams = occupied_beams
            self.last_no_return_beams = no_return_beams
            self.last_out_of_map_endpoints = out_of_map_endpoints
            self.last_clipped_rays = clipped_rays
            self.processed_scans += 1
            self.processed_beams += valid_rays
            self.last_pose = {
                "x": pose[0],
                "y": pose[1],
                "yaw": pose[2],
                "sensor_x": sensor_xy[0],
                "sensor_y": sensor_xy[1],
            }

    def publish_timer(self, _event: rospy.timer.TimerEvent) -> None:
        with self.lock:
            stamp = rospy.Time.now()
            map_msg, data = self._occupancy_grid_msg_locked(stamp)
            lio_data = data.copy()
            graph = self.scene_graph
            status_msg = String(data=json.dumps(self._status_locked(data), ensure_ascii=False))

        if graph is None:
            semantic_data = np.zeros_like(lio_data, dtype=np.int16)
            markers = delete_all_markers()
            objects_payload = semantic_objects_payload(None, self.map_frame, stamp)
        else:
            semantic_data = self.semantic_projector.project(
                graph,
                origin_xy=(self.origin_x, self.origin_y),
                width=self.width,
                height=self.height,
            ).data
            markers = scene_graph_markers(graph, self.map_frame, stamp)
            objects_payload = semantic_objects_payload(graph, self.map_frame, stamp)
        fused_msg = (
            self._grid_msg_from_data(fuse_occupancy_grids(lio_data, semantic_data), stamp)
            if self.fused_pub is not None
            else None
        )
        semantic_msg = (
            self._grid_msg_from_data(semantic_data, stamp)
            if self.semantic_pub is not None and (graph is not None or self.publish_empty_semantic_map)
            else None
        )

        self.map_pub.publish(map_msg)
        if self.fused_pub is not None and fused_msg is not None:
            self.fused_pub.publish(fused_msg)
        if self.semantic_pub is not None and semantic_msg is not None:
            self.semantic_pub.publish(semantic_msg)
        self.marker_pub.publish(markers)
        self.semantic_objects_pub.publish(String(data=json.dumps(objects_payload, ensure_ascii=False)))
        self.status_pub.publish(status_msg)

    def _seed_initial_map(self) -> None:
        if not self.initial_occupancy_map:
            return
        try:
            data = load_map_yaml_as_occupancy(
                Path(self.initial_occupancy_map),
                self.resolution,
                self.origin_x,
                self.origin_y,
                self.width,
                self.height,
            )
            known = data >= 0
            free = data == 0
            occupied = data >= 100
            self.scores[free] = self.seed_free_score
            self.scores[occupied] = self.seed_occupied_score
            self.initial_occupancy_known_cells = int(np.count_nonzero(known))
            self.initial_occupancy_free_cells = int(np.count_nonzero(free))
            self.initial_occupancy_occupied_cells = int(np.count_nonzero(occupied))
        except Exception as exc:
            self.initial_occupancy_error = str(exc)
            rospy.logwarn("lightweight_scan_mapper failed to seed map from %s: %s", self.initial_occupancy_map, exc)

    def _odom_is_stale(self, scan: LaserScan, odom: Odometry) -> bool:
        if self.max_odom_age_sec <= 0.0:
            return False
        scan_stamp = scan.header.stamp.to_sec()
        odom_stamp = odom.header.stamp.to_sec()
        if scan_stamp <= 0.0 or odom_stamp <= 0.0:
            return False
        return abs(scan_stamp - odom_stamp) > self.max_odom_age_sec

    def _sensor_pose(self, pose: Tuple[float, float, float]) -> Tuple[Tuple[float, float], float]:
        base_x, base_y, base_yaw = pose
        c = math.cos(base_yaw)
        s = math.sin(base_yaw)
        sensor_x = base_x + c * self.base_to_lidar_x - s * self.base_to_lidar_y
        sensor_y = base_y + s * self.base_to_lidar_x + c * self.base_to_lidar_y
        return (sensor_x, sensor_y), normalize_angle(base_yaw + self.base_to_lidar_yaw)

    def _beam_stride(self, scan: LaserScan) -> int:
        if self.max_beams_per_scan <= 0 or len(scan.ranges) <= self.max_beams_per_scan:
            return 1
        return int(math.ceil(float(len(scan.ranges)) / float(self.max_beams_per_scan)))

    def _classify_beam(
        self,
        value: float,
        min_range: float,
        max_range: float,
        occupied_max_range: float,
        no_return_threshold: float,
    ) -> Optional[Tuple[float, bool, bool]]:
        if not math.isfinite(value):
            if math.isinf(value) and self.clear_infinite_rays:
                return min(max_range, self.raytrace_max_range), False, True
            return None
        if value < min_range or value > max_range:
            return None
        is_no_return = self.drop_max_range_points and value >= no_return_threshold
        mark_occupied = (not is_no_return) and value <= occupied_max_range
        if is_no_return and not self.clear_no_return_rays:
            return None
        ray_range = value
        if self.raytrace_max_range > 0.0:
            ray_range = min(ray_range, self.raytrace_max_range)
        return max(min_range, ray_range), mark_occupied, is_no_return

    def _beam_endpoint(
        self,
        sensor_xy: Tuple[float, float],
        lidar_yaw: float,
        scan_angle: float,
        distance: float,
    ) -> Tuple[float, float]:
        theta = lidar_yaw + scan_angle
        return sensor_xy[0] + distance * math.cos(theta), sensor_xy[1] + distance * math.sin(theta)

    def _ray_endpoint_cell(
        self,
        sensor_xy: Tuple[float, float],
        endpoint_xy: Tuple[float, float],
    ) -> Tuple[Optional[Cell], bool]:
        cell = self._world_to_cell(endpoint_xy[0], endpoint_xy[1])
        if cell is not None:
            return cell, False
        clipped = self._clip_segment_endpoint_to_map(sensor_xy, endpoint_xy)
        if clipped is None:
            return None, False
        return self._world_to_cell(clipped[0], clipped[1]), True

    def _world_to_cell(self, x: float, y: float) -> Optional[Cell]:
        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        if 0 <= row < self.height and 0 <= col < self.width:
            return row, col
        return None

    def _clip_segment_endpoint_to_map(
        self,
        start_xy: Tuple[float, float],
        end_xy: Tuple[float, float],
    ) -> Optional[Tuple[float, float]]:
        x0, y0 = start_xy
        x1, y1 = end_xy
        min_x = self.origin_x
        min_y = self.origin_y
        max_x = self.origin_x + self.width * self.resolution - 1e-6
        max_y = self.origin_y + self.height * self.resolution - 1e-6
        dx = x1 - x0
        dy = y1 - y0
        t0 = 0.0
        t1 = 1.0
        for p, q in (
            (-dx, x0 - min_x),
            (dx, max_x - x0),
            (-dy, y0 - min_y),
            (dy, max_y - y0),
        ):
            if abs(p) < 1e-12:
                if q < 0.0:
                    return None
                continue
            t = q / p
            if p < 0.0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return None
        if t1 < 0.0:
            return None
        return x0 + dx * t1, y0 + dy * t1

    def _mark_ray_free_locked(self, start: Cell, end: Cell, include_endpoint: bool) -> None:
        cells = bresenham_cells(start, end)
        if not cells:
            return
        usable = cells[1:] if include_endpoint else cells[1:-1]
        for row, col in usable:
            self._mark_free_locked((row, col))

    def _clear_disc_locked(self, center: Cell, radius_m: float) -> None:
        radius_cells = int(math.ceil(radius_m / self.resolution))
        center_row, center_col = center
        radius_sq = radius_cells * radius_cells
        for row in range(max(0, center_row - radius_cells), min(self.height, center_row + radius_cells + 1)):
            dr = row - center_row
            for col in range(max(0, center_col - radius_cells), min(self.width, center_col + radius_cells + 1)):
                dc = col - center_col
                if dr * dr + dc * dc <= radius_sq:
                    self._mark_free_locked((row, col))

    def _mark_free_locked(self, cell: Cell) -> None:
        row, col = cell
        if not (0 <= row < self.height and 0 <= col < self.width):
            return
        if not self.free_updates_occupied and self.scores[row, col] >= self.occupied_threshold:
            return
        self.scores[row, col] = max(-self.free_saturation, int(self.scores[row, col]) - self.free_update)

    def _mark_occupied_locked(self, cell: Cell) -> None:
        row, col = cell
        if not (0 <= row < self.height and 0 <= col < self.width):
            return
        self.scores[row, col] = min(self.hit_saturation, int(self.scores[row, col]) + self.hit_update)

    def _occupancy_data_locked(self) -> np.ndarray:
        data = np.full((self.height, self.width), -1, dtype=np.int16)
        data[self.scores <= self.free_threshold] = 0
        data[self.scores >= self.occupied_threshold] = 100
        return data

    def _occupancy_grid_msg_locked(self, stamp: rospy.Time) -> Tuple[OccupancyGrid, np.ndarray]:
        data = self._occupancy_data_locked()
        return self._grid_msg_from_data(data, stamp), data

    def _grid_msg_from_data(self, data: np.ndarray, stamp: rospy.Time) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = stamp
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = [int(v) for v in data.reshape(-1)]
        return msg

    def _status_locked(self, data: np.ndarray) -> dict:
        graph = self.scene_graph
        return {
            "mode": "lightweight_scan_mapper",
            "uptime_sec": time.time() - self.started_wall_time,
            "scan_topic": self.scan_topic,
            "odom_topic": self.odom_topic,
            "map_topic": self.map_topic,
            "map_frame": self.map_frame,
            "resolution": self.resolution,
            "origin_x": self.origin_x,
            "origin_y": self.origin_y,
            "width": self.width,
            "height": self.height,
            "received_scans": self.received_scans,
            "processed_scans": self.processed_scans,
            "skipped_scans_no_odom": self.skipped_scans_no_odom,
            "skipped_scans_stale_odom": self.skipped_scans_stale_odom,
            "processed_beams": self.processed_beams,
            "last_scan_beams": self.last_scan_beams,
            "last_valid_ray_beams": self.last_valid_ray_beams,
            "last_occupied_beams": self.last_occupied_beams,
            "last_no_return_beams": self.last_no_return_beams,
            "last_out_of_map_endpoints": self.last_out_of_map_endpoints,
            "last_clipped_rays": self.last_clipped_rays,
            "unknown_cells": int(np.count_nonzero(data < 0)),
            "free_cells": int(np.count_nonzero(data == 0)),
            "occupied_cells": int(np.count_nonzero(data >= 100)),
            "min_range": self.min_range,
            "max_range": self.max_range,
            "occupied_max_range": self.occupied_max_range,
            "drop_max_range_points": self.drop_max_range_points,
            "clear_no_return_rays": self.clear_no_return_rays,
            "clear_infinite_rays": self.clear_infinite_rays,
            "max_range_margin": self.max_range_margin,
            "raytrace_free_space": self.raytrace_free_space,
            "raytrace_max_range": self.raytrace_max_range,
            "base_to_lidar_x": self.base_to_lidar_x,
            "base_to_lidar_y": self.base_to_lidar_y,
            "base_to_lidar_yaw": self.base_to_lidar_yaw,
            "last_scan_stamp": self.last_scan_stamp,
            "last_odom_stamp": self.last_odom_stamp,
            "last_pose": self.last_pose,
            "scene_graph_store_root": str(self.store_root),
            "scene_graph_version": self.last_scene_graph_version,
            "scene_graph_objects": 0 if graph is None else len(graph.objects),
            "scene_graph_error": self.last_scene_graph_error,
            "semantic_inflation_m": self.semantic_inflation_m,
            "initial_occupancy_map": self.initial_occupancy_map,
            "initial_occupancy_known_cells": self.initial_occupancy_known_cells,
            "initial_occupancy_free_cells": self.initial_occupancy_free_cells,
            "initial_occupancy_occupied_cells": self.initial_occupancy_occupied_cells,
            "initial_occupancy_error": self.initial_occupancy_error,
            "published_topics": [
                self.map_topic,
                self.fused_map_topic,
                self.semantic_map_topic if self.publish_empty_semantic_map else "",
                self.object_markers_topic,
                self.semantic_objects_topic,
                self.status_topic,
            ],
        }


def pose2d_from_odom(msg: Odometry) -> Tuple[float, float, float]:
    pose = msg.pose.pose
    quat = [
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    ]
    _, _, yaw = tft.euler_from_quaternion(quat)
    return float(pose.position.x), float(pose.position.y), float(yaw)


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def bresenham_cells(start: Cell, end: Cell) -> List[Cell]:
    r0, c0 = start
    r1, c1 = end
    dc = abs(c1 - c0)
    dr = abs(r1 - r0)
    step_c = 1 if c0 < c1 else -1
    step_r = 1 if r0 < r1 else -1
    cells: List[Cell] = []
    err = dc - dr
    row = r0
    col = c0
    while True:
        cells.append((row, col))
        if row == r1 and col == c1:
            break
        err2 = 2 * err
        if err2 > -dr:
            err -= dr
            col += step_c
        if err2 < dc:
            err += dc
            row += step_r
    return cells


def stamp_text(stamp: rospy.Time) -> str:
    value = stamp.to_sec()
    if value <= 0.0:
        return ""
    return "%.6f" % value


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def fuse_occupancy_grids(lio_data: np.ndarray, semantic_data: np.ndarray) -> np.ndarray:
    fused = lio_data.copy()
    semantic_obstacle = semantic_data > 0
    fused[semantic_obstacle] = np.maximum(fused[semantic_obstacle], semantic_data[semantic_obstacle])
    return fused


def delete_all_markers() -> MarkerArray:
    markers = MarkerArray()
    marker = Marker()
    marker.action = Marker.DELETEALL
    markers.markers.append(marker)
    return markers


def scene_graph_markers(graph: SceneGraph, frame_id: str, stamp: rospy.Time) -> MarkerArray:
    markers = delete_all_markers()
    for idx, obj in enumerate(graph.objects):
        markers.markers.append(object_cube_marker(idx * 2, obj, frame_id, stamp))
        markers.markers.append(object_text_marker(idx * 2 + 1, obj, frame_id, stamp))
    return markers


def semantic_objects_payload(graph: Optional[SceneGraph], frame_id: str, stamp: rospy.Time) -> dict:
    objects = []
    if graph is not None:
        version_id = SceneGraphStore.version_id(graph.version)
        for obj in graph.objects:
            label = obj.caption or best_class_label(obj) or obj.object_id
            objects.append(
                {
                    "id": obj.object_id,
                    "label": label,
                    "caption": obj.caption,
                    "position": [float(obj.centroid_map[0]), float(obj.centroid_map[1])],
                    "position_3d": [float(v) for v in obj.centroid_map],
                    "bbox_map": obj.bbox_map.to_dict(),
                    "confidence": object_confidence(obj),
                    "status": obj.status,
                    "source": "conceptgraph_scene_graph",
                    "class_candidates": [
                        {"name": item.name, "confidence": float(item.confidence)}
                        for item in obj.class_candidates
                    ],
                    "feature": obj.clip_feature.to_dict(),
                    "feature_path": str(obj.clip_feature.path) if obj.clip_feature.path else "",
                    "feature_model": obj.clip_feature.model,
                    "graph_version": version_id,
                    "num_observations": obj.quality.num_observations,
                }
            )
    else:
        version_id = ""
    return {
        "timestamp": stamp.to_sec(),
        "frame_id": frame_id,
        "graph_version": version_id,
        "objects": objects,
    }


def best_class_label(obj) -> str:
    if not obj.class_candidates:
        return ""
    return max(obj.class_candidates, key=lambda item: item.confidence).name


def object_confidence(obj) -> float:
    if obj.class_candidates:
        return float(max(item.confidence for item in obj.class_candidates))
    if obj.quality.association_confidence:
        return float(obj.quality.association_confidence)
    if obj.quality.mean_mask_confidence:
        return float(obj.quality.mean_mask_confidence)
    return 1.0


def object_cube_marker(marker_id: int, obj, frame_id: str, stamp: rospy.Time) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = "semantic_lio_fusion_objects"
    marker.id = marker_id
    marker.type = Marker.CUBE
    marker.action = Marker.ADD
    marker.pose.position.x = obj.bbox_map.center[0]
    marker.pose.position.y = obj.bbox_map.center[1]
    marker.pose.position.z = obj.bbox_map.center[2]
    marker.pose.orientation.w = 1.0
    marker.scale.x = max(float(obj.bbox_map.size[0]), 0.05)
    marker.scale.y = max(float(obj.bbox_map.size[1]), 0.05)
    marker.scale.z = max(float(obj.bbox_map.size[2]), 0.05)
    marker.color = ColorRGBA(0.0, 0.80, 0.25, 0.35)
    marker.lifetime = rospy.Duration(1.5)
    return marker


def object_text_marker(marker_id: int, obj, frame_id: str, stamp: rospy.Time) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = "semantic_lio_fusion_labels"
    marker.id = marker_id
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.pose.position.x = obj.bbox_map.center[0]
    marker.pose.position.y = obj.bbox_map.center[1]
    marker.pose.position.z = obj.bbox_map.center[2] + obj.bbox_map.size[2] / 2.0 + 0.25
    marker.pose.orientation.w = 1.0
    marker.scale.z = 0.30
    marker.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
    marker.text = "%s: %s" % (obj.object_id, obj.caption)
    marker.lifetime = rospy.Duration(1.5)
    return marker


def load_map_yaml_as_occupancy(
    map_yaml: Path,
    target_resolution: float,
    target_origin_x: float,
    target_origin_y: float,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    import yaml
    from PIL import Image

    meta = yaml.safe_load(map_yaml.read_text(encoding="utf-8")) or {}
    image_path = str(meta.get("image", "")).strip()
    if not image_path:
        raise ValueError("map yaml has no image field")
    image_file = Path(image_path)
    if not image_file.is_absolute():
        image_file = map_yaml.parent / image_file
    source_image = Image.open(str(image_file)).convert("L")
    source_pixels = np.asarray(source_image, dtype=np.float32)
    source_pixels = np.flipud(source_pixels)

    source_resolution = float(meta.get("resolution", target_resolution))
    source_origin = meta.get("origin", [target_origin_x, target_origin_y, 0.0])
    source_origin_x = float(source_origin[0])
    source_origin_y = float(source_origin[1])
    negate = int(meta.get("negate", 0))
    occupied_thresh = float(meta.get("occupied_thresh", 0.65))
    free_thresh = float(meta.get("free_thresh", 0.196))

    source_occ = source_pixels / 255.0 if negate else (255.0 - source_pixels) / 255.0
    source_grid = np.full(source_occ.shape, -1, dtype=np.int16)
    source_grid[source_occ > occupied_thresh] = 100
    source_grid[source_occ < free_thresh] = 0

    rows = np.arange(target_height, dtype=np.float32)
    cols = np.arange(target_width, dtype=np.float32)
    world_x = target_origin_x + (cols + 0.5) * target_resolution
    world_y = target_origin_y + (rows + 0.5) * target_resolution
    source_cols = np.floor((world_x - source_origin_x) / source_resolution).astype(np.int64)
    source_rows = np.floor((world_y - source_origin_y) / source_resolution).astype(np.int64)

    result = np.full((target_height, target_width), -1, dtype=np.int16)
    valid_cols = (source_cols >= 0) & (source_cols < source_grid.shape[1])
    valid_rows = (source_rows >= 0) & (source_rows < source_grid.shape[0])
    if not np.any(valid_cols) or not np.any(valid_rows):
        return result
    valid_row_indices = np.where(valid_rows)[0]
    valid_col_indices = np.where(valid_cols)[0]
    result[np.ix_(valid_row_indices, valid_col_indices)] = source_grid[
        np.ix_(source_rows[valid_row_indices], source_cols[valid_col_indices])
    ]
    return result


if __name__ == "__main__":
    rospy.init_node("lightweight_scan_mapper")
    LightweightScanMapper()
    rospy.spin()
