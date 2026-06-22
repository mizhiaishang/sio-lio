#!/usr/bin/env python3
"""Visual-only live dashboard for grid mapping, semantic map, and local planning.

This is intentionally not a status monitor. It renders the three map products
that matter during a demo:

- lightweight LaserScan occupancy grid;
- ConceptGraph semantic costmap/object footprints;
- move_base local costmap with global and TEB local paths.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import traceback
import tkinter as tk
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path as FsPath
from typing import Dict, List, Optional, Tuple

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped
from move_base_msgs.msg import MoveBaseActionGoal
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from nav_msgs.srv import GetPlan
from PIL import Image, ImageDraw, ImageFont
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray


try:
    RESAMPLE_NEAREST = Image.Resampling.NEAREST
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # Pillow < 9
    RESAMPLE_NEAREST = Image.NEAREST
    RESAMPLE_BICUBIC = Image.BICUBIC
    RESAMPLE_LANCZOS = Image.LANCZOS


Color = Tuple[int, int, int]
Crop = Tuple[int, int, int, int]  # row_min, row_max_exclusive, col_min, col_max_exclusive

PANEL_BG = "#151922"
PANEL_BORDER = "#3a4452"
CANVAS_BG = "#0f1217"
TITLE_COLOR = "#f2f5f8"
MUTED_COLOR = "#aeb7c2"
PIL_CJK_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def load_pil_font(size: int):
    try:
        return ImageFont.truetype(PIL_CJK_FONT_PATH, size=size)
    except Exception:
        return ImageFont.load_default()


PIL_FONT_SMALL = load_pil_font(13)
PIL_FONT_LABEL = load_pil_font(14)
WORKTREE_ROOT = FsPath(os.environ.get("WORKTREE_ROOT", FsPath(__file__).resolve().parents[4]))
WORKTREE_OFFICE_WS = WORKTREE_ROOT / "workspaces" / "gazebo_office_validation"


@dataclass
class GridRender:
    image: Image.Image
    crop: Crop


@dataclass
class SemanticObject:
    label: str
    raw_label: str
    x: float
    y: float
    sx: float
    sy: float
    count: int = 1


class SharedState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        display_mode = os.environ.get("DASHBOARD_DISPLAY_MODE", "unknown").strip().lower()
        if display_mode not in ("unknown", "patrol"):
            display_mode = "unknown"
        self.display_mode = display_mode
        self.grids: Dict[str, OccupancyGrid] = {}
        self.paths: Dict[str, Path] = {}
        self.path_wall_times: Dict[str, float] = {}
        self.markers: Optional[MarkerArray] = None
        self.odom: Optional[Odometry] = None
        self.goal: Optional[PoseStamped] = None
        self.rgb: Optional[RosImage] = None
        self.rgb_wall_time = 0.0
        self.fusion_status: Optional[str] = None
        self.fusion_status_wall_time = 0.0
        self.model_status: Optional[str] = None
        self.model_status_wall_time = 0.0
        self.model_detections: Optional[str] = None
        self.model_detections_wall_time = 0.0
        self.search_status: Optional[str] = None
        self.search_status_wall_time = 0.0
        self.search_decision: Optional[str] = None
        self.search_decision_wall_time = 0.0
        self.search_markers: Optional[MarkerArray] = None
        self.search_markers_wall_time = 0.0
        self.latest_reasoned_decision: Optional[str] = latest_reasoned_decision_from_log()
        self.latest_reasoned_decision_wall_time = time.monotonic() if self.latest_reasoned_decision else 0.0
        self.task_plan: Optional[str] = None
        self.task_plan_wall_time = 0.0
        self.patrol_status: Optional[str] = None
        self.patrol_status_wall_time = 0.0
        self.patrol_route: Optional[Path] = None
        self.patrol_route_wall_time = 0.0
        self.patrol_waypoints: Optional[MarkerArray] = None
        self.patrol_waypoints_wall_time = 0.0
        self.active_patrol_goal: Optional[MarkerArray] = None
        self.active_patrol_goal_wall_time = 0.0
        route, waypoints = load_patrol_route_preview()
        if route is not None:
            self.patrol_route = route
            self.patrol_route_wall_time = time.monotonic()
        if waypoints is not None:
            self.patrol_waypoints = waypoints
            self.patrol_waypoints_wall_time = time.monotonic()

    def set_display_mode(self, mode: str) -> None:
        value = (mode or "").strip().lower()
        if value not in ("unknown", "patrol"):
            return
        with self.lock:
            self.display_mode = value

    def set_grid(self, name: str, msg: OccupancyGrid) -> None:
        with self.lock:
            self.grids[name] = msg

    def set_path(self, name: str, msg: Path) -> None:
        with self.lock:
            self.paths[name] = msg
            self.path_wall_times[name] = time.monotonic()

    def set_markers(self, msg: MarkerArray) -> None:
        with self.lock:
            self.markers = msg

    def set_odom(self, msg: Odometry) -> None:
        with self.lock:
            self.odom = msg

    def set_goal(self, msg: PoseStamped) -> None:
        with self.lock:
            self.goal = msg

    def set_rgb(self, msg: RosImage) -> None:
        with self.lock:
            self.rgb = msg
            self.rgb_wall_time = time.monotonic()

    def set_fusion_status(self, msg: String) -> None:
        with self.lock:
            self.fusion_status = msg.data
            self.fusion_status_wall_time = time.monotonic()

    def set_model_status(self, msg: String) -> None:
        with self.lock:
            self.model_status = msg.data
            self.model_status_wall_time = time.monotonic()

    def set_model_detections(self, msg: String) -> None:
        with self.lock:
            self.model_detections = msg.data
            self.model_detections_wall_time = time.monotonic()

    def set_search_status(self, msg: String) -> None:
        with self.lock:
            self.search_status = msg.data
            self.search_status_wall_time = time.monotonic()

    def set_search_decision(self, msg: String) -> None:
        with self.lock:
            self.search_decision = msg.data
            self.search_decision_wall_time = time.monotonic()
            if has_reasoned_decision(msg.data):
                self.latest_reasoned_decision = msg.data
                self.latest_reasoned_decision_wall_time = self.search_decision_wall_time

    def set_search_markers(self, msg: MarkerArray) -> None:
        with self.lock:
            self.search_markers = msg
            self.search_markers_wall_time = time.monotonic()

    def set_task_plan(self, msg: String) -> None:
        with self.lock:
            self.task_plan = msg.data
            self.task_plan_wall_time = time.monotonic()

    def set_patrol_status(self, msg: String) -> None:
        with self.lock:
            self.patrol_status = msg.data
            self.patrol_status_wall_time = time.monotonic()

    def set_patrol_route(self, msg: Path) -> None:
        with self.lock:
            self.patrol_route = msg
            self.patrol_route_wall_time = time.monotonic()

    def set_patrol_waypoints(self, msg: MarkerArray) -> None:
        with self.lock:
            self.patrol_waypoints = msg
            self.patrol_waypoints_wall_time = time.monotonic()

    def set_active_patrol_goal(self, msg: MarkerArray) -> None:
        with self.lock:
            self.active_patrol_goal = msg
            self.active_patrol_goal_wall_time = time.monotonic()

    def snapshot(self):
        with self.lock:
            return (
                self.display_mode,
                dict(self.grids),
                dict(self.paths),
                dict(self.path_wall_times),
                self.markers,
                self.odom,
                self.goal,
                self.rgb,
                self.rgb_wall_time,
                self.fusion_status,
                self.fusion_status_wall_time,
                self.model_status,
                self.model_status_wall_time,
                self.model_detections,
                self.model_detections_wall_time,
                self.search_status,
                self.search_status_wall_time,
                self.search_decision,
                self.search_decision_wall_time,
                self.search_markers,
                self.search_markers_wall_time,
                self.latest_reasoned_decision,
                self.latest_reasoned_decision_wall_time,
                self.task_plan,
                self.task_plan_wall_time,
                self.patrol_status,
                self.patrol_status_wall_time,
                self.patrol_route,
                self.patrol_route_wall_time,
                self.patrol_waypoints,
                self.patrol_waypoints_wall_time,
                self.active_patrol_goal,
                self.active_patrol_goal_wall_time,
            )


def grid_array(msg: OccupancyGrid) -> np.ndarray:
    return np.asarray(msg.data, dtype=np.int16).reshape((msg.info.height, msg.info.width))


def colorize_grid(msg: OccupancyGrid, mode: str, crop: Optional[Crop] = None) -> GridRender:
    arr = grid_array(msg)
    height, width = arr.shape
    if crop is None:
        crop = (0, height, 0, width)
    r0, r1, c0, c1 = crop
    r0 = max(0, min(height - 1, r0))
    r1 = max(r0 + 1, min(height, r1))
    c0 = max(0, min(width - 1, c0))
    c1 = max(c0 + 1, min(width, c1))
    view = arr[r0:r1, c0:c1]

    rgb = np.zeros((view.shape[0], view.shape[1], 3), dtype=np.uint8)
    if mode == "lio":
        rgb[view < 0] = (23, 27, 34)
        rgb[view == 0] = (216, 225, 232)
        occupied = view > 0
        rgb[occupied] = (12, 14, 18)
    elif mode == "semantic":
        rgb[view < 0] = (21, 25, 32)
        rgb[view == 0] = (58, 66, 75)
        occupied = view > 0
        rgb[occupied] = (8, 10, 13)
    else:
        rgb[view < 0] = (29, 34, 42)
        rgb[view == 0] = (17, 21, 27)
        cost = (view > 0) & (view < 100)
        norm = np.clip(view.astype(np.float32) / 100.0, 0.0, 1.0)
        rgb[cost, 0] = (250 + 5 * norm[cost]).astype(np.uint8)
        rgb[cost, 1] = (192 - 85 * norm[cost]).astype(np.uint8)
        rgb[cost, 2] = (62 - 25 * norm[cost]).astype(np.uint8)
        rgb[view >= 100] = (230, 64, 58)

    return GridRender(Image.fromarray(np.flipud(rgb), mode="RGB"), (r0, r1, c0, c1))


def ros_image_to_pil(msg: RosImage) -> Optional[Image.Image]:
    encoding = (msg.encoding or "").lower()
    channels = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "mono8": 1,
        "8uc1": 1,
    }.get(encoding)
    if channels is None:
        return None
    if msg.height <= 0 or msg.width <= 0:
        return None
    dtype = np.uint8
    row_bytes = int(msg.width) * channels
    step = int(msg.step) if int(msg.step) > 0 else row_bytes
    expected = int(msg.height) * step
    data = np.frombuffer(msg.data, dtype=dtype)
    if data.size < expected:
        return None
    data = data[:expected].reshape((int(msg.height), step))
    data = data[:, :row_bytes].reshape((int(msg.height), int(msg.width), channels))
    if encoding == "rgb8":
        rgb = data
    elif encoding == "bgr8":
        rgb = data[:, :, ::-1]
    elif encoding == "rgba8":
        rgb = data[:, :, :3]
    elif encoding == "bgra8":
        rgb = data[:, :, 2::-1]
    else:
        rgb = np.repeat(data[:, :, :1], 3, axis=2)
    return Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")


def occupancy_mask(msg: OccupancyGrid, known: bool) -> np.ndarray:
    arr = grid_array(msg)
    if known:
        return arr >= 0
    return arr > 0


def robot_cell(msg: OccupancyGrid, odom: Optional[Odometry]) -> Optional[Tuple[int, int]]:
    if odom is None:
        return None
    return world_to_cell(
        msg,
        odom.pose.pose.position.x,
        odom.pose.pose.position.y,
    )


def world_to_cell(msg: OccupancyGrid, x: float, y: float) -> Optional[Tuple[int, int]]:
    col = int(math.floor((x - msg.info.origin.position.x) / msg.info.resolution))
    row = int(math.floor((y - msg.info.origin.position.y) / msg.info.resolution))
    if 0 <= row < msg.info.height and 0 <= col < msg.info.width:
        return row, col
    return None


def compute_common_crop(
    lio: Optional[OccupancyGrid],
    semantic: Optional[OccupancyGrid],
    odom: Optional[Odometry],
    margin_cells: int = 35,
) -> Optional[Crop]:
    reference = lio or semantic
    if reference is None:
        return None

    masks = []
    if lio is not None:
        masks.append(occupancy_mask(lio, known=True))
    if semantic is not None:
        masks.append(occupancy_mask(semantic, known=False))

    rows = []
    cols = []
    for mask in masks:
        found = np.argwhere(mask)
        if found.size:
            rows.extend([int(found[:, 0].min()), int(found[:, 0].max())])
            cols.extend([int(found[:, 1].min()), int(found[:, 1].max())])

    cell = robot_cell(reference, odom)
    if cell is not None:
        rows.append(cell[0])
        cols.append(cell[1])

    if not rows or not cols:
        return (0, reference.info.height, 0, reference.info.width)

    r0 = max(0, min(rows) - margin_cells)
    r1 = min(reference.info.height, max(rows) + margin_cells + 1)
    c0 = max(0, min(cols) - margin_cells)
    c1 = min(reference.info.width, max(cols) + margin_cells + 1)
    return (r0, r1, c0, c1)


def compute_patrol_crop(
    grid: Optional[OccupancyGrid],
    odom: Optional[Odometry],
    semantic_markers: Optional[MarkerArray],
    patrol_route: Optional[Path],
    patrol_waypoints: Optional[MarkerArray],
    active_patrol_goal: Optional[MarkerArray],
    margin_cells: int = 46,
) -> Optional[Crop]:
    if grid is None:
        return None
    rows = []
    cols = []
    known = np.argwhere(occupancy_mask(grid, known=True))
    if known.size:
        rows.extend([int(known[:, 0].min()), int(known[:, 0].max())])
        cols.extend([int(known[:, 1].min()), int(known[:, 1].max())])

    for marker_array in (semantic_markers, patrol_waypoints, active_patrol_goal):
        if marker_array is None:
            continue
        for marker in marker_array.markers:
            if marker.action not in (Marker.ADD, Marker.MODIFY):
                continue
            if marker.type not in (
                Marker.CUBE,
                Marker.CYLINDER,
                Marker.SPHERE,
                Marker.TEXT_VIEW_FACING,
                Marker.LINE_STRIP,
            ):
                continue
            if marker.type == Marker.LINE_STRIP:
                for point in marker.points:
                    cell = world_to_cell(grid, point.x, point.y)
                    if cell is not None:
                        rows.append(cell[0])
                        cols.append(cell[1])
                continue
            cell = world_to_cell(grid, marker.pose.position.x, marker.pose.position.y)
            if cell is not None:
                rows.append(cell[0])
                cols.append(cell[1])

    if patrol_route is not None:
        for pose in patrol_route.poses:
            cell = world_to_cell(grid, pose.pose.position.x, pose.pose.position.y)
            if cell is not None:
                rows.append(cell[0])
                cols.append(cell[1])

    cell = robot_cell(grid, odom)
    if cell is not None:
        rows.append(cell[0])
        cols.append(cell[1])

    if not rows or not cols:
        return (0, grid.info.height, 0, grid.info.width)
    return (
        max(0, min(rows) - margin_cells),
        min(grid.info.height, max(rows) + margin_cells + 1),
        max(0, min(cols) - margin_cells),
        min(grid.info.width, max(cols) + margin_cells + 1),
    )


def point_to_image(
    msg: OccupancyGrid,
    crop: Crop,
    x: float,
    y: float,
    size: Tuple[int, int],
) -> Optional[Tuple[float, float]]:
    cell = world_to_cell(msg, x, y)
    if cell is None:
        return None
    row, col = cell
    r0, r1, c0, c1 = crop
    if not (r0 <= row < r1 and c0 <= col < c1):
        return None
    crop_h = max(1, r1 - r0)
    crop_w = max(1, c1 - c0)
    px = (col - c0 + 0.5) * size[0] / crop_w
    py = (r1 - row - 0.5) * size[1] / crop_h
    return px, py


def draw_path(
    image: Image.Image,
    grid_msg: OccupancyGrid,
    crop: Crop,
    path: Optional[Path],
    color: Color,
    width: int,
    shadow: bool = True,
) -> None:
    if path is None or len(path.poses) < 2:
        return
    draw = ImageDraw.Draw(image)
    points = [
        point_to_image(grid_msg, crop, pose.pose.position.x, pose.pose.position.y, image.size)
        for pose in path.poses
    ]
    segment = []
    for point in points:
        if point is None:
            if len(segment) >= 2:
                if shadow:
                    draw.line(segment, fill=(5, 7, 10), width=width + 4, joint="curve")
                draw.line(segment, fill=color, width=width, joint="curve")
            segment = []
        else:
            segment.append(point)
    if len(segment) >= 2:
        if shadow:
            draw.line(segment, fill=(5, 7, 10), width=width + 4, joint="curve")
        draw.line(segment, fill=color, width=width, joint="curve")


def draw_frontier_semantic_overlay(
    image: Image.Image,
    grid_msg: OccupancyGrid,
    crop: Crop,
    markers: Optional[MarkerArray],
    odom: Optional[Odometry],
) -> None:
    if markers is None:
        return
    draw = ImageDraw.Draw(image)
    candidates: List[Tuple[float, float]] = []
    selected: List[Tuple[float, float]] = []
    for marker in markers.markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        ns = str(marker.ns or "").lower()
        if marker.type == Marker.TEXT_VIEW_FACING and marker.text:
            continue
        if marker.type in (Marker.SPHERE, Marker.CYLINDER, Marker.CUBE):
            point = point_to_image(grid_msg, crop, marker.pose.position.x, marker.pose.position.y, image.size)
            if point is None:
                continue
            if "selected" in ns:
                selected.append(point)
            elif "frontier" in ns or "candidate" in ns:
                candidates.append(point)

    for point in candidates:
        r = 1.0
        draw.ellipse(
            (point[0] - r, point[1] - r, point[0] + r, point[1] + r),
            fill=(255, 217, 102),
            outline=None,
        )
    unique_selected: List[Tuple[float, float]] = []
    for point in selected:
        if any(math.hypot(point[0] - old[0], point[1] - old[1]) < 8.0 for old in unique_selected):
            continue
        unique_selected.append(point)
    for point in unique_selected[:1]:
        r = 3
        box = (point[0] - r, point[1] - r, point[0] + r, point[1] + r)
        draw.rectangle(box, fill=(74, 245, 116), outline=(235, 255, 235), width=1)


def draw_frontier_payload_overlay(
    image: Image.Image,
    grid_msg: OccupancyGrid,
    crop: Crop,
    payload: Optional[Dict],
) -> None:
    if not isinstance(payload, dict) or not payload:
        return
    decision, reasoner, selected, rows = frontier_decision_parts(payload)
    selected_id = str(selected.get("id") or "").strip()
    if not selected_id and canonical_target_type(decision.get("target_type") or payload.get("target_type") or "") == "frontier":
        selected_id = str(decision.get("target_id") or payload.get("target_id") or "").strip()
    if selected and all(str(item.get("id") or "") != selected_id for item in rows):
        rows.insert(0, selected)
    if not rows:
        return

    draw = ImageDraw.Draw(image)
    label_slots: List[Tuple[float, float, float, float]] = []
    rows_sorted = sorted(
        rows,
        key=lambda item: safe_float(item.get("score"), -1e9) or -1e9,
        reverse=True,
    )
    try:
        overlay_limit = int(os.environ.get("DASHBOARD_FRONTIER_OVERLAY_LIMIT", "45"))
    except Exception:
        overlay_limit = 120
    for idx, item in enumerate(rows_sorted[: max(1, overlay_limit)]):
        position = item.get("position") if isinstance(item.get("position"), list) else []
        if len(position) < 2:
            continue
        try:
            wx, wy = float(position[0]), float(position[1])
        except (TypeError, ValueError):
            continue
        point = point_to_image(grid_msg, crop, wx, wy, image.size)
        if point is None:
            continue
        cid = frontier_short_id(item.get("id") or "frontier")
        is_selected = str(item.get("id") or "") == selected_id
        color = (74, 245, 116) if is_selected else (255, 217, 102)
        r = 3 if is_selected else 1.0
        box = (point[0] - r, point[1] - r, point[0] + r, point[1] + r)
        if is_selected:
            draw.rectangle(box, fill=color, outline=(238, 255, 238), width=1)
        else:
            draw.ellipse(box, fill=color, outline=None)
        label = cid[:9]
        label_x = point[0] - max(10, len(label) * 3)
        label_y = point[1] - r - 19
        try:
            bbox = draw.textbbox((label_x, label_y), label, font=PIL_FONT_LABEL)
        except Exception:
            bbox = (label_x, label_y, label_x + len(label) * 7, label_y + 14)
        candidate_box = (bbox[0] - 5, bbox[1] - 5, bbox[2] + 5, bbox[3] + 5)
        if any(
            not (
                candidate_box[2] < old[0]
                or candidate_box[0] > old[2]
                or candidate_box[3] < old[1]
                or candidate_box[1] > old[3]
            )
            for old in label_slots
        ):
            if not is_selected:
                label = ""
        if label and is_selected:
            draw.text((label_x, label_y), label, fill=color, font=PIL_FONT_LABEL)
        label_slots.append(candidate_box)


def draw_decision_goal_line(
    image: Image.Image,
    grid_msg: OccupancyGrid,
    crop: Crop,
    payload: Optional[Dict],
    odom: Optional[Odometry],
) -> None:
    return
    if odom is None or not isinstance(payload, dict) or not payload:
        return
    goal = goal_dict_from_payload(decision_dict_from_payload(payload), payload)
    gx = safe_float(goal.get("x"), None) if isinstance(goal, dict) else None
    gy = safe_float(goal.get("y"), None) if isinstance(goal, dict) else None
    if gx is None or gy is None:
        return
    p0 = point_to_image(
        grid_msg,
        crop,
        odom.pose.pose.position.x,
        odom.pose.pose.position.y,
        image.size,
    )
    p1 = point_to_image(grid_msg, crop, float(gx), float(gy), image.size)
    if p0 is None or p1 is None:
        return
    draw = ImageDraw.Draw(image)
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 4.0:
        return
    ux = dx / length
    uy = dy / length
    line_end = p1
    if length >= 42.0:
        line_end = (p1[0] - ux * 24.0, p1[1] - uy * 24.0)
    draw.line((p0[0], p0[1], line_end[0], line_end[1]), fill=(5, 7, 10), width=11)
    draw.line((p0[0], p0[1], line_end[0], line_end[1]), fill=(82, 196, 255), width=6)

    arrow_dx = line_end[0] - p0[0]
    arrow_dy = line_end[1] - p0[1]
    arrow_len = math.hypot(arrow_dx, arrow_dy)
    if arrow_len >= 10.0:
        aux = arrow_dx / arrow_len
        auy = arrow_dy / arrow_len
        size = 18
        base_x = line_end[0] - aux * size
        base_y = line_end[1] - auy * size
        wing = size * 0.55
        arrow = [
            (line_end[0], line_end[1]),
            (base_x - auy * wing, base_y + aux * wing),
            (base_x + auy * wing, base_y - aux * wing),
        ]
        shadow = [(x + 2, y + 2) for x, y in arrow]
        draw.polygon(shadow, fill=(5, 7, 10))
        draw.polygon(arrow, fill=(82, 196, 255), outline=(220, 244, 255))
    r = 9
    draw.ellipse((p1[0] - r - 3, p1[1] - r - 3, p1[0] + r + 3, p1[1] + r + 3), outline=(5, 7, 10), width=5)
    draw.ellipse((p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r), outline=(82, 196, 255), width=3)


def marker_color_tuple(marker: Marker) -> Color:
    if marker.color.a <= 0:
        return (255, 180, 60)
    return (
        max(0, min(255, int(marker.color.r * 255))),
        max(0, min(255, int(marker.color.g * 255))),
        max(0, min(255, int(marker.color.b * 255))),
    )


def draw_live_lio_overlay(
    image: Image.Image,
    base_grid: OccupancyGrid,
    crop: Crop,
    live_lio: Optional[OccupancyGrid],
) -> None:
    if live_lio is None:
        return
    try:
        arr = grid_array(live_lio)
    except Exception:
        return
    known = np.argwhere(arr >= 0)
    if known.size == 0:
        return
    max_points = 18000
    if known.shape[0] > max_points:
        step = int(math.ceil(known.shape[0] / float(max_points)))
        known = known[::step]
    draw = ImageDraw.Draw(image)
    for row, col in known:
        value = int(arr[row, col])
        wx = live_lio.info.origin.position.x + (float(col) + 0.5) * live_lio.info.resolution
        wy = live_lio.info.origin.position.y + (float(row) + 0.5) * live_lio.info.resolution
        point = point_to_image(base_grid, crop, wx, wy, image.size)
        if point is None:
            continue
        x, y = int(point[0]), int(point[1])
        if value > 0:
            draw.rectangle((x - 1, y - 1, x + 1, y + 1), fill=(5, 9, 14))
        else:
            draw.point((x, y), fill=(70, 170, 255))


def fresh_path(
    paths: Dict[str, Path],
    path_times: Dict[str, float],
    name: str,
    max_age_sec: float = 6.0,
) -> Optional[Path]:
    path = paths.get(name)
    if path is None or len(path.poses) < 2:
        return None
    stamp = path_times.get(name, 0.0)
    if stamp and time.monotonic() - stamp <= max_age_sec:
        return path
    return None


def navigation_overlay_enabled(search_payload: Dict, patrol_active: bool) -> bool:
    if patrol_active:
        return True
    return search_task_active(search_payload)


def search_task_active(search_payload: Dict) -> bool:
    if not isinstance(search_payload, dict) or not search_payload:
        return False
    stage = str(search_payload.get("stage") or "").strip().upper()
    execution = str(search_payload.get("execution") or "").strip().lower()
    if bool(search_payload.get("done")):
        return False
    if stage == "WAIT_FOR_INSTRUCTION":
        return False
    if stage in {"SUCCESS", "FAILURE", "ERROR", "SEARCH_EXHAUSTED"}:
        return False
    if execution == "waiting_for_runtime_instruction":
        return False
    qqbot = search_payload.get("qqbot_instruction")
    if isinstance(qqbot, dict) and qqbot.get("awaiting_runtime_instruction"):
        return False
    auto_patrol = search_payload.get("auto_patrol") if isinstance(search_payload.get("auto_patrol"), dict) else {}
    if auto_patrol.get("running"):
        return False
    task_execution = search_payload.get("task_execution") if isinstance(search_payload.get("task_execution"), dict) else {}
    task_completion = (
        task_execution.get("task_completion")
        if isinstance(task_execution.get("task_completion"), dict)
        else {}
    )
    if str(task_completion.get("status") or "").strip().lower() == "completed":
        return False
    return True


def patrol_runtime_active(
    search_payload: Dict,
    patrol_status: Optional[str],
    patrol_status_wall_time: float,
    active_patrol_goal_wall_time: float,
) -> bool:
    auto_patrol = search_payload.get("auto_patrol") if isinstance(search_payload, dict) else {}
    if isinstance(auto_patrol, dict):
        if auto_patrol.get("running"):
            return True
        if str(auto_patrol.get("stage") or "").strip().lower() in {"running", "already_running"}:
            return True
    parsed = parse_patrol_status(patrol_status)
    event = str(parsed.get("event") or "").strip().lower() if parsed else ""
    if event and patrol_status_wall_time and (time.monotonic() - patrol_status_wall_time) <= 12.0:
        return event not in {"route_complete"}
    if active_patrol_goal_wall_time and (time.monotonic() - active_patrol_goal_wall_time) <= 12.0:
        return True
    return False


def effective_display_mode(
    requested_mode: str,
    search_payload: Dict,
    patrol_status: Optional[str],
    patrol_status_wall_time: float,
    active_patrol_goal_wall_time: float,
) -> str:
    if patrol_runtime_active(
        search_payload,
        patrol_status,
        patrol_status_wall_time,
        active_patrol_goal_wall_time,
    ):
        return "patrol"
    if search_payload:
        return "unknown"
    value = (requested_mode or "").strip().lower()
    return value if value in {"unknown", "patrol"} else "unknown"


def local_plan_segment(plan: Path, max_distance_m: float = 3.0) -> Path:
    local = Path()
    local.header = plan.header
    if not plan.poses:
        return local
    local.poses.append(plan.poses[0])
    travelled = 0.0
    prev = plan.poses[0].pose.position
    for pose in plan.poses[1:]:
        cur = pose.pose.position
        travelled += math.hypot(cur.x - prev.x, cur.y - prev.y)
        local.poses.append(pose)
        prev = cur
        if travelled >= max_distance_m:
            break
    return local


def yaw_from_odom(odom: Odometry) -> float:
    q = odom.pose.pose.orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def draw_robot(image: Image.Image, grid_msg: OccupancyGrid, crop: Crop, odom: Optional[Odometry]) -> None:
    if odom is None:
        return
    x = odom.pose.pose.position.x
    y = odom.pose.pose.position.y
    center = point_to_image(grid_msg, crop, x, y, image.size)
    if center is None:
        return
    yaw = yaw_from_odom(odom)
    scale = max(10.0, min(image.size) * 0.025)
    cx, cy = center
    # Image Y is inverted relative to world Y.
    heading = (math.cos(yaw), -math.sin(yaw))
    left = (math.cos(yaw + 2.45), -math.sin(yaw + 2.45))
    right = (math.cos(yaw - 2.45), -math.sin(yaw - 2.45))
    triangle = [
        (cx + heading[0] * scale * 1.45, cy + heading[1] * scale * 1.45),
        (cx + left[0] * scale, cy + left[1] * scale),
        (cx + right[0] * scale, cy + right[1] * scale),
    ]
    draw = ImageDraw.Draw(image)
    draw.polygon(triangle, fill=(255, 255, 255), outline=(0, 0, 0))
    r = max(3, int(scale * 0.22))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(20, 90, 255))


def draw_map_frame(image: Image.Image, crop: Optional[Crop] = None, resolution: Optional[float] = None) -> None:
    draw = ImageDraw.Draw(image)
    w, h = image.size
    draw.rectangle((0, 0, w - 1, h - 1), outline=(66, 77, 91), width=2)
    step = max(36, min(w, h) // 7)
    line = (39, 46, 56)
    for x in range(step, w, step):
        draw.line((x, 0, x, h), fill=line, width=1)
    for y in range(step, h, step):
        draw.line((0, y, w, y), fill=line, width=1)
    if crop is not None and resolution is not None and resolution > 0:
        crop_w_m = max(0.01, (crop[3] - crop[2]) * resolution)
        target_m = 1.0 if crop_w_m <= 12 else 2.0 if crop_w_m <= 24 else 5.0
        bar_px = int(target_m / crop_w_m * w)
        bar_px = max(24, min(w // 3, bar_px))
        bx = 18
        by = h - 22
        draw.line((bx, by, bx + bar_px, by), fill=(230, 238, 245), width=4)
        draw.line((bx, by - 5, bx, by + 5), fill=(230, 238, 245), width=2)
        draw.line((bx + bar_px, by - 5, bx + bar_px, by + 5), fill=(230, 238, 245), width=2)
        draw.text((bx, by - 21), "%.0fm" % target_m, fill=(230, 238, 245))


def rounded_rectangle(draw: ImageDraw.ImageDraw, box, radius: int = 4, **kwargs) -> None:
    if hasattr(draw, "rounded_rectangle"):
        draw.rounded_rectangle(box, radius=radius, **kwargs)
    else:
        draw.rectangle(box, **kwargs)


def marker_label(marker: Marker) -> str:
    text = (marker.text or "").strip()
    if text:
        return text.split(":", 1)[-1].strip()
    return marker.ns


def door_like_label(label: object) -> bool:
    text = str(label or "").strip().lower()
    if not text:
        return False
    normalized = text.replace("-", "_").replace(" ", "_")
    tokens = {token for token in normalized.split("_") if token}
    return "门" in text or bool(tokens & {"door", "doors", "doorway", "entryway"})


def noisy_semantic_label(label: object) -> bool:
    text = str(label or "").strip().lower()
    if not text:
        return True
    noisy = {
        "semantic_lio_fusion_objects",
        "semantic_lio_fusion_labels",
        "object_markers",
        "objects",
        "labels",
        "search_frontier_candidates",
        "search_frontier_selected",
        "search_selected_goal",
        "door",
        "门",
    }
    return text in noisy or door_like_label(text) or text.startswith("marker_")


def compact_label(label: str) -> str:
    text = (label or "").strip()
    if not text:
        return ""
    if door_like_label(text):
        return "door"
    lowered = text.lower()
    aliases = [
        ("refrigerator", ("refrigerator", "fridge")),
        ("coffee maker", ("coffee maker", "coffeemaker")),
        ("monitor", ("monitor", "screen", "display")),
        ("cabinet", ("cabinet", "shelf", "shelves", "storage")),
        ("chair", ("chair", "seat", "swivel")),
        ("sofa", ("sofa", "couch")),
        ("printer", ("printer", "scanner")),
        ("cart", ("cart", "workstation")),
        ("table", ("table", "desk")),
    ]
    for name, words in aliases:
        if any(word in lowered for word in words):
            return name
    words = [word.strip(" ,.;:()[]{}") for word in text.split()]
    words = [word for word in words if word]
    return " ".join(words[:2]) if words else text[:14]


def marker_labels(markers: MarkerArray) -> Dict[int, str]:
    labels: Dict[int, str] = {}
    for marker in markers.markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type != Marker.TEXT_VIEW_FACING:
            continue
        text = marker_label(marker)
        if not text:
            continue
        if marker.id > 0:
            labels[marker.id - 1] = text
        labels[marker.id] = text
    return labels


def label_color(label: str) -> Color:
    fixed = {
        "chair": (59, 178, 255),
        "cabinet": (64, 229, 159),
        "monitor": (255, 207, 79),
        "sofa": (245, 118, 170),
        "printer": (182, 145, 255),
        "table": (255, 151, 79),
        "cart": (107, 226, 105),
        "refrigerator": (107, 222, 235),
        "coffee maker": (232, 174, 116),
    }
    if label in fixed:
        return fixed[label]
    palette = [
        (55, 232, 171),
        (64, 184, 255),
        (255, 200, 84),
        (248, 112, 154),
        (177, 139, 255),
        (112, 224, 93),
    ]
    return palette[sum(ord(ch) for ch in label) % len(palette)]


def semantic_objects(markers: Optional[MarkerArray]) -> List[SemanticObject]:
    if markers is None:
        return []
    labels = marker_labels(markers)
    objects: List[SemanticObject] = []
    for marker in markers.markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type != Marker.CUBE:
            continue
        raw_label = labels.get(marker.id, marker_label(marker))
        if noisy_semantic_label(raw_label):
            continue
        label = compact_label(raw_label)
        if not label or noisy_semantic_label(label):
            continue
        objects.append(
            SemanticObject(
                label=label,
                raw_label=raw_label,
                x=marker.pose.position.x,
                y=marker.pose.position.y,
                sx=max(marker.scale.x, 0.35),
                sy=max(marker.scale.y, 0.35),
            )
        )
    return objects


def cluster_semantic_objects(objects: List[SemanticObject], distance_m: float = 0.85) -> List[SemanticObject]:
    clusters: List[SemanticObject] = []
    for obj in objects:
        best = None
        best_dist = float("inf")
        for cluster in clusters:
            if cluster.label != obj.label:
                continue
            dist = math.hypot(cluster.x - obj.x, cluster.y - obj.y)
            if dist < distance_m and dist < best_dist:
                best = cluster
                best_dist = dist
        if best is None:
            clusters.append(obj)
            continue
        total = best.count + obj.count
        best.x = (best.x * best.count + obj.x * obj.count) / total
        best.y = (best.y * best.count + obj.y * obj.count) / total
        best.sx = max(best.sx, obj.sx)
        best.sy = max(best.sy, obj.sy)
        best.count = total
    clusters.sort(key=lambda item: (-item.count, item.label, item.x, item.y))
    return clusters


def object_crop(grid: OccupancyGrid, odom: Optional[Odometry], markers: Optional[MarkerArray], margin_cells: int = 55) -> Crop:
    rows = []
    cols = []
    known = np.argwhere(occupancy_mask(grid, known=True))
    if known.size:
        rows.extend([int(known[:, 0].min()), int(known[:, 0].max())])
        cols.extend([int(known[:, 1].min()), int(known[:, 1].max())])
    for obj in semantic_objects(markers):
        for dx in (-obj.sx / 2.0, obj.sx / 2.0):
            for dy in (-obj.sy / 2.0, obj.sy / 2.0):
                cell = world_to_cell(grid, obj.x + dx, obj.y + dy)
                if cell is not None:
                    rows.append(cell[0])
                    cols.append(cell[1])
    cell = robot_cell(grid, odom)
    if cell is not None:
        rows.append(cell[0])
        cols.append(cell[1])
    if not rows or not cols:
        return (0, grid.info.height, 0, grid.info.width)
    return (
        max(0, min(rows) - margin_cells),
        min(grid.info.height, max(rows) + margin_cells + 1),
        max(0, min(cols) - margin_cells),
        min(grid.info.width, max(cols) + margin_cells + 1),
    )


def draw_label_box(draw: ImageDraw.ImageDraw, image: Image.Image, x: float, y: float, text: str, color: Color) -> None:
    text = pil_safe_text(text)
    try:
        bbox = draw.textbbox((x, y), text, font=PIL_FONT_LABEL)
    except Exception:
        bbox = (x, y, x + len(text) * 7, y + 14)
    pad = 5
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    if x + text_w + pad * 2 > image.size[0]:
        x = image.size[0] - text_w - pad * 2 - 2
    if y + text_h + pad * 2 > image.size[1]:
        y = image.size[1] - text_h - pad * 2 - 2
    x = max(2, x)
    y = max(2, y)
    try:
        bbox = draw.textbbox((x, y), text, font=PIL_FONT_LABEL)
    except Exception:
        bbox = (x, y, x + len(text) * 7, y + 14)
    bg = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
    rounded_rectangle(draw, bg, radius=5, fill=(10, 13, 18), outline=color, width=1)
    draw.text((x, y), text, fill=(242, 248, 250), font=PIL_FONT_LABEL)


def pil_safe_text(text: object) -> str:
    return str(text or "")


def draw_semantic_markers(
    image: Image.Image,
    grid_msg: OccupancyGrid,
    crop: Crop,
    markers: Optional[MarkerArray],
) -> None:
    objects = cluster_semantic_objects(semantic_objects(markers))
    if not objects:
        return
    draw = ImageDraw.Draw(image)
    placed_labels: List[Tuple[float, float, float, float]] = []
    legend: Dict[str, int] = {}
    for obj in objects:
        legend[obj.label] = legend.get(obj.label, 0) + obj.count
        pc = point_to_image(grid_msg, crop, obj.x, obj.y, image.size)
        if pc is None:
            continue
        color = label_color(obj.label)
        radius = max(4, min(10, int(4 + math.sqrt(obj.count) * 1.6)))
        halo = radius + 3
        draw.ellipse(
            (pc[0] - halo, pc[1] - halo, pc[0] + halo, pc[1] + halo),
            fill=tuple(int(channel * 0.35) for channel in color),
        )
        draw.ellipse(
            (pc[0] - radius, pc[1] - radius, pc[0] + radius, pc[1] + radius),
            fill=color,
            outline=(5, 7, 10),
            width=2,
        )
        if obj.count > 1:
            count_text = str(obj.count)
            try:
                bbox = draw.textbbox((0, 0), count_text)
            except Exception:
                bbox = (0, 0, len(count_text) * 7, 14)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            if radius >= 7:
                draw.text((pc[0] - text_w / 2, pc[1] - text_h / 2), count_text, fill=(8, 10, 14), font=PIL_FONT_SMALL)

    draw_semantic_legend(image, legend)
    return

    label_counts: Dict[str, int] = {}
    labels_drawn = 0
    for obj in objects:
        if labels_drawn >= 10:
            break
        if label_counts.get(obj.label, 0) >= 2:
            continue
        pc = point_to_image(grid_msg, crop, obj.x, obj.y, image.size)
        if pc is None:
            continue
        color = label_color(obj.label)
        display_label = translate_label_text(obj.label)
        text = display_label if obj.count == 1 else "%s x%d" % (display_label, obj.count)
        candidates = [
            (pc[0] + 16, pc[1] - 12),
            (pc[0] + 16, pc[1] + 10),
            (pc[0] - 86, pc[1] - 12),
            (pc[0] - 86, pc[1] + 10),
        ]
        chosen = candidates[0]
        for tx, ty in candidates:
            try:
                bbox = draw.textbbox((tx, ty), text)
            except Exception:
                bbox = (tx, ty, tx + len(text) * 7, ty + 14)
            candidate_box = (bbox[0] - 6, bbox[1] - 6, bbox[2] + 6, bbox[3] + 6)
            overlaps = any(
                not (
                    candidate_box[2] < old[0]
                    or candidate_box[0] > old[2]
                    or candidate_box[3] < old[1]
                    or candidate_box[1] > old[3]
                )
                for old in placed_labels
            )
            if not overlaps:
                chosen = (tx, ty)
                placed_labels.append(candidate_box)
                break
        draw_label_box(draw, image, chosen[0], chosen[1], text, color)
        label_counts[obj.label] = label_counts.get(obj.label, 0) + 1
        labels_drawn += 1

    draw_semantic_legend(image, legend)


def draw_semantic_legend(image: Image.Image, legend: Dict[str, int]) -> None:
    if not legend:
        return
    draw = ImageDraw.Draw(image)
    items = sorted(legend.items(), key=lambda item: (-item[1], item[0]))
    row_h = 18
    header_h = 28
    max_rows = max(4, min(len(items), (image.size[1] - header_h - 36) // row_h))
    cols = max(1, int(math.ceil(len(items) / max_rows)))
    rows = int(math.ceil(len(items) / cols))
    col_w = 142
    width = min(image.size[0] - 24, 14 + col_w * cols)
    height = min(image.size[1] - 24, header_h + row_h * rows + 10)
    x0 = image.size[0] - width - 12
    y0 = 12
    rounded_rectangle(
        draw,
        (x0, y0, x0 + width, y0 + height),
        radius=6,
        fill=(10, 13, 18),
        outline=(66, 77, 91),
        width=1,
    )
    title = pil_safe_text("图例 %d 个物体 / %d 类" % (sum(count for _, count in items), len(items)))
    draw.text((x0 + 10, y0 + 8), title[: max(12, width // 7)], fill=(242, 248, 250), font=PIL_FONT_SMALL)
    for idx, (label, count) in enumerate(items):
        col = idx // rows
        row = idx % rows
        x = x0 + 10 + col * col_w
        y = y0 + header_h + row * row_h
        if x + col_w > x0 + width:
            continue
        if y + row_h > y0 + height:
            continue
        color = label_color(label)
        draw.ellipse((x, y + 3, x + 9, y + 12), fill=color, outline=(5, 7, 10))
        text = pil_safe_text("%s  %d" % (translate_label_text(label)[:13], count))
        draw.text((x + 16, y), text, fill=(230, 238, 245), font=PIL_FONT_SMALL)


def marker_rgb(marker: Marker, fallback: Color = (255, 80, 48)) -> Color:
    if marker.color.a <= 0.0 and marker.color.r <= 0.0 and marker.color.g <= 0.0 and marker.color.b <= 0.0:
        return fallback
    return (
        int(max(0.0, min(1.0, marker.color.r)) * 255),
        int(max(0.0, min(1.0, marker.color.g)) * 255),
        int(max(0.0, min(1.0, marker.color.b)) * 255),
    )


def draw_patrol_markers(
    image: Image.Image,
    grid_msg: OccupancyGrid,
    crop: Crop,
    waypoints: Optional[MarkerArray],
    active_goal: Optional[MarkerArray],
) -> None:
    draw = ImageDraw.Draw(image)
    label_positions: List[Tuple[Tuple[float, float], str]] = []
    waypoint_markers = waypoints.markers if waypoints is not None else []
    active_markers = active_goal.markers if active_goal is not None else []

    for marker in waypoint_markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type == Marker.TEXT_VIEW_FACING and marker.text:
            point = point_to_image(grid_msg, crop, marker.pose.position.x, marker.pose.position.y, image.size)
            if point is not None:
                label_positions.append((point, marker.text.strip()))
            continue
        if marker.type not in (Marker.CYLINDER, Marker.SPHERE):
            continue
        point = point_to_image(grid_msg, crop, marker.pose.position.x, marker.pose.position.y, image.size)
        if point is None:
            continue
        color = marker_rgb(marker, (255, 80, 48))
        radius = 7
        draw.ellipse(
            (point[0] - radius - 3, point[1] - radius - 3, point[0] + radius + 3, point[1] + radius + 3),
            fill=(5, 7, 10),
        )
        draw.ellipse(
            (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
            fill=color,
            outline=(255, 255, 255),
            width=1,
        )

    labels_drawn = 0
    max_labels = 9 if len(label_positions) > 9 else len(label_positions)
    step = max(1, int(math.ceil(len(label_positions) / max(max_labels, 1)))) if label_positions else 1
    for idx, (point, text) in enumerate(label_positions):
        if idx % step != 0 or labels_drawn >= max_labels:
            continue
        draw_label_box(draw, image, point[0] + 12, point[1] - 10, text[:24], (255, 94, 56))
        labels_drawn += 1

    active_label = ""
    for marker in active_markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type == Marker.TEXT_VIEW_FACING and marker.text:
            active_label = marker.text.strip()
            continue
        if marker.type not in (Marker.SPHERE, Marker.CYLINDER, Marker.CUBE):
            continue
        point = point_to_image(grid_msg, crop, marker.pose.position.x, marker.pose.position.y, image.size)
        if point is None:
            continue
        radius = 15
        draw.ellipse(
            (point[0] - radius - 7, point[1] - radius - 7, point[0] + radius + 7, point[1] + radius + 7),
            fill=(16, 95, 42),
        )
        draw.ellipse(
            (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
            fill=(74, 245, 116),
            outline=(5, 7, 10),
            width=3,
        )
        draw.line((point[0] - 20, point[1], point[0] + 20, point[1]), fill=(255, 255, 255), width=2)
        draw.line((point[0], point[1] - 20, point[0], point[1] + 20), fill=(255, 255, 255), width=2)
        if active_label:
            draw_label_box(draw, image, point[0] + 18, point[1] - 18, "Active: " + active_label[:22], (74, 245, 116))


def fit_image_to_panel(
    image: Image.Image,
    panel_w: int,
    panel_h: int,
    resample=RESAMPLE_NEAREST,
    allow_upscale: bool = True,
) -> Tuple[Image.Image, int, int]:
    if panel_w <= 1 or panel_h <= 1:
        return image, 0, 0
    scale = min(panel_w / image.size[0], panel_h / image.size[1])
    if not allow_upscale:
        scale = min(1.0, scale)
    new_size = (max(1, int(image.size[0] * scale)), max(1, int(image.size[1] * scale)))
    resized = image.resize(new_size, resample)
    x = (panel_w - new_size[0]) // 2
    y = (panel_h - new_size[1]) // 2
    return resized, x, y


def fit_rgb_to_panel(image: Image.Image, panel_w: int, panel_h: int) -> Tuple[Image.Image, int, int]:
    return fit_image_to_panel(image, panel_w, panel_h, RESAMPLE_LANCZOS, allow_upscale=False)


def parse_json_object(text: Optional[str]) -> Dict:
    if not text:
        return {}
    try:
        data = json.loads(text)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def has_reasoned_decision(text: Optional[str]) -> bool:
    payload = parse_json_object(text)
    decision = payload.get("decision") if isinstance(payload.get("decision"), dict) else {}
    reasoner = decision.get("reasoner") if isinstance(decision.get("reasoner"), dict) else {}
    return bool(decision and reasoner)


def latest_reasoned_decision_from_log() -> Optional[str]:
    candidates = []
    explicit = os.environ.get("DASHBOARD_SEARCH_EVENTS_LOG", "").strip()
    if explicit:
        candidates.append(explicit)
    log_dir = os.environ.get("AUTONOMOUS_SEARCH_LOG_DIR", "").strip()
    if log_dir:
        candidates.append(os.path.join(log_dir, "search_events.jsonl"))
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                lines = handle.readlines()
        except Exception:
            continue
        for line in reversed(lines):
            text = line.strip()
            if has_reasoned_decision(text):
                return text
    return None


def load_patrol_route_preview() -> Tuple[Optional[Path], Optional[MarkerArray]]:
    route_file = os.environ.get(
        "DASHBOARD_PATROL_ROUTE",
        str(WORKTREE_OFFICE_WS / "planning" / "office_patrol_route_move_base_executable.yaml"),
    ).strip()
    if not route_file or not os.path.exists(route_file):
        return None, None
    try:
        import yaml

        with open(route_file, "r", encoding="utf-8") as handle:
            route = yaml.safe_load(handle) or {}
    except Exception:
        return None, None

    frame_id = route.get("frame_id", "world")
    path_items = route.get("path_points") or route.get("waypoints") or []
    waypoint_items = route.get("waypoints") or path_items
    if not isinstance(path_items, list) or not path_items:
        return None, None

    path_msg = Path()
    path_msg.header.frame_id = frame_id
    path_msg.header.stamp = rospy.Time(0)
    for item in path_items:
        if not isinstance(item, dict) or not isinstance(item.get("pose"), dict):
            continue
        pose = item["pose"]
        try:
            pose_stamped = PoseStamped()
            pose_stamped.header = path_msg.header
            pose_stamped.pose.position.x = float(pose["x"])
            pose_stamped.pose.position.y = float(pose["y"])
            pose_stamped.pose.position.z = float(pose.get("z", 0.0))
            pose_stamped.pose.orientation.w = 1.0
        except Exception:
            continue
        path_msg.poses.append(pose_stamped)

    markers = MarkerArray()
    for idx, item in enumerate(waypoint_items if isinstance(waypoint_items, list) else []):
        if not isinstance(item, dict) or not isinstance(item.get("pose"), dict):
            continue
        pose = item["pose"]
        try:
            x = float(pose["x"])
            y = float(pose["y"])
        except Exception:
            continue
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = rospy.Time(0)
        marker.ns = "patrol_waypoints_preview"
        marker.id = 100 + idx
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.08
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.48
        marker.scale.y = 0.48
        marker.scale.z = 0.16
        marker.color.r = 1.0
        marker.color.g = 0.28
        marker.color.b = 0.12
        marker.color.a = 0.95
        markers.markers.append(marker)

        label = Marker()
        label.header = marker.header
        label.ns = "patrol_labels_preview"
        label.id = 1000 + idx
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = x
        label.pose.position.y = y
        label.pose.position.z = 0.85
        label.pose.orientation.w = 1.0
        label.scale.z = 0.28
        label.color.r = 1.0
        label.color.g = 1.0
        label.color.b = 1.0
        label.color.a = 1.0
        label.text = "%02d %s" % (idx + 1, str(item.get("name") or item.get("id") or "巡检点"))
        markers.markers.append(label)

    return (path_msg if path_msg.poses else None), (markers if markers.markers else None)


def truncate_text(text: object, limit: int) -> str:
    value = str(text or "").replace("\n", " ").strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "..."


def wrap_text_lines(text: object, limit: int, max_lines: int) -> List[str]:
    value = str(text or "").replace("\n", " ").strip()
    if not value or max_lines <= 0:
        return []
    limit = max(4, int(limit))
    lines: List[str] = []
    while value and len(lines) < max_lines:
        if len(value) <= limit:
            lines.append(value)
            break
        lines.append(value[:limit])
        value = value[limit:].lstrip()
    if value and lines:
        lines[-1] = truncate_text(lines[-1], max(4, limit))
    return lines


def clamp_int(value: int, low: int, high: int) -> int:
    if high < low:
        return int(low)
    return int(max(low, min(high, value)))


def translate_value(value: object, mapping: Dict[str, str]) -> str:
    text = str(value or "-")
    return mapping.get(text, text)


def translate_bool(value: object) -> str:
    if isinstance(value, bool):
        return "是" if value else "否"
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return "是"
    if text in {"false", "0", "no"}:
        return "否"
    if text in {"none", "null", ""}:
        return "-"
    return str(value)


def translate_stage(value: object) -> str:
    return translate_value(
        value,
        {
            "INIT": "初始化",
            "WAIT_FOR_MAP": "等待地图",
            "EXPLORE": "探索",
            "NAVIGATE_TO_FRONTIER": "前往探索边界",
            "NAVIGATE_TO_OBJECT": "前往目标物体",
            "VERIFY_TARGET": "验证目标",
            "SUCCESS": "成功",
            "NAVIGATION_FAILED": "导航失败",
            "VERIFY_FAILED": "验证失败",
            "SEARCH_EXHAUSTED": "搜索结束",
            "ERROR": "错误",
        },
    )


def translate_node(value: object) -> str:
    return translate_value(
        value,
        {
            "CheckMapReady": "检查地图",
            "CheckSceneGraphReady": "检查语义图",
            "ParseInstruction": "解析指令",
            "ResolveTargetCandidates": "解析候选目标",
            "SelectBestCandidate": "选择最佳候选",
            "NavigateToTarget": "导航到目标",
            "NavigateToFrontier": "导航到探索边界",
            "InspectTarget": "检查目标",
            "VerifyTarget": "验证目标",
            "FallbackToNextCandidateOrFrontier": "切换候选或边界",
            "ReportResult": "输出结果",
        },
    )


def translate_target_type(value: object) -> str:
    return translate_value(value, {"frontier": "探索边界", "object": "目标物体", "None": "-", "none": "-"})


def canonical_target_type(value: object) -> str:
    text = str(value or "").strip().lower()
    if "frontier" in text or "探索边界" in text or "未知边界" in text or "探索前沿" in text:
        return "frontier"
    if "object" in text or "目标物体" in text or "物体" in text or "对象" in text:
        return "object"
    return text


def reasoner_field(data: Dict, *keys: str, default: object = "") -> object:
    if not isinstance(data, dict):
        return default
    for key in keys:
        if key in data and data.get(key) not in (None, ""):
            return data.get(key)
    return default


def translate_identifier(value: object) -> str:
    text = str(value or "").strip()
    if text.lower() in {"", "none", "null", "-"}:
        return "-"
    return text


def translate_label_text(value: object) -> str:
    return translate_value(
        value,
        {
            "chair": "椅子",
            "monitor": "显示器",
            "table": "桌子",
            "desk": "桌子",
            "cabinet": "柜子",
            "sofa": "沙发",
            "coffee maker": "咖啡机",
            "coffee_maker": "咖啡机",
            "microwave": "微波炉",
            "printer": "打印机",
            "refrigerator": "冰箱",
            "object": "物体",
        },
    )


def translate_reasoner_type(value: object) -> str:
    return translate_value(
        value,
        {
            "rule": "规则评分",
            "llm": "语言模型排序",
            "vlm_frontier": "视觉模型边界排序",
            "visual_frontier": "视觉模型边界排序",
            "vlm": "视觉语言模型排序",
            "conceptgraph_native": "ConceptGraph对象图",
            "conceptgraph_native_vlm": "ConceptGraph+视觉模型",
            "conceptgraph_native_visual": "ConceptGraph+视觉模型",
            "btgen_primitive_executor": "行为树执行器评分",
        },
    )


def safe_float(value: object, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_angle_rad(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def direction_label_from_degrees(degrees: float) -> str:
    if -25.0 <= degrees <= 25.0:
        return "正前方"
    if 25.0 < degrees <= 75.0:
        return "左前方"
    if -75.0 <= degrees < -25.0:
        return "右前方"
    if degrees > 75.0:
        return "左侧/后方"
    return "右侧/后方"


def translate_direction_hint(value: object) -> str:
    return translate_value(
        value,
        {
            "front": "正前方",
            "front_left": "左前方",
            "front_right": "右前方",
            "left_or_behind": "左侧/后方",
            "right_or_behind": "右侧/后方",
            "None": "-",
            "none": "-",
        },
    )


def decision_dict_from_payload(payload: Dict) -> Dict:
    if isinstance(payload.get("decision"), dict):
        return payload.get("decision") or {}
    return payload if isinstance(payload, dict) else {}


def frontier_decision_parts(payload: Dict) -> Tuple[Dict, Dict, Dict, List[Dict]]:
    payload = payload if isinstance(payload, dict) else {}
    decision = decision_dict_from_payload(payload)
    reasoner = {}
    for container in (decision, payload):
        candidate = container.get("reasoner") if isinstance(container, dict) else None
        if isinstance(candidate, dict) and candidate:
            reasoner = candidate
            break
    parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
    selected = {}
    for container in (reasoner, parsed, decision, payload):
        candidate = container.get("selected_candidate") if isinstance(container, dict) else None
        if isinstance(candidate, dict) and candidate:
            selected = candidate
            break
    rows: List[Dict] = []
    for container in (reasoner, parsed, decision, payload):
        if not isinstance(container, dict):
            continue
        for key in ("candidate_frontiers", "frontier_candidates", "candidates"):
            value = container.get(key)
            if isinstance(value, list):
                rows.extend([item for item in value if isinstance(item, dict)])
                break
        if rows:
            break
    selected_id = str(selected.get("id") or "").strip()
    if not selected_id and canonical_target_type(decision.get("target_type") or payload.get("target_type") or "") == "frontier":
        selected_id = str(decision.get("target_id") or payload.get("target_id") or "").strip()
    if selected and all(str(item.get("id") or "") != selected_id for item in rows):
        rows.insert(0, selected)
    return decision, reasoner, selected, rows


def frontier_short_id(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return "F?"
    if text.startswith("frontier_"):
        suffix = text.rsplit("_", 1)[-1]
        try:
            return "F%d" % int(suffix)
        except Exception:
            return "F" + suffix[-4:]
    if text.lower().startswith("f"):
        return text[:8]
    return "F" + text[-5:]


def goal_dict_from_payload(decision: Dict, payload: Dict) -> Dict:
    if isinstance(decision.get("goal"), dict):
        return decision.get("goal") or {}
    if isinstance(payload.get("goal"), dict):
        return payload.get("goal") or {}
    navigation = payload.get("navigation") if isinstance(payload.get("navigation"), dict) else {}
    if isinstance(navigation.get("goal"), dict):
        return navigation.get("goal") or {}
    return {}


def pose_from_goal_dict(goal: Dict) -> Optional[PoseStamped]:
    if not isinstance(goal, dict):
        return None
    gx = safe_float(goal.get("x"), None)
    gy = safe_float(goal.get("y"), None)
    if gx is None or gy is None:
        return None
    yaw = safe_float(goal.get("yaw"), 0.0) or 0.0
    msg = PoseStamped()
    msg.header.frame_id = str(goal.get("frame_id") or "world")
    msg.pose.position.x = float(gx)
    msg.pose.position.y = float(gy)
    msg.pose.orientation.z = math.sin(float(yaw) / 2.0)
    msg.pose.orientation.w = math.cos(float(yaw) / 2.0)
    return msg


def pose_from_search_payload(payload: Dict) -> Optional[PoseStamped]:
    if not isinstance(payload, dict):
        return None
    decision = decision_dict_from_payload(payload)
    return pose_from_goal_dict(goal_dict_from_payload(decision, payload))


def pose_from_active_patrol_goal(markers: Optional[MarkerArray]) -> Optional[PoseStamped]:
    if markers is None:
        return None
    for marker in markers.markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type not in (Marker.SPHERE, Marker.CYLINDER, Marker.CUBE):
            continue
        msg = PoseStamped()
        msg.header.frame_id = marker.header.frame_id or "world"
        msg.pose = marker.pose
        if msg.pose.orientation.w == 0.0 and msg.pose.orientation.z == 0.0:
            msg.pose.orientation.w = 1.0
        return msg
    return None


def goal_direction_line(goal: Dict, odom: Optional[Odometry]) -> str:
    gx = safe_float(goal.get("x")) if isinstance(goal, dict) else None
    gy = safe_float(goal.get("y")) if isinstance(goal, dict) else None
    if gx is None or gy is None:
        return "选择方向: 等待导航目标点"
    if odom is None:
        return "选择方向: 目标点 x=%.2f  y=%.2f，等待机器人定位" % (gx, gy)
    robot = odom.pose.pose.position
    dx = gx - float(robot.x)
    dy = gy - float(robot.y)
    distance = math.hypot(dx, dy)
    bearing = normalize_angle_rad(math.atan2(dy, dx) - yaw_from_odom(odom))
    bearing_deg = math.degrees(bearing)
    return "选择方向: %s  相对航向=%+.1f度  距离=%.2f米" % (
        direction_label_from_degrees(bearing_deg),
        bearing_deg,
        distance,
    )


def selected_candidate_direction_line(candidate: Dict, payload: Dict, odom: Optional[Odometry]) -> str:
    if isinstance(candidate, dict) and candidate:
        hint = translate_direction_hint(candidate.get("direction_hint", "-"))
        bearing = candidate.get("bearing_deg", None)
        position = candidate.get("position") if isinstance(candidate.get("position"), list) else []
        if len(position) >= 2:
            try:
                gx, gy = float(position[0]), float(position[1])
                if odom is not None:
                    robot = odom.pose.pose.position
                    distance = math.hypot(gx - float(robot.x), gy - float(robot.y))
                    return "%s  相对角=%s度  距离=%.2f米" % (hint, bearing if bearing is not None else "-", distance)
                return "%s  相对角=%s度  位置=(%.2f, %.2f)" % (hint, bearing if bearing is not None else "-", gx, gy)
            except Exception:
                pass
        return "%s  相对角=%s度" % (hint, bearing if bearing is not None else "-")
    decision = decision_dict_from_payload(payload)
    goal = goal_dict_from_payload(decision, payload)
    return goal_direction_line(goal, odom).replace("选择方向: ", "", 1)


def candidate_bearing_from_position(candidate: Dict, odom: Optional[Odometry]) -> Optional[float]:
    if odom is None or not isinstance(candidate, dict):
        return None
    position = candidate.get("position") if isinstance(candidate.get("position"), list) else []
    if len(position) < 2:
        return None
    try:
        robot = odom.pose.pose.position
        dx = float(position[0]) - float(robot.x)
        dy = float(position[1]) - float(robot.y)
        return math.degrees(normalize_angle_rad(math.atan2(dy, dx) - yaw_from_odom(odom)))
    except Exception:
        return None


def semantic_evidence_text(candidate: Dict) -> str:
    evidence = candidate.get("nearby_semantic_evidence") if isinstance(candidate, dict) else None
    if not isinstance(evidence, list) or not evidence:
        score = candidate.get("semantic_score") if isinstance(candidate, dict) else "-"
        return "附近没有已建语义实体，语义分=%s" % score
    parts = []
    for item in evidence[:3]:
        if not isinstance(item, dict):
            continue
        parts.append(
            "%s conf=%s dist=%sm"
            % (
                translate_label_text(item.get("label", "unknown")),
                truncate_text(item.get("confidence", "-"), 5),
                truncate_text(item.get("distance_m", "-"), 5),
            )
        )
    return "附近实体: " + "；".join(parts)


def memory_penalty_text(candidate: Dict) -> str:
    if not isinstance(candidate, dict) or not candidate:
        return ""
    attempt = safe_float(candidate.get("attempt_penalty"), 0.0) or 0.0
    revisit = safe_float(candidate.get("revisit_penalty"), 0.0) or 0.0
    failed = safe_float(candidate.get("failed_penalty"), 0.0) or 0.0
    if attempt <= 0 and revisit <= 0 and failed <= 0:
        return "无明显已尝试/已失败/已访问惩罚"
    return "已尝试=%.1f  已访问=%.1f  失败=%.1f" % (attempt, revisit, failed)


def localize_decision_reason(reason: object) -> str:
    text = str(reason or "").replace("\n", " ").strip()
    if not text:
        return "等待模型或规则返回原因"
    replacements = {
        "selected highest-scoring frontier with": "规则选择综合评分最高的探索边界:",
        "information_gain": "信息增益",
        "travel_cost": "路径代价",
        "attempt_penalty": "重复尝试惩罚",
        "revisit_penalty": "重复访问惩罚",
        "failed_penalty": "失败惩罚",
        "risk_score": "风险",
        "semantic_score": "语义收益",
        "The read operation timed out": "模型读取超时",
        "read operation timed out": "模型读取超时",
        "timed out": "超时",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def translate_reason_text(reason: object) -> str:
    return localize_decision_reason(reason)


def frontier_selection_explanation_lines(
    selected: Dict,
    candidates: List[Dict],
    parsed: Dict,
    decision: Dict,
    payload: Dict,
    odom: Optional[Odometry],
    reason: str,
) -> List[str]:
    selected = selected if isinstance(selected, dict) else {}
    parsed = parsed if isinstance(parsed, dict) else {}
    decision = decision if isinstance(decision, dict) else {}
    target_id = str(selected.get("id") or decision.get("target_id") or payload.get("target_id") or "").strip()
    lines: List[str] = []
    direction = selected_candidate_direction_line(selected, payload, odom)
    score = safe_float(selected.get("score"), 0.0) or 0.0
    info = safe_float(selected.get("information_gain"), 0.0) or 0.0
    cost = safe_float(selected.get("travel_cost"), 0.0) or 0.0
    risk = safe_float(selected.get("risk_score"), 0.0) or 0.0
    semantic = safe_float(selected.get("semantic_score"), 0.0) or 0.0
    attempt = safe_float(selected.get("attempt_penalty"), 0.0) or 0.0
    revisit = safe_float(selected.get("revisit_penalty"), 0.0) or 0.0
    failed = safe_float(selected.get("failed_penalty"), 0.0) or 0.0
    selected_label = frontier_short_id(target_id)
    if target_id:
        lines.append("为什么选%s: %s" % (selected_label, reason))
    else:
        lines.append("为什么选这个点: %s" % reason)
    lines.append("位置依据: %s" % direction)
    lines.append(
        "评分依据: 综合分 %.2f，由信息增益 %.1f、路径代价 %.2f、风险 %.2f、语义收益 %.2f、重复/失败惩罚 %.1f/%.1f/%.1f 共同决定"
        % (score, info, cost, risk, semantic, attempt, revisit, failed)
    )
    semantic_reason = (
        reasoner_field(parsed, "semantic_reason", "语义依据", "语义原因", "语义价值依据")
        or selected.get("semantic_score_reason")
        or semantic_evidence_text(selected)
    )
    map_reason = (
        reasoner_field(parsed, "map_reason", "地图依据", "地图原因", "信息增益依据")
        or selected.get("score_reason")
        or "这个点能继续打开未知区域，同时保持可导航安全距离"
    )
    memory_reason = (
        reasoner_field(parsed, "memory_reason", "避重依据", "避免重复探索依据", "记忆依据")
        or memory_penalty_text(selected)
    )
    if semantic_reason:
        lines.append("语义依据: %s" % semantic_reason)
    if map_reason:
        lines.append("地图依据: %s" % map_reason)
    if memory_reason:
        lines.append("避重依据: %s" % memory_reason)
    rows = [item for item in candidates if isinstance(item, dict)]
    rows.sort(key=lambda item: safe_float(item.get("score"), -1e9) or -1e9, reverse=True)
    if rows:
        rank = next((idx + 1 for idx, item in enumerate(rows) if str(item.get("id") or "") == target_id), None)
        top = "；".join(
            "%s %.2f" % (frontier_short_id(item.get("id") or idx), safe_float(item.get("score"), 0.0) or 0.0)
            for idx, item in enumerate(rows[:4])
        )
        if rank is not None:
            lines.append("候选对比: %s 在%d个候选里排名第%d；Top候选: %s" % (selected_label, len(rows), rank, top))
        else:
            lines.append("候选对比: Top候选: %s" % top)
    return lines


def translate_behavior_tree(value: object) -> str:
    return translate_value(
        value,
        {
            "inspect_place_with_fallback": "巡检地点并支持回退",
            "find_object_with_fallback": "查找物体并支持回退",
        },
    )


def translate_goal_category(value: object) -> str:
    return translate_value(
        value,
        {
            "office": "办公区域",
            "printer": "打印机",
            "coffee_maker": "咖啡机",
            "refrigerator": "冰箱",
        },
    )


def translate_backend(value: object) -> str:
    return translate_value(
        value,
        {
            "grounded_sam": "GroundingDINO+SAM",
            "gsa": "GroundingDINO+SAM",
            "groundingdino_sam": "GroundingDINO+SAM",
            "vlm": "视觉语言模型",
            "dry_run": "模拟感知",
            "conceptgraph": "原生 ConceptGraph",
            "conceptgraph_native": "原生 ConceptGraph",
            "native_conceptgraph": "原生 ConceptGraph",
        },
    )


def translate_observer_state(value: object) -> str:
    return translate_value(
        value,
        {
            "starting": "启动中",
            "waiting_for_topics": "等待传感器话题",
            "updated": "已更新",
            "no_projected_objects": "未投影出实体",
            "perception_backend_unavailable": "感知后端不可用",
            "unsupported_rgb_encoding": "RGB 编码不支持",
            "unsupported_depth_encoding": "深度编码不支持",
            "conceptgraph_native_collecting": "采集关键帧",
            "conceptgraph_native_waiting_for_new_frame": "等待新图像",
            "conceptgraph_native_ready": "等待原生 ConceptGraph 批处理",
            "conceptgraph_native_running": "原生 ConceptGraph 推理中",
            "conceptgraph_native_updated": "原生 ConceptGraph 已更新",
            "conceptgraph_native_failed": "原生 ConceptGraph 失败",
            "conceptgraph_native_missing_output": "原生 ConceptGraph 无输出",
            "conceptgraph_native_timeout": "原生 ConceptGraph 超时",
            "conceptgraph_native_error": "原生 ConceptGraph 错误",
            "error": "错误",
        },
    )


def translate_task_type(value: object) -> str:
    return translate_value(
        value,
        {
            "inspect_place": "巡检/查找区域",
            "find_object": "查找物体",
            "navigate": "导航",
            "explore": "探索",
        },
    )


def translate_task_plan_rows(rows: object) -> List[str]:
    if not isinstance(rows, list):
        return []
    return [translate_node(item) for item in rows]


def parse_patrol_status(text: Optional[str]) -> Dict[str, object]:
    raw = (text or "").strip()
    if not raw:
        return {}
    parts = raw.split()
    event = parts[0] if parts else raw
    fields: Dict[str, str] = {}
    for token in parts[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key.strip()] = value.strip()
    return {"event": event, "fields": fields, "raw": raw}


def translate_auto_patrol_stage(value: object) -> str:
    return translate_value(
        value,
        {
            "idle": "等待任务完成",
            "waiting_for_task_completion": "等待任务完成",
            "started": "已启动巡检执行器",
            "running": "巡检执行中",
            "already_running": "巡检执行中",
            "disabled": "已禁用",
            "stopped": "已停止",
            "failed": "巡检执行失败",
            "start_failed": "巡检启动失败",
            "exited": "巡检已退出",
        },
    )


def translate_patrol_event(value: object) -> str:
    return translate_value(
        value,
        {
            "route_start": "巡检路线启动",
            "route_complete": "巡检完成",
            "move_base_goal_start": "开始前往巡检点",
            "move_base_goal_done": "巡检点到达",
            "move_base_goal_close_enough": "已接近巡检点",
            "move_base_goal_failed": "巡检点导航失败",
            "move_base_goal_timeout": "巡检点超时",
            "cmd_vel_goal_start": "直控前往巡检点",
            "cmd_vel_goal_reached": "直控到达巡检点",
            "cmd_vel_goal_timeout": "直控超时",
            "dwell_start": "到点停留",
            "dwell_done": "停留结束",
            "dry_run": "巡检预演",
        },
    )


def patrol_route_count(route: Optional[Path]) -> int:
    return len(route.poses) if route is not None else 0


def patrol_waypoint_count(markers: Optional[MarkerArray]) -> int:
    if markers is None:
        return 0
    return sum(
        1
        for marker in markers.markers
        if marker.action in (Marker.ADD, Marker.MODIFY) and marker.type in (Marker.CYLINDER, Marker.SPHERE)
    )


def active_patrol_goal_label(markers: Optional[MarkerArray]) -> str:
    if markers is None:
        return "-"
    for marker in markers.markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type == Marker.TEXT_VIEW_FACING and marker.text:
            return marker.text.strip()
    return "-"


def active_patrol_goal_xy(markers: Optional[MarkerArray]) -> Optional[Tuple[float, float]]:
    if markers is None:
        return None
    for marker in markers.markers:
        if marker.action not in (Marker.ADD, Marker.MODIFY):
            continue
        if marker.type in (Marker.SPHERE, Marker.CYLINDER, Marker.CUBE):
            return marker.pose.position.x, marker.pose.position.y
    return None


def bbox_to_display(
    bbox: object,
    source_size: Tuple[int, int],
    display_size: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox]
    except Exception:
        return None
    src_w, src_h = source_size
    dst_w, dst_h = display_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return None
    if 0.0 <= x1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= y2 <= 1.0:
        x1, x2 = x1 * src_w, x2 * src_w
        y1, y2 = y1 * src_h, y2 * src_h
    elif looks_like_1000_grid_bbox((x1, y1, x2, y2), src_w, src_h):
        x1, x2 = x1 * src_w / 1000.0, x2 * src_w / 1000.0
        y1, y2 = y1 * src_h / 1000.0, y2 * src_h / 1000.0
    sx = dst_w / max(float(src_w), 1.0)
    sy = dst_h / max(float(src_h), 1.0)
    px1 = int(max(0, min(dst_w - 1, math.floor(x1 * sx))))
    py1 = int(max(0, min(dst_h - 1, math.floor(y1 * sy))))
    px2 = int(max(px1 + 1, min(dst_w, math.ceil(x2 * sx))))
    py2 = int(max(py1 + 1, min(dst_h, math.ceil(y2 * sy))))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def looks_like_1000_grid_bbox(bbox: Tuple[float, float, float, float], src_w: int, src_h: int) -> bool:
    x1, y1, x2, y2 = bbox
    values = (x1, y1, x2, y2)
    if any(value < 0.0 or value > 1000.0 for value in values):
        return False
    if x2 <= src_w and y2 <= src_h:
        return False
    return x2 > 1.5 * max(float(src_w), 1.0) or y2 > 1.5 * max(float(src_h), 1.0)


def ros_stamp_sec(msg: RosImage) -> Optional[float]:
    try:
        value = float(msg.header.stamp.to_sec())
    except Exception:
        return None
    return value if value > 0.0 else None


def current_detection_payload(
    model_detections: Optional[str],
    model_detections_wall_time: float,
    rgb_msg: RosImage,
) -> Optional[Dict]:
    payload = parse_json_object(model_detections)
    detections = payload.get("detections", []) if payload else []
    if not isinstance(detections, list) or not detections:
        return None
    drawable_detections = [det for det in detections if isinstance(det, dict) and valid_detection_label(det)]
    if not drawable_detections:
        return None
    snapshot_path = str(payload.get("display_rgb_path") or payload.get("rgb_path") or "").strip()
    use_snapshot = bool(snapshot_path)
    try:
        max_wall_age = float(
            os.environ.get(
                "DASHBOARD_RGB_BOX_SNAPSHOT_MAX_WALL_AGE_SEC" if use_snapshot else "DASHBOARD_RGB_BOX_MAX_WALL_AGE_SEC",
                "8.0" if use_snapshot else "1.2",
            )
        )
    except Exception:
        max_wall_age = 8.0 if use_snapshot else 6.0
    if not model_detections_wall_time or time.monotonic() - model_detections_wall_time > max_wall_age:
        return None
    try:
        max_stamp_delta = float(os.environ.get("DASHBOARD_RGB_BOX_MAX_STAMP_DELTA_SEC", "0.08"))
    except Exception:
        max_stamp_delta = 0.45
    det_stamp = safe_float(payload.get("stamp"), None)
    rgb_stamp = ros_stamp_sec(rgb_msg)
    if not use_snapshot and det_stamp is not None and rgb_stamp is not None and abs(float(rgb_stamp) - float(det_stamp)) > max_stamp_delta:
        return None
    source_kf = payload.get("source_keyframe_id")
    if payload.get("bbox_source") == "conceptgraph_gsa" and source_kf is None:
        return None
    return payload


def detection_payload_stale_reason(
    model_detections: Optional[str],
    model_detections_wall_time: float,
    rgb_msg: Optional[RosImage],
) -> str:
    payload = parse_json_object(model_detections)
    detections = payload.get("detections", []) if payload else []
    if not payload:
        return "等待检测结果"
    if not isinstance(detections, list) or not detections:
        return "当前帧无检测框"
    if not any(isinstance(det, dict) and valid_detection_label(det) for det in detections):
        return "当前帧无置信度>=0.50的有效检测框"
    snapshot_path = str(payload.get("display_rgb_path") or payload.get("rgb_path") or "").strip()
    use_snapshot = bool(snapshot_path)
    try:
        max_wall_age = float(
            os.environ.get(
                "DASHBOARD_RGB_BOX_SNAPSHOT_MAX_WALL_AGE_SEC" if use_snapshot else "DASHBOARD_RGB_BOX_MAX_WALL_AGE_SEC",
                "8.0" if use_snapshot else "1.2",
            )
        )
    except Exception:
        max_wall_age = 8.0 if use_snapshot else 6.0
    wall_age = max(0.0, time.monotonic() - model_detections_wall_time) if model_detections_wall_time else 1e9
    if wall_age > max_wall_age:
        return "检测结果已过期 %.1fs" % wall_age
    if rgb_msg is not None and not use_snapshot:
        try:
            max_stamp_delta = float(os.environ.get("DASHBOARD_RGB_BOX_MAX_STAMP_DELTA_SEC", "0.08"))
        except Exception:
            max_stamp_delta = 0.45
        det_stamp = safe_float(payload.get("stamp"), None)
        rgb_stamp = ros_stamp_sec(rgb_msg)
        if det_stamp is not None and rgb_stamp is not None and abs(float(rgb_stamp) - float(det_stamp)) > max_stamp_delta:
            return "检测帧和RGB不同步 %.2fs" % abs(float(rgb_stamp) - float(det_stamp))
    if payload.get("bbox_source") == "conceptgraph_gsa" and payload.get("source_keyframe_id") is None:
        return "ConceptGraph检测缺少关键帧编号"
    return ""


def detection_snapshot_image(payload: Optional[Dict]) -> Optional[Image.Image]:
    if not isinstance(payload, dict):
        return None
    path_text = str(payload.get("display_rgb_path") or payload.get("rgb_path") or "").strip()
    if not path_text:
        return None
    try:
        path = FsPath(path_text)
        if not path.exists():
            return None
        return Image.open(str(path)).convert("RGB")
    except Exception:
        return None


def draw_rgb_detections(
    image: Image.Image,
    source_size: Tuple[int, int],
    model_detections: Optional[object],
) -> None:
    payload = model_detections if isinstance(model_detections, dict) else parse_json_object(model_detections)
    detections = payload.get("detections", []) if payload else []
    if not isinstance(detections, list):
        return

    draw = ImageDraw.Draw(image)
    drawn = 0
    for idx, det in enumerate(detections):
        if not isinstance(det, dict):
            continue
        label = valid_detection_label(det)
        if not label:
            continue
        box = bbox_to_display(det.get("bbox") or det.get("box") or det.get("bbox_2d"), source_size, image.size)
        if box is None:
            continue
        color = label_color(label)
        x1, y1, x2, y2 = box
        width = max(2, min(5, image.size[0] // 180))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        conf = det.get("confidence", None)
        if isinstance(conf, (float, int)):
            text = "%s %.2f" % (label, float(conf))
        else:
            text = label
        try:
            bbox_text = draw.textbbox((x1, y1), text)
        except Exception:
            bbox_text = (x1, y1, x1 + len(text) * 7, y1 + 14)
        pad = 4
        label_y = y1 - (bbox_text[3] - bbox_text[1]) - pad * 2 - 2
        if label_y < 2:
            label_y = y1 + 2
        label_box = (
            x1,
            label_y,
            min(image.size[0] - 1, x1 + (bbox_text[2] - bbox_text[0]) + pad * 2),
            label_y + (bbox_text[3] - bbox_text[1]) + pad * 2,
        )
        draw.rectangle(label_box, fill=color, outline=color, width=1)
        draw.text((label_box[0] + pad, label_box[1] + pad), text, fill=(5, 7, 10))
        drawn += 1
        if drawn >= 12:
            break


def valid_detection_label(det: Dict) -> str:
    """Return a drawable object label, or an empty string for non-detections."""

    raw = str(det.get("label") or det.get("class") or det.get("name") or "").strip()
    label = compact_label(raw)
    if not label:
        return ""
    if label.lower() in {"object", "unknown", "none", "background", "door"} or door_like_label(raw):
        return ""
    conf = safe_float(det.get("confidence"), None)
    if conf is None:
        return ""
    try:
        min_conf = float(os.environ.get("DASHBOARD_RGB_BOX_MIN_CONFIDENCE", "0.50"))
    except Exception:
        min_conf = 0.50
    if float(conf) < min_conf:
        return ""
    return label


def pil_to_photoimage(image: Image.Image) -> tk.PhotoImage:
    buffer = BytesIO()
    image.save(buffer, format="PPM")
    return tk.PhotoImage(data=buffer.getvalue(), format="PPM")


class Dashboard:
    def __init__(self, state: SharedState) -> None:
        self.state = state
        self.root = tk.Tk()
        self.root.title("Lightweight Mapping + ConceptGraph 实时地图")
        self.root.configure(bg=CANVAS_BG)
        self.canvas = tk.Canvas(self.root, bg=CANVAS_BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.tag_bind("mode_unknown", "<Button-1>", lambda _event: self.set_display_mode("unknown"))
        self.canvas.tag_bind("mode_patrol", "<Button-1>", lambda _event: self.set_display_mode("patrol"))
        self.images = []
        self.font_title = ("Sans", 18, "bold")
        self.font_subtitle = ("Sans", 10)
        self.font_wait = ("Sans", 16)
        self.rgb_topic = os.environ.get("DASHBOARD_RGB_TOPIC", "/smart_car/depth_camera/rgb/image_raw")
        default_geometry = "%dx%d+0+0" % (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        geometry = os.environ.get("DASHBOARD_GEOMETRY", default_geometry)
        self.root.geometry(geometry)
        if os.environ.get("DASHBOARD_BORDERLESS", "true").lower() not in ("0", "false", "no"):
            self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)

    def run(self) -> None:
        self.root.after(100, self.refresh)
        self.root.mainloop()

    def set_display_mode(self, mode: str) -> None:
        self.state.set_display_mode(mode)

    def refresh(self) -> None:
        try:
            self.draw()
        except Exception:
            traceback.print_exc()
            self.canvas.delete("all")
            self.images.clear()
            self.canvas.create_rectangle(
                0,
                0,
                max(900, self.root.winfo_width(), self.canvas.winfo_width()),
                max(700, self.root.winfo_height(), self.canvas.winfo_height()),
                fill=CANVAS_BG,
                outline="",
            )
            self.canvas.create_text(
                24,
                40,
                anchor="nw",
                text="Dashboard 绘制异常，详见 runtime_logs/mapping_semantic_planning_dashboard.log",
                fill="#ff6b6b",
                font=self.font_title,
            )
        self.root.after(200, self.refresh)

    def draw(self) -> None:
        (
            display_mode,
            grids,
            paths,
            path_times,
            markers,
            odom,
            _goal,
            rgb,
            rgb_wall_time,
            fusion_status,
            fusion_status_wall_time,
            model_status,
            model_status_wall_time,
            model_detections,
            model_detections_wall_time,
            search_status,
            search_status_wall_time,
            search_decision,
            search_decision_wall_time,
            search_markers,
            search_markers_wall_time,
            latest_reasoned_decision,
            latest_reasoned_decision_wall_time,
            task_plan,
            task_plan_wall_time,
            patrol_status,
            patrol_status_wall_time,
            patrol_route,
            patrol_route_wall_time,
            patrol_waypoints,
            patrol_waypoints_wall_time,
            active_patrol_goal,
            active_patrol_goal_wall_time,
        ) = self.state.snapshot()
        width = max(900, self.root.winfo_width(), self.canvas.winfo_width())
        height = max(700, self.root.winfo_height(), self.canvas.winfo_height())
        self.canvas.delete("all")
        self.images.clear()

        margin = max(8, min(14, width // 140))
        gap = max(8, min(14, width // 160))
        total_w = max(1, width - margin * 2)
        total_h = max(1, height - margin * 2)
        aspect = float(width) / float(max(1, height))

        min_col_w = min(420, max(320, (total_w - gap) // 2))
        left_target = int(total_w * (0.42 if aspect >= 1.25 else 0.44))
        left_w = clamp_int(left_target, min_col_w, total_w - gap - min_col_w)
        right_w = max(min_col_w, total_w - gap - left_w)
        left_h = total_h

        lio_h = clamp_int(int(left_h * 0.24), 180, max(180, int(left_h * 0.32)))
        local_h = clamp_int(int(left_h * 0.25), 170, max(170, int(left_h * 0.32)))
        rgb_h = left_h - lio_h - local_h - gap * 2
        if rgb_h < 260:
            shortage = 260 - rgb_h
            reduce_lio = min(shortage // 2 + shortage % 2, max(0, lio_h - 150))
            reduce_local = min(shortage // 2, max(0, local_h - 150))
            lio_h -= reduce_lio
            local_h -= reduce_local
            rgb_h = left_h - lio_h - local_h - gap * 2

        semantic_h = clamp_int(int(left_h * 0.62), 360, max(360, left_h - gap - 260))
        feedback_h = left_h - semantic_h - gap
        if feedback_h < 240:
            semantic_h = max(320, left_h - gap - 240)
            feedback_h = left_h - semantic_h - gap

        lio_rect = (margin, margin, left_w, lio_h)
        max_task_w = max(150, min(360, left_w - gap - 260))
        frontier_panel_w = clamp_int(int(local_h), 150, max_task_w)
        local_map_w = max(220, left_w - frontier_panel_w - gap)
        local_rect = (margin, margin + lio_h + gap, local_map_w, local_h)
        frontier_decision_rect = (
            margin + local_map_w + gap,
            margin + lio_h + gap,
            frontier_panel_w,
            local_h,
        )
        rgb_rect = (margin, margin + lio_h + gap + local_h + gap, left_w, rgb_h)
        semantic_rect = (margin + left_w + gap, margin, right_w, semantic_h)
        feedback_rect = (margin + left_w + gap, margin + semantic_h + gap, right_w, feedback_h)

        lio_grid = grids.get("lio")
        semantic_grid = grids.get("semantic")
        common_crop = compute_common_crop(lio_grid, semantic_grid, odom)
        search_payload = parse_json_object(search_status)
        display_mode = effective_display_mode(
            display_mode,
            search_payload,
            patrol_status,
            patrol_status_wall_time,
            active_patrol_goal_wall_time,
        )
        show_patrol = display_mode == "patrol"
        lio_panel_title = "LIO 实时栅格图"
        lio_panel_base = lio_grid
        semantic_base = lio_grid
        if semantic_base is not None and show_patrol:
            semantic_crop = compute_patrol_crop(
                semantic_base,
                odom,
                markers,
                patrol_route,
                patrol_waypoints,
                active_patrol_goal,
            )
        else:
            semantic_crop = object_crop(semantic_base, odom, markers) if semantic_base is not None else common_crop
        frontier_overlay_payload = parse_json_object(search_decision) or parse_json_object(latest_reasoned_decision)
        task_active = search_task_active(search_payload)
        patrol_active = patrol_runtime_active(
            search_payload,
            patrol_status,
            patrol_status_wall_time,
            active_patrol_goal_wall_time,
        )
        overlay_enabled = navigation_overlay_enabled(search_payload, patrol_active)
        global_path = None
        local_path = None
        if overlay_enabled:
            global_path = fresh_path(paths, path_times, "global") or paths.get("service_global")
            local_path = fresh_path(paths, path_times, "local") or paths.get("service_local")
        self.draw_panel(
            lio_panel_title,
            lio_rect,
            lio_panel_base,
            "lio",
            crop=common_crop,
            odom=odom,
        )
        self.draw_panel(
            "ConceptGraph 实时语义图" if not show_patrol else "巡检语义图 / 巡检点",
            semantic_rect,
            semantic_base,
            "semantic",
            crop=semantic_crop or common_crop,
            odom=odom,
            markers=markers,
            patrol_route=patrol_route,
            patrol_waypoints=patrol_waypoints,
            active_patrol_goal=active_patrol_goal,
            show_patrol_overlay=show_patrol,
            search_markers=search_markers if not show_patrol else None,
            global_path=global_path,
            frontier_overlay_payload=frontier_overlay_payload if not show_patrol else None,
        )
        self.draw_panel(
            "局部路径规划图" if not show_patrol else "巡检局部路径规划图",
            local_rect,
            grids.get("local"),
            "local",
            crop=None,
            odom=odom,
            global_path=global_path,
            local_path=local_path,
            patrol_route=patrol_route,
            patrol_waypoints=patrol_waypoints,
            active_patrol_goal=active_patrol_goal,
            show_patrol_overlay=show_patrol,
        )
        self.draw_frontier_decision_panel(
            "任务/Frontier",
            frontier_decision_rect,
            display_mode,
            search_status,
            search_status_wall_time,
            search_decision,
            search_decision_wall_time,
            latest_reasoned_decision,
            latest_reasoned_decision_wall_time,
            task_plan,
            task_plan_wall_time,
            patrol_status,
            patrol_status_wall_time,
            active_patrol_goal,
            active_patrol_goal_wall_time,
            odom,
        )
        self.draw_rgb_panel("RGB + 检测框", rgb_rect, rgb, rgb_wall_time, model_detections, model_detections_wall_time)
        if show_patrol:
            self.draw_patrol_feedback_panel(
                "功能展示 / 巡检模式",
                feedback_rect,
                display_mode,
                search_payload,
                patrol_status,
                patrol_status_wall_time,
                patrol_route,
                patrol_route_wall_time,
                patrol_waypoints,
                patrol_waypoints_wall_time,
                active_patrol_goal,
                active_patrol_goal_wall_time,
                fusion_status,
                fusion_status_wall_time,
                paths,
                path_times,
                grids,
                markers,
            )
        else:
            self.draw_frontier_reason_panel(
                "Frontier 选择原因",
                feedback_rect,
                display_mode,
                search_status,
                search_status_wall_time,
                search_decision,
                search_decision_wall_time,
                latest_reasoned_decision,
                latest_reasoned_decision_wall_time,
                odom,
            )

    def draw_panel(
        self,
        title: str,
        rect: Tuple[int, int, int, int],
        grid_msg: Optional[OccupancyGrid],
        mode: str,
        crop: Optional[Crop],
        odom: Optional[Odometry],
        markers: Optional[MarkerArray] = None,
        global_path: Optional[Path] = None,
        local_path: Optional[Path] = None,
        patrol_route: Optional[Path] = None,
        patrol_waypoints: Optional[MarkerArray] = None,
        active_patrol_goal: Optional[MarkerArray] = None,
        show_patrol_overlay: bool = False,
        live_lio_overlay: Optional[OccupancyGrid] = None,
        search_markers: Optional[MarkerArray] = None,
        frontier_overlay_payload: Optional[Dict] = None,
    ) -> None:
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 42, fill="#111722", outline="")
        self.canvas.create_text(
            x + 16,
            y + 10,
            anchor="nw",
            text=title,
            fill=TITLE_COLOR,
            font=self.font_title,
        )
        content_x = x + 10
        content_y = y + 44
        content_w = w - 20
        content_h = h - 54
        if grid_msg is None:
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="等待地图话题...",
                fill=MUTED_COLOR,
                font=self.font_wait,
            )
            return

        render = colorize_grid(grid_msg, mode, crop)
        image, dx, dy = fit_image_to_panel(render.image, content_w, content_h)
        draw_live_lio_overlay(image, grid_msg, render.crop, live_lio_overlay)
        if mode == "semantic":
            draw_semantic_markers(image, grid_msg, render.crop, markers)
            draw_path(image, grid_msg, render.crop, global_path, (82, 196, 255), 5)
            draw_decision_goal_line(image, grid_msg, render.crop, frontier_overlay_payload, odom)
            draw_frontier_semantic_overlay(image, grid_msg, render.crop, search_markers, odom)
            draw_frontier_payload_overlay(image, grid_msg, render.crop, frontier_overlay_payload)
        if mode == "local":
            draw_path(image, grid_msg, render.crop, global_path, (82, 196, 255), 4)
            draw_path(image, grid_msg, render.crop, local_path, (255, 226, 69), 7)
        if show_patrol_overlay:
            draw_patrol_markers(image, grid_msg, render.crop, patrol_waypoints, active_patrol_goal)
        draw_robot(image, grid_msg, render.crop, odom)
        draw_map_frame(image, render.crop, grid_msg.info.resolution)

        photo = pil_to_photoimage(image)
        self.images.append(photo)
        self.canvas.create_image(content_x + dx, content_y + dy, image=photo, anchor="nw")
        self.canvas.create_rectangle(
            content_x + dx,
            content_y + dy,
            content_x + dx + image.size[0],
            content_y + dy + image.size[1],
            outline="#4d5a68",
            width=1,
        )

    def draw_frontier_decision_panel(
        self,
        title: str,
        rect: Tuple[int, int, int, int],
        display_mode: str,
        search_status: Optional[str],
        search_status_wall_time: float,
        search_decision: Optional[str],
        search_decision_wall_time: float,
        latest_reasoned_decision: Optional[str],
        latest_reasoned_decision_wall_time: float,
        task_plan: Optional[str],
        task_plan_wall_time: float,
        patrol_status: Optional[str],
        patrol_status_wall_time: float,
        active_patrol_goal: Optional[MarkerArray],
        active_patrol_goal_wall_time: float,
        odom: Optional[Odometry],
    ) -> None:
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 42, fill="#111722", outline="")

        content_x = x + 12
        content_y = y + 52
        content_w = max(1, w - 24)
        content_h = max(1, h - 64)

        search = parse_json_object(search_status)
        full_payload = parse_json_object(search_decision)
        latest_payload = parse_json_object(latest_reasoned_decision)
        if not latest_payload:
            latest_payload = parse_json_object(latest_reasoned_decision_from_log())
        payload = full_payload or latest_payload or search
        task = parse_json_object(task_plan) or parse_json_object((payload or {}).get("task_plan"))
        task_execution = payload.get("task_execution") if isinstance(payload.get("task_execution"), dict) else {}
        blackboard = task_execution.get("blackboard") if isinstance(task_execution.get("blackboard"), dict) else {}
        auto_patrol = search.get("auto_patrol") if isinstance(search.get("auto_patrol"), dict) else {}
        patrol_active = patrol_runtime_active(
            search,
            patrol_status,
            patrol_status_wall_time,
            active_patrol_goal_wall_time,
        )
        panel_title = "任务/巡检状态" if (display_mode == "patrol" or patrol_active) else title
        self.canvas.create_text(x + 12, y + 10, anchor="nw", text=panel_title, fill=TITLE_COLOR, font=("Sans", 13, "bold"))

        instruction = (
            task.get("instruction")
            or task.get("raw_instruction")
            or task.get("user_instruction")
            or task.get("current_task")
            or task.get("description")
            or blackboard.get("instruction")
            or blackboard.get("current_task")
            or payload.get("instruction")
            or payload.get("current_task")
            or (payload.get("task_plan") if isinstance(payload.get("task_plan"), str) else "")
            or ""
        )
        if not instruction:
            active_node = task_execution.get("active_node") or search.get("active_node") or ""
            instruction = translate_node(active_node) if active_node else ""
        if not instruction:
            instruction = "等待任务"

        self.canvas.create_rectangle(content_x, content_y, content_x + content_w, y + h - 12, fill="#101721", outline="#2a9fd6", width=1)
        task_box_h = max(58, min(82, int(content_h * 0.32)))
        task_lines = wrap_text_lines(instruction, max(7, content_w // 14), max(1, task_box_h // 31))
        line_h = 31
        yy = content_y + max(10, int((task_box_h - len(task_lines) * line_h) / 2))
        for idx, line in enumerate(task_lines):
            self.canvas.create_text(
                x + w / 2,
                yy,
                anchor="n",
                text=line,
                fill="#fff4bf" if instruction != "等待任务" else MUTED_COLOR,
                font=("Sans", 18, "bold"),
            )
            yy += line_h
        if display_mode == "patrol" or patrol_active:
            completion = (
                task_execution.get("task_completion")
                if isinstance(task_execution.get("task_completion"), dict)
                else {}
            )
            verification = search.get("verification") if isinstance(search.get("verification"), dict) else {}
            decision = search.get("decision") if isinstance(search.get("decision"), dict) else {}
            patrol = parse_patrol_status(patrol_status)
            patrol_fields = patrol.get("fields") if isinstance(patrol.get("fields"), dict) else {}
            auto_stage = translate_auto_patrol_stage(auto_patrol.get("stage") or "idle")
            patrol_event = translate_patrol_event(patrol.get("event") or "-")
            patrol_label = active_patrol_goal_label(active_patrol_goal)
            patrol_xy = active_patrol_goal_xy(active_patrol_goal)
            patrol_age = max(0.0, time.monotonic() - patrol_status_wall_time) if patrol_status_wall_time else 0.0
            completion_reason = (
                auto_patrol.get("trigger_reason")
                or completion.get("completion_reason")
                or verification.get("reason")
                or search.get("reason")
                or ""
            )
            target_text = (
                str(verification.get("target") or "")
                or str(completion.get("target") or "")
                or str(decision.get("target_id") or search.get("target_id") or "")
            )
            object_text = str(verification.get("object_id") or completion.get("object_id") or search.get("target_id") or "-")
            info_y = content_y + task_box_h + 8
            body_bottom = y + h - 12
            block_gap = 8
            available_h = max(96, body_bottom - info_y)
            block_h = max(60, int((available_h - block_gap * 2) / 3))
            text_limit = max(16, content_w // 8)

            cards = [
                (
                    "任务判定",
                    "#ffd966",
                    [
                        "当前状态: %s" % ("已完成目标确认" if str(completion.get("status") or "").lower() == "completed" else "等待任务完成"),
                        "确认目标: %s / %s" % (translate_label_text(target_text or "-"), object_text),
                        "世界模型确认: %s" % ("是" if bool(search.get("world_model_verified")) else "否"),
                    ],
                ),
                (
                    "巡检接管",
                    "#4af574",
                    [
                        "执行阶段: %s" % auto_stage,
                        "当前事件: %s  延迟 %.1f 秒" % (patrol_event, patrol_age),
                        "当前巡检点: %s" % (
                            patrol_label
                            if patrol_label and patrol_label != "-"
                            else str(patrol_fields.get("name") or patrol_fields.get("index") or "等待巡检点")
                        ),
                    ],
                ),
                (
                    "接管依据",
                    "#86e1ff",
                    [
                        truncate_text(line, text_limit)
                        for line in wrap_text_lines(
                            localize_decision_reason(completion_reason) or "等待新的任务判定信息",
                            text_limit,
                            3,
                        )
                    ],
                ),
            ]
            if patrol_xy is not None:
                cards[1][2].append("巡检点坐标: x=%.2f  y=%.2f" % (patrol_xy[0], patrol_xy[1]))
            if odom is not None:
                cards[0][2].append(
                    "当前位置: x=%.2f  y=%.2f"
                    % (float(odom.pose.pose.position.x), float(odom.pose.pose.position.y))
                )

            for idx, (card_title, accent, rows) in enumerate(cards):
                card_y = info_y + idx * (block_h + block_gap)
                card_h = min(block_h, body_bottom - card_y)
                if card_h <= 10:
                    break
                self.canvas.create_rectangle(
                    content_x,
                    card_y,
                    content_x + content_w,
                    card_y + card_h,
                    fill="#0f1821",
                    outline="#2e3845",
                    width=1,
                )
                self.canvas.create_rectangle(content_x, card_y, content_x + 5, card_y + card_h, fill=accent, outline="")
                self.canvas.create_text(
                    content_x + 10,
                    card_y + 8,
                    anchor="nw",
                    text=card_title,
                    fill=accent,
                    font=("Sans", 10, "bold"),
                )
                row_y = card_y + 28
                row_limit = max(2, int((card_h - 32) / 18))
                for row in rows[:row_limit]:
                    self.canvas.create_text(
                        content_x + 10,
                        row_y,
                        anchor="nw",
                        text=truncate_text(str(row), text_limit + 4),
                        fill="#dbe7ef",
                        font=("Sans", 9, "bold" if card_title != "接管依据" and row_y == card_y + 28 else "normal"),
                    )
                    row_y += 18
            return
        info_y = content_y + task_box_h + 8
        selected_payload = full_payload or latest_payload or search
        _decision, _reasoner, selected, candidates = frontier_decision_parts(selected_payload)
        selected_id = str(selected.get("id") or _decision.get("target_id") or "").strip()
        if selected or candidates:
            self.canvas.create_rectangle(content_x, info_y, content_x + content_w, y + h - 12, fill="#0f1821", outline="#2e3845", width=1)
            self.canvas.create_text(content_x + 8, info_y + 7, anchor="nw", text="frontier评分", fill="#86e1ff", font=("Sans", 8, "bold"))
            rows = [item for item in candidates if isinstance(item, dict)]
            if selected and all(str(item.get("id") or "") != selected_id for item in rows):
                rows.insert(0, selected)
            rows.sort(key=lambda item: safe_float(item.get("score"), -1e9) or -1e9, reverse=True)
            row_y = info_y + 25
            max_rows = max(1, int((y + h - 18 - row_y) / 18))
            for item in rows[:max_rows]:
                cid = str(item.get("id") or "-")
                mark = "■" if cid == selected_id else "●"
                color = "#4af574" if cid == selected_id else "#ffd966"
                text = "%s %s score %.1f info %.0f sem %.2f risk %.2f" % (
                    mark,
                    frontier_short_id(cid),
                    safe_float(item.get("score"), 0.0) or 0.0,
                    safe_float(item.get("information_gain"), 0.0) or 0.0,
                    safe_float(item.get("semantic_score"), 0.0) or 0.0,
                    safe_float(item.get("risk_score"), 0.0) or 0.0,
                )
                self.canvas.create_text(content_x + 8, row_y, anchor="nw", text=truncate_text(text, max(14, content_w // 7)), fill=color, font=("Sans", 8, "bold" if cid == selected_id else "normal"))
                row_y += 18
            reason = selected.get("score_reason") or selected.get("semantic_score_reason") or selected_payload.get("reason") or ""
            if reason and row_y < y + h - 28:
                self.canvas.create_text(
                    content_x + 8,
                    row_y + 2,
                    anchor="nw",
                    text=truncate_text("选择条件: " + translate_reason_text(reason), max(14, content_w // 7)),
                    fill="#dbe7ef",
                    font=("Sans", 8, "bold"),
                )
        return

        full_decision = full_payload.get("decision") if isinstance(full_payload.get("decision"), dict) else {}
        full_reasoner = full_decision.get("reasoner") if isinstance(full_decision.get("reasoner"), dict) else {}
        latest_decision = latest_payload.get("decision") if isinstance(latest_payload.get("decision"), dict) else {}
        latest_reasoner = latest_decision.get("reasoner") if isinstance(latest_decision.get("reasoner"), dict) else {}
        search_reasoner = search.get("reasoner") if isinstance(search.get("reasoner"), dict) else {}

        payload = full_payload or latest_payload or search
        decision = full_decision or latest_decision or decision_dict_from_payload(search)
        reasoner = full_reasoner or latest_reasoner or search_reasoner
        parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
        selected = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}
        candidates = reasoner.get("candidate_frontiers") if isinstance(reasoner.get("candidate_frontiers"), list) else []
        age = 0.0
        if full_payload and search_decision_wall_time:
            age = max(0.0, time.monotonic() - search_decision_wall_time)
        elif latest_payload and latest_reasoned_decision_wall_time:
            age = max(0.0, time.monotonic() - latest_reasoned_decision_wall_time)
        elif search_status_wall_time:
            age = max(0.0, time.monotonic() - search_status_wall_time)

        if not decision and not reasoner:
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="等待 frontier 决策...",
                fill=MUTED_COLOR,
                font=("Sans", 10),
            )
            return

        target_type_raw = canonical_target_type(
            decision.get("target_type")
            or reasoner_field(parsed, "target_type", "目标类型", "目标类别", "类型")
            or ""
        )
        target_type = translate_target_type(target_type_raw or "-")
        target_id = translate_identifier(
            decision.get("target_id")
            or reasoner_field(parsed, "target_id", "候选编号", "候选ID", "目标编号", "目标ID", "编号")
            or "-"
        )
        if not candidates:
            candidates = [selected] if selected else []

        selected_id = str(selected.get("id") or target_id or "-")
        direction = selected_candidate_direction_line(selected, payload, odom)
        self.canvas.create_rectangle(content_x, content_y, content_x + content_w, content_y + 62, fill="#101721", outline="#2c3746", width=1)
        self.canvas.create_text(content_x + 10, content_y + 8, anchor="nw", text="选中边界", fill=MUTED_COLOR, font=("Sans", 8))
        self.canvas.create_text(
            content_x + 10,
            content_y + 25,
            anchor="nw",
            text=selected_id.replace("frontier_", "F"),
            fill="#ffd966",
            font=("Sans", 15, "bold"),
        )
        self.canvas.create_text(
            content_x + 86,
            content_y + 28,
            anchor="nw",
            text=truncate_text(direction, max(12, text_limit - 10)),
            fill="#dbe7ef",
            font=("Sans", 8),
        )
        metric_line = "信息=%s  语义=%s  风险=%s" % (
            truncate_text(selected.get("information_gain", "-"), 6),
            truncate_text(selected.get("semantic_score", "-"), 7),
            truncate_text(selected.get("risk_score", "-"), 5),
        )
        self.canvas.create_text(
            content_x + 10,
            content_y + 46,
            anchor="nw",
            text=truncate_text(metric_line, max(16, content_w // 9)),
            fill="#86e1ff",
            font=("Sans", 8, "bold"),
        )

        evidence = selected.get("nearby_semantic_evidence") if isinstance(selected.get("nearby_semantic_evidence"), list) else []
        label_counts: Dict[str, int] = {}
        for item in evidence:
            if not isinstance(item, dict):
                continue
            label = translate_label_text(item.get("label", "物体"))
            label_counts[label] = label_counts.get(label, 0) + 1
        count_items = sorted(label_counts.items(), key=lambda row: (-row[1], row[0]))
        count_text = "、".join("%s×%d" % (label, count) for label, count in count_items)
        if not count_text:
            count_text = "暂无邻近语义实体"

        block_y = content_y + 72
        block_bottom = y + h - 10
        self.canvas.create_rectangle(content_x, block_y, content_x + content_w, block_bottom, fill="#0f1821", outline="#2a9fd6", width=1)
        block_limit = max(14, content_w // 11)
        y_cursor = block_y + 7
        self.canvas.create_text(
            content_x + 8,
            y_cursor,
            anchor="nw",
            text="获取语义块: %d个实体 / %d类" % (len(evidence), len(label_counts)),
            fill="#dffbf0",
            font=("Sans", 8, "bold"),
        )
        y_cursor += 17
        for line in wrap_text_lines("类别统计: " + count_text, block_limit, 2):
            if y_cursor > block_bottom - 18:
                break
            self.canvas.create_text(
                content_x + 8,
                y_cursor,
                anchor="nw",
                text=line,
                fill="#dbe7ef",
                font=("Sans", 8),
            )
            y_cursor += 17
        if evidence:
            if y_cursor <= block_bottom - 18:
                self.canvas.create_text(content_x + 8, y_cursor, anchor="nw", text="最近实体", fill="#ffd966", font=("Sans", 8, "bold"))
                y_cursor += 16
            shown = 0
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                if y_cursor > block_bottom - 18:
                    break
                label = translate_label_text(item.get("label", "物体"))
                conf = safe_float(item.get("confidence"), 0.0) or 0.0
                dist = safe_float(item.get("distance_m"), 0.0) or 0.0
                oid = str(item.get("id") or "").replace("marker_semantic_lio_fusion_objects_", "m").replace("online_obj_", "o")
                text = "%s  置信%.2f  距%.2fm  %s" % (label, conf, dist, oid)
                self.canvas.create_text(content_x + 8, y_cursor, anchor="nw", text=truncate_text(text, block_limit + 5), fill="#bfffe6", font=("Sans", 8))
                y_cursor += 16
                shown += 1
            remaining = max(0, len(evidence) - shown)
            if remaining and y_cursor <= block_bottom - 15:
                self.canvas.create_text(
                    content_x + 8,
                    y_cursor,
                    anchor="nw",
                    text="其余%d个实体已计入类别统计" % remaining,
                    fill=MUTED_COLOR,
                    font=("Sans", 8),
                )
        else:
            self.canvas.create_text(content_x + 8, y_cursor, anchor="nw", text="该边界附近还没有可用语义实体", fill=MUTED_COLOR, font=("Sans", 8))
        return

        candidate_rows = [item for item in candidates if isinstance(item, dict)]
        if selected and all(str(item.get("id") or "") != selected_id for item in candidate_rows):
            candidate_rows.insert(0, selected)
        candidate_rows.sort(key=lambda item: safe_float(item.get("score"), -1e9) or -1e9, reverse=True)

        self.canvas.create_text(
            content_x,
            content_y - 4,
            anchor="nw",
            text=truncate_text("%s %s  %.1fs" % (target_type, target_id, age), text_limit),
            fill="#86e1ff",
            font=("Sans", 10, "bold"),
        )
        graph_h = max(104, min(142, int(content_h * 0.42)))
        graph_y = content_y + 22
        self.canvas.create_rectangle(content_x, graph_y, content_x + content_w, graph_y + graph_h, fill="#101721", outline="#2c3746", width=1)

        selected_label = selected_id.replace("frontier_", "F")[:8]
        node_x = content_x + 12
        node_y = graph_y + 28
        node_w = max(72, min(94, int(content_w * 0.36)))
        node_h = 52
        self.canvas.create_rectangle(node_x, node_y, node_x + node_w, node_y + node_h, fill="#26210f", outline="#ffd966", width=2)
        self.canvas.create_text(node_x + 8, node_y + 7, anchor="nw", text="已选", fill="#ffd966", font=("Sans", 9, "bold"))
        self.canvas.create_text(node_x + 8, node_y + 25, anchor="nw", text=selected_label, fill="#fff4bf", font=("Sans", 12, "bold"))
        self.canvas.create_text(
            node_x,
            node_y + node_h + 8,
            anchor="nw",
            text=truncate_text(selected_candidate_direction_line(selected, payload, odom), max(12, text_limit - 2)),
            fill=MUTED_COLOR,
            font=("Sans", 8),
        )

        evidence = selected.get("nearby_semantic_evidence") if isinstance(selected.get("nearby_semantic_evidence"), list) else []
        evidence_x = content_x + max(node_w + 28, int(content_w * 0.48))
        evidence_y = graph_y + 18
        line_start_x = node_x + node_w
        line_mid_y = node_y + node_h / 2
        semantic_score = safe_float(selected.get("semantic_score"), 0.0) or 0.0
        self.canvas.create_line(
            line_start_x + 4,
            line_mid_y,
            evidence_x - 8,
            line_mid_y,
            fill="#37e8ab" if evidence else "#596372",
            width=3 if evidence else 2,
            arrow=tk.LAST,
        )
        self.canvas.create_text(
            line_start_x + 8,
            line_mid_y - 20,
            anchor="nw",
            text="语义收益 %.2f" % semantic_score,
            fill="#37e8ab" if evidence else MUTED_COLOR,
            font=("Sans", 8, "bold"),
        )
        if evidence:
            self.canvas.create_text(evidence_x, evidence_y - 2, anchor="nw", text="邻近语义证据", fill="#dffbf0", font=("Sans", 8, "bold"))
            chip_y = evidence_y + 18
            for item in evidence[:3]:
                if not isinstance(item, dict):
                    continue
                label = translate_label_text(item.get("label", "物体"))
                conf = safe_float(item.get("confidence"), 0.0) or 0.0
                dist = safe_float(item.get("distance_m"), 0.0) or 0.0
                chip = "%s  %.2f  %.1fm" % (label, conf, dist)
                chip_w = min(content_x + content_w - evidence_x - 8, max(88, len(chip) * 8))
                self.canvas.create_rectangle(evidence_x, chip_y, evidence_x + chip_w, chip_y + 20, fill="#10251f", outline="#37e8ab", width=1)
                self.canvas.create_text(evidence_x + 6, chip_y + 3, anchor="nw", text=truncate_text(chip, max(8, int(chip_w / 8))), fill="#dffbf0", font=("Sans", 8))
                chip_y += 24
                if chip_y > graph_y + graph_h - 18:
                    break
        else:
            empty_w = max(86, content_x + content_w - evidence_x - 8)
            self.canvas.create_rectangle(evidence_x, evidence_y + 14, evidence_x + empty_w, evidence_y + 46, fill="#18202b", outline="#596372", width=1)
            self.canvas.create_text(
                evidence_x + 8,
                evidence_y + 23,
                anchor="nw",
                text=truncate_text("暂无邻近语义证据", max(8, int(empty_w / 8))),
                fill=MUTED_COLOR,
                font=("Sans", 8),
            )

        chart_y = graph_y + graph_h + 10
        self.canvas.create_text(content_x, chart_y, anchor="nw", text="候选边界评分排序", fill="#f2f5f8", font=("Sans", 9, "bold"))
        legend_x = content_x + max(0, content_w - 116)
        for idx, (label, color) in enumerate((("信息", "#55b8ff"), ("语义", "#37e8ab"), ("风险", "#ff6b6b"))):
            lx = legend_x + idx * 38
            self.canvas.create_rectangle(lx, chart_y + 3, lx + 8, chart_y + 11, fill=color, outline="")
            self.canvas.create_text(lx + 10, chart_y + 1, anchor="nw", text=label, fill=MUTED_COLOR, font=("Sans", 7))

        chart_y += 18
        row_h = 28
        max_rows = max(1, int((y + h - chart_y - 8) / row_h))
        max_info = max([safe_float(item.get("information_gain"), 0.0) or 0.0 for item in candidate_rows] + [1.0])
        max_sem = max([safe_float(item.get("semantic_score"), 0.0) or 0.0 for item in candidate_rows] + [1.0])
        max_penalty = max(
            [
                (safe_float(item.get("attempt_penalty"), 0.0) or 0.0)
                + (safe_float(item.get("revisit_penalty"), 0.0) or 0.0)
                + (safe_float(item.get("failed_penalty"), 0.0) or 0.0)
                for item in candidate_rows
            ]
            + [1.0]
        )
        for idx, item in enumerate(candidate_rows[:max_rows]):
            cid = str(item.get("id") or "-")
            selected_row = cid == selected_id or cid == target_id
            yy = chart_y + idx * row_h
            fill = "#1b2130" if selected_row else "#111821"
            outline = "#ffd966" if selected_row else "#293342"
            self.canvas.create_rectangle(content_x, yy, content_x + content_w, yy + row_h - 4, fill=fill, outline=outline, width=2 if selected_row else 1)
            bearing = safe_float(item.get("bearing_deg"), None)
            if bearing is None:
                bearing = candidate_bearing_from_position(item, odom)
            direction = direction_label_from_degrees(float(bearing or 0.0))
            self.canvas.create_text(
                content_x + 6,
                yy + 4,
                anchor="nw",
                text=cid.replace("frontier_", "F")[:5],
                fill="#ffd966" if selected_row else "#dbe7ef",
                font=("Sans", 8, "bold"),
            )
            self.canvas.create_text(content_x + 6, yy + 16, anchor="nw", text=direction, fill=MUTED_COLOR, font=("Sans", 7))

            bx = content_x + 54
            bw = max(56, content_w - 94)
            info_w = bw * min((safe_float(item.get("information_gain"), 0.0) or 0.0) / max_info, 1.0)
            sem_w = bw * min((safe_float(item.get("semantic_score"), 0.0) or 0.0) / max_sem, 1.0)
            risk_w = bw * min(max(safe_float(item.get("risk_score"), 0.0) or 0.0, 0.0), 1.0)
            penalty = (
                (safe_float(item.get("attempt_penalty"), 0.0) or 0.0)
                + (safe_float(item.get("revisit_penalty"), 0.0) or 0.0)
                + (safe_float(item.get("failed_penalty"), 0.0) or 0.0)
            )
            penalty_w = bw * min(penalty / max_penalty, 1.0) if max_penalty > 0 else 0.0
            self.canvas.create_rectangle(bx, yy + 5, bx + bw, yy + 20, fill="#0b1118", outline="#2f3a49", width=1)
            self.canvas.create_rectangle(bx, yy + 6, bx + info_w, yy + 9, fill="#55b8ff", outline="")
            self.canvas.create_rectangle(bx, yy + 10, bx + sem_w, yy + 13, fill="#37e8ab", outline="")
            self.canvas.create_rectangle(bx, yy + 14, bx + risk_w, yy + 17, fill="#ff6b6b", outline="")
            if penalty_w > 1:
                self.canvas.create_rectangle(bx, yy + 18, bx + penalty_w, yy + 20, fill="#b68cff", outline="")
            score = safe_float(item.get("score"), 0.0) or 0.0
            self.canvas.create_text(
                bx + bw + 6,
                yy + 7,
                anchor="nw",
                text=("选" if selected_row else "%.1f" % score),
                fill="#ffd966" if selected_row else MUTED_COLOR,
                font=("Sans", 8, "bold" if selected_row else "normal"),
            )

    def draw_rgb_panel(
        self,
        title: str,
        rect: Tuple[int, int, int, int],
        rgb_msg: Optional[RosImage],
        rgb_wall_time: float,
        model_detections: Optional[str],
        model_detections_wall_time: float,
    ) -> None:
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 42, fill="#111722", outline="")
        self.canvas.create_text(
            x + 16,
            y + 10,
            anchor="nw",
            text=title,
            fill=TITLE_COLOR,
            font=self.font_title,
        )
        content_x = x + 10
        content_y = y + 44
        content_w = w - 20
        content_h = h - 54
        if rgb_msg is None:
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="等待 RGB 话题...",
                fill=MUTED_COLOR,
                font=self.font_wait,
            )
            return
        fresh_detections = current_detection_payload(model_detections, model_detections_wall_time, rgb_msg)
        image = detection_snapshot_image(fresh_detections)
        if image is None:
            image = ros_image_to_pil(rgb_msg)
        if image is None:
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="RGB 编码暂不支持: %s" % rgb_msg.encoding,
                fill=MUTED_COLOR,
                font=self.font_wait,
            )
            return
        if fresh_detections and isinstance(fresh_detections.get("image_size"), list) and len(fresh_detections.get("image_size")) >= 2:
            source_size = (int(fresh_detections.get("image_size")[0]), int(fresh_detections.get("image_size")[1]))
        else:
            source_size = (int(rgb_msg.width), int(rgb_msg.height))
        image, dx, dy = fit_rgb_to_panel(image, content_w, content_h)
        image = image.copy()
        draw_rgb_detections(image, source_size, fresh_detections)
        photo = pil_to_photoimage(image)
        self.images.append(photo)
        self.canvas.create_image(content_x + dx, content_y + dy, image=photo, anchor="nw")
        self.canvas.create_rectangle(
            content_x + dx,
            content_y + dy,
            content_x + dx + image.size[0],
            content_y + dy + image.size[1],
            outline="#2f3845",
            width=1,
        )
        age = max(0.0, time.monotonic() - rgb_wall_time) if rgb_wall_time else 0.0
        self.canvas.create_text(
            content_x + 8,
            content_y + content_h - 8,
            anchor="sw",
            text="%s x %s  %s  age=%.1fs" % (rgb_msg.width, rgb_msg.height, self.rgb_topic, age),
            fill=TITLE_COLOR,
            font=("Sans", 11),
        )
        stale_reason = detection_payload_stale_reason(model_detections, model_detections_wall_time, rgb_msg)
        if stale_reason:
            self.canvas.create_text(
                content_x + content_w - 8,
                content_y + content_h - 8,
                anchor="se",
                text=truncate_text("bbox: " + stale_reason, max(24, content_w // 8)),
                fill="#ffd966",
                font=("Sans", 10, "bold"),
            )

    def draw_mode_switch(self, x: int, y: int, w: int, mode: str) -> None:
        labels = [("unknown", "未知探索"), ("patrol", "巡检展示")]
        button_w = 104
        button_h = 27
        gap = 8
        start_x = x + w - 16 - button_w * 2 - gap
        start_y = y + 7
        for idx, (value, label) in enumerate(labels):
            bx = start_x + idx * (button_w + gap)
            active = value == mode
            tag = "mode_%s" % value
            fill = "#2a9fd6" if active else "#18212d"
            outline = "#86e1ff" if active else "#3a4452"
            text_fill = "#ffffff" if active else "#c7d2dd"
            self.canvas.create_rectangle(
                bx,
                start_y,
                bx + button_w,
                start_y + button_h,
                fill=fill,
                outline=outline,
                width=1,
                tags=(tag, "mode_switch"),
            )
            self.canvas.create_text(
                bx + button_w / 2,
                start_y + button_h / 2,
                text=label,
                fill=text_fill,
                font=("Sans", 10, "bold"),
                tags=(tag, "mode_switch"),
            )

    def draw_frontier_reason_panel(
        self,
        title: str,
        rect: Tuple[int, int, int, int],
        display_mode: str,
        search_status: Optional[str],
        search_status_wall_time: float,
        search_decision: Optional[str],
        search_decision_wall_time: float,
        latest_reasoned_decision: Optional[str],
        latest_reasoned_decision_wall_time: float,
        odom: Optional[Odometry],
    ) -> None:
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 42, fill="#111722", outline="")
        self.canvas.create_text(x + 16, y + 10, anchor="nw", text=title, fill=TITLE_COLOR, font=self.font_title)
        self.draw_mode_switch(x, y, w, display_mode)

        content_x = x + 16
        content_y = y + 56
        content_w = w - 32
        content_h = h - 70
        line_h = 24
        text_limit = max(42, content_w // 8)

        search = parse_json_object(search_status)
        full_payload = parse_json_object(search_decision)
        latest_payload = parse_json_object(latest_reasoned_decision)
        if not latest_payload:
            latest_payload = parse_json_object(latest_reasoned_decision_from_log())
        payload = full_payload or latest_payload or search
        decision, reasoner, selected, candidates = frontier_decision_parts(payload)
        parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
        if not selected and candidates:
            selected_id = ""
            if canonical_target_type(decision.get("target_type") or payload.get("target_type") or "") == "frontier":
                selected_id = str(decision.get("target_id") or payload.get("target_id") or "").strip()
            if selected_id:
                selected = next((item for item in candidates if str(item.get("id") or "") == selected_id), {})

        age = 0.0
        if full_payload and search_decision_wall_time:
            age = max(0.0, time.monotonic() - search_decision_wall_time)
        elif latest_payload and latest_reasoned_decision_wall_time:
            age = max(0.0, time.monotonic() - latest_reasoned_decision_wall_time)
        elif search_status_wall_time:
            age = max(0.0, time.monotonic() - search_status_wall_time)

        if not payload and not decision and not reasoner:
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="等待 frontier / LLM 决策...",
                fill=MUTED_COLOR,
                font=self.font_wait,
            )
            return

        target_id = str(selected.get("id") or decision.get("target_id") or payload.get("target_id") or "-")
        target_type = canonical_target_type(decision.get("target_type") or payload.get("target_type") or "")
        reason = localize_decision_reason(
            reasoner_field(parsed, "reason", "原因", "总原因", "选择原因")
            or decision.get("reason")
            or payload.get("reason")
            or selected.get("reason")
        )
        model = str(reasoner.get("model") or "-")
        reasoner_type = translate_reasoner_type(reasoner.get("reasoner") or reasoner.get("type") or "-")
        selected_label = frontier_short_id(target_id)

        card_h = min(118, max(94, int(content_h * 0.25)))
        self.canvas.create_rectangle(content_x, content_y, content_x + content_w, content_y + card_h, fill="#101721", outline="#2a9fd6", width=1)
        self.canvas.create_rectangle(content_x, content_y, content_x + 7, content_y + card_h, fill="#ffd966", outline="")
        self.canvas.create_text(content_x + 18, content_y + 12, anchor="nw", text="选中 frontier", fill="#ffd966", font=("Sans", 12, "bold"))
        self.canvas.create_text(content_x + 18, content_y + 40, anchor="nw", text=selected_label, fill="#fff4bf", font=("Sans", 24, "bold"))
        direction = selected_candidate_direction_line(selected, payload, odom)
        self.canvas.create_text(
            content_x + 116,
            content_y + 43,
            anchor="nw",
            text=truncate_text(direction, max(28, text_limit - 10)),
            fill="#dbe7ef",
            font=("Sans", 11, "bold"),
        )
        self.canvas.create_text(
            content_x + 18,
            content_y + card_h - 26,
            anchor="nw",
            text=truncate_text("模型=%s / %s  延迟=%.1fs" % (model, reasoner_type, age), text_limit),
            fill=MUTED_COLOR,
            font=("Sans", 10),
        )

        score_y = content_y + card_h + 12
        score_h = 92
        self.canvas.create_rectangle(content_x, score_y, content_x + content_w, score_y + score_h, fill="#0f1821", outline="#2e3845", width=1)
        metrics = [
            ("信息增益", safe_float(selected.get("information_gain"), 0.0) or 0.0, "#86e1ff", 12.0),
            ("语义收益", safe_float(selected.get("semantic_score"), 0.0) or 0.0, "#4af574", 10.0),
            ("风险", safe_float(selected.get("risk_score"), 0.0) or 0.0, "#ff6b6b", 10.0),
            ("重复惩罚", safe_float(selected.get("revisit_penalty"), 0.0) or 0.0, "#ffd966", 10.0),
        ]
        bar_w = max(80, int((content_w - 34) / len(metrics)) - 10)
        for idx, (label, value, color, denom) in enumerate(metrics):
            bx = content_x + 16 + idx * (bar_w + 10)
            by = score_y + 34
            ratio = max(0.0, min(1.0, float(value) / max(0.01, denom)))
            self.canvas.create_text(bx, score_y + 11, anchor="nw", text=label, fill="#dbe7ef", font=("Sans", 10, "bold"))
            self.canvas.create_rectangle(bx, by, bx + bar_w, by + 14, fill="#182432", outline="#344254")
            self.canvas.create_rectangle(bx, by, bx + int(bar_w * ratio), by + 14, fill=color, outline="")
            self.canvas.create_text(bx, by + 24, anchor="nw", text=truncate_text("%.2f" % float(value), 10), fill=color, font=("Sans", 10, "bold"))

        reason_y = score_y + score_h + 12
        reason_h = max(92, content_y + content_h - reason_y)
        self.canvas.create_rectangle(content_x, reason_y, content_x + content_w, reason_y + reason_h, fill="#101720", outline="#2e3845", width=1)
        self.canvas.create_text(content_x + 12, reason_y + 8, anchor="nw", text="选择原因", fill="#ffd966", font=("Sans", 12, "bold"))
        y_cursor = reason_y + 34
        reason_lines = frontier_selection_explanation_lines(selected, candidates, parsed, decision, payload, odom, reason)
        for line in reason_lines:
            for wrapped in wrap_text_lines(line, text_limit, 3):
                if y_cursor > reason_y + reason_h - 20:
                    break
                self.canvas.create_text(content_x + 12, y_cursor, anchor="nw", text=wrapped, fill="#dbe7ef", font=("Sans", 10))
                y_cursor += 20

    def draw_model_feedback_panel(
        self,
        title: str,
        rect: Tuple[int, int, int, int],
        display_mode: str,
        model_status: Optional[str],
        model_status_wall_time: float,
        model_detections: Optional[str],
        model_detections_wall_time: float,
        search_status: Optional[str],
        search_status_wall_time: float,
        search_decision: Optional[str],
        search_decision_wall_time: float,
        latest_reasoned_decision: Optional[str],
        latest_reasoned_decision_wall_time: float,
        task_plan: Optional[str],
        task_plan_wall_time: float,
        odom: Optional[Odometry],
    ) -> None:
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 42, fill="#111722", outline="")
        self.canvas.create_text(
            x + 16,
            y + 10,
            anchor="nw",
            text=title,
            fill=TITLE_COLOR,
            font=self.font_title,
        )
        self.draw_mode_switch(x, y, w, display_mode)
        content_x = x + 16
        content_y = y + 54
        line_h = 23
        status = parse_json_object(model_status)
        detections = parse_json_object(model_detections)
        search = parse_json_object(search_status)
        full_decision_payload = parse_json_object(search_decision)
        latest_reasoned_payload = parse_json_object(latest_reasoned_decision)
        if not latest_reasoned_payload:
            restored_decision = latest_reasoned_decision_from_log()
            latest_reasoned_payload = parse_json_object(restored_decision)
        task = parse_json_object(task_plan)
        status_age = max(0.0, time.monotonic() - model_status_wall_time) if model_status_wall_time else 0.0
        det_age = max(0.0, time.monotonic() - model_detections_wall_time) if model_detections_wall_time else 0.0
        inference_sec = safe_float(detections.get("inference_sec") if detections else None, 0.0) or 0.0
        segmentation_requested = detections.get("segmentation_requested", "-") if detections else "-"
        segmentation_mask_count = detections.get("segmentation_mask_count", "-") if detections else "-"
        search_age = max(0.0, time.monotonic() - search_status_wall_time) if search_status_wall_time else 0.0
        decision_age = max(0.0, time.monotonic() - search_decision_wall_time) if search_decision_wall_time else 0.0
        latest_reasoned_age = (
            max(0.0, time.monotonic() - latest_reasoned_decision_wall_time)
            if latest_reasoned_decision_wall_time
            else 0.0
        )
        _task_age = max(0.0, time.monotonic() - task_plan_wall_time) if task_plan_wall_time else 0.0
        if not status and not detections and not search and not full_decision_payload and not latest_reasoned_payload and not task:
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="等待感知 / 搜索反馈...",
                fill=MUTED_COLOR,
                font=self.font_wait,
            )
            return

        state = translate_observer_state(status.get("state", "-") if status else "-")
        backend = translate_backend(status.get("perception_backend", "-") if status else "-")
        scene_version = status.get("scene_graph_version", "-") if status else "-"
        if status and status.get("native_conceptgraph"):
            summary = "感知后端=%s  状态=%s  关键帧=%s/%s  实体=%s  延迟=%.1f秒" % (
                backend,
                state,
                status.get("keyframes_cached", "-"),
                status.get("min_keyframes", "-"),
                status.get("objects_written", "-"),
                status_age,
            )
        else:
            summary = "感知后端=%s  状态=%s  检测=%s  已投影=%s  实体=%s  延迟=%.1f秒" % (
                backend,
                state,
                status.get("detections", "-") if status else "-",
                status.get("projected_objects", "-") if status else "-",
                status.get("objects_written", "-") if status else "-",
                status_age,
            )
        self.canvas.create_text(content_x, content_y, anchor="nw", text=summary, fill="#dbe7ef", font=("Sans", 12, "bold"))
        if status and status.get("native_conceptgraph"):
            latest_kf = status.get("latest_keyframe_id", "-")
            run_kf = status.get("last_run_keyframe_id") or status.get("source_keyframe_last_id") or "-"
            scenegraph_state = "关系图已完成" if status.get("scenegraph_ok") else "对象图先更新/关系图后台生成"
            detail_line = "语义图版本: %s  ConceptGraph耗时=%.1f秒  keyframe=%s/%s  %s" % (
                str(scene_version)[-36:],
                safe_float(status.get("conceptgraph_duration_sec"), 0.0) or 0.0,
                run_kf,
                latest_kf,
                scenegraph_state,
            )
        else:
            detail_line = "语义图版本: %s  推理耗时=%.1f秒  本轮分割=%s  mask=%s" % (
                str(scene_version)[-36:],
                inference_sec,
                translate_bool(segmentation_requested),
                segmentation_mask_count,
            )
        self.canvas.create_text(
            content_x,
            content_y + line_h,
            anchor="nw",
            text=detail_line,
            fill=MUTED_COLOR,
            font=("Sans", 11),
        )

        body_y = content_y + line_h * 2 + 10
        body_h = max(80, y + h - body_y - 10)
        content_w = w - 32
        left_w = max(360, int(content_w * 0.62))
        divider_x = content_x + left_w + 10
        right_x = divider_x + 16
        right_w = max(260, content_x + content_w - right_x)
        self.canvas.create_line(divider_x, body_y, divider_x, body_y + body_h, fill="#2e3845", width=1)

        y_cursor = body_y
        search_reasoner = {}
        if search:
            goal = search.get("goal") or {}
            failures = search.get("failure_counts") or {}
            search_reasoner = search.get("reasoner") if isinstance(search.get("reasoner"), dict) else {}
            status_card_h = line_h * (2 if goal else 1) + 32
            self.draw_feedback_card(content_x - 4, y_cursor - 4, left_w, status_card_h, "运行状态", "#ffd966")
            inner_y = y_cursor + 18
            search_text = (
                "搜索阶段=%s  当前节点=%s  目标=%s:%s  失败(导航/验证)=%s/%s  延迟=%.1f秒"
                % (
                    translate_stage(search.get("stage", "-")),
                    translate_node(search.get("active_node", "-")),
                    translate_target_type(search.get("target_type", "-")),
                    translate_identifier(search.get("target_id", "-")),
                    failures.get("navigation", 0),
                    failures.get("verification", 0),
                    search_age,
                )
            )
            self.canvas.create_text(
                content_x,
                inner_y,
                anchor="nw",
                text=truncate_text(search_text, max(44, left_w // 8)),
                fill="#ffd966",
                font=("Sans", 11, "bold"),
            )
            inner_y += line_h
            if goal:
                goal_text = "导航目标点 x=%.2f  y=%.2f  航向=%.2f" % (
                    float(goal.get("x", 0.0) or 0.0),
                    float(goal.get("y", 0.0) or 0.0),
                    float(goal.get("yaw", 0.0) or 0.0),
                )
                self.canvas.create_text(content_x, inner_y, anchor="nw", text=goal_text, fill=MUTED_COLOR, font=("Sans", 11))
                inner_y += line_h
            y_cursor += status_card_h + 8
            if search_reasoner:
                y_cursor = self.draw_reasoner_block(
                    content_x,
                    y_cursor,
                    left_w,
                    line_h,
                    decision=None,
                    reasoner=search_reasoner,
                    age=search_age,
                    title="语言模型决策返回 / 搜索状态",
                )
        full_decision = full_decision_payload.get("decision") if isinstance(full_decision_payload.get("decision"), dict) else {}
        full_reasoner = full_decision.get("reasoner") if isinstance(full_decision.get("reasoner"), dict) else {}
        latest_decision = (
            latest_reasoned_payload.get("decision")
            if isinstance(latest_reasoned_payload.get("decision"), dict)
            else {}
        )
        latest_reasoner = (
            latest_decision.get("reasoner")
            if isinstance(latest_decision.get("reasoner"), dict)
            else {}
        )
        prompt_reasoner = full_reasoner or latest_reasoner or search_reasoner
        prompt_payload = full_decision_payload or latest_reasoned_payload or search
        prompt_lines = self.build_reasoner_prompt_lines(prompt_reasoner, prompt_payload, odom)
        if full_decision or full_reasoner:
            y_cursor = self.draw_reasoner_block(
                content_x,
                y_cursor + 4,
                left_w,
                line_h,
                decision=full_decision,
                reasoner=full_reasoner,
                age=decision_age,
                title="完整决策话题的模型返回",
            )
        elif latest_decision or latest_reasoner:
            y_cursor = self.draw_reasoner_block(
                content_x,
                y_cursor + 4,
                left_w,
                line_h,
                decision=latest_decision,
                reasoner=latest_reasoner,
                age=latest_reasoned_age,
                title="最近一次语言模型决策返回",
            )
        elif search:
            self.canvas.create_text(
                content_x,
                y_cursor + 4,
                anchor="nw",
                text=truncate_text("完整决策话题的模型返回: 等待下一次决策周期", max(44, left_w // 8)),
                fill="#86e1ff",
                font=("Sans", 11, "bold"),
            )
            y_cursor += line_h + 4
        if prompt_reasoner:
            selected_prompt = (
                prompt_reasoner.get("selected_candidate")
                if isinstance(prompt_reasoner.get("selected_candidate"), dict)
                else {}
            )
            request_payload = (
                prompt_reasoner.get("request_payload")
                if isinstance(prompt_reasoner.get("request_payload"), dict)
                else {}
            )
            score_lines = []
            if selected_prompt:
                score_lines.append(
                    "选中评分: score=%.2f  信息=%.1f  代价=%.1f  风险=%.2f  语义=%.2f"
                    % (
                        safe_float(selected_prompt.get("score"), 0.0) or 0.0,
                        safe_float(selected_prompt.get("information_gain"), 0.0) or 0.0,
                        safe_float(selected_prompt.get("travel_cost"), 0.0) or 0.0,
                        safe_float(selected_prompt.get("risk_score"), 0.0) or 0.0,
                        safe_float(selected_prompt.get("semantic_score"), 0.0) or 0.0,
                    )
                )
                score_reason = selected_prompt.get("score_reason") or selected_prompt.get("semantic_score_reason") or ""
                if score_reason:
                    score_lines.append("评分依据: " + str(score_reason))
            if request_payload:
                score_lines.append(
                    "候选数量: object=%d  frontier=%d"
                    % (
                        len(request_payload.get("object_candidates", []))
                        if isinstance(request_payload.get("object_candidates"), list)
                        else 0,
                        len(request_payload.get("frontier_candidates", []))
                        if isinstance(request_payload.get("frontier_candidates"), list)
                        else 0,
                    )
                )
            if score_lines:
                card_h = min(line_h * (len(score_lines) + 1) + 18, max(72, line_h * 4 + 18))
                self.draw_feedback_card(content_x - 4, y_cursor - 4, left_w, card_h, "frontier 打分条件", "#4af574")
                score_y = y_cursor + 18
                for line in score_lines[:4]:
                    self.canvas.create_text(
                        content_x,
                        score_y,
                        anchor="nw",
                        text=truncate_text(line, max(44, left_w // 8)),
                        fill="#dbe7ef",
                        font=("Sans", 10),
                    )
                    score_y += line_h
                y_cursor += card_h + 8
        if task:
            intent = task.get("intent") or {}
            plan_rows = task.get("task_plan") or []
            task_card_h = line_h * 2 + 32
            self.draw_feedback_card(content_x - 4, y_cursor - 4, left_w, task_card_h, "任务流程", "#dbe7ef")
            task_y = y_cursor + 18
            task_text = "任务=%s  目标类别=%s  行为树=%s" % (
                translate_task_type(intent.get("task_type", "-")),
                translate_goal_category(intent.get("target_category", "-")),
                translate_behavior_tree(task.get("behavior_tree_id", "-")),
            )
            self.canvas.create_text(
                content_x,
                task_y,
                anchor="nw",
                text=truncate_text(task_text, max(44, left_w // 8)),
                fill="#dbe7ef",
                font=("Sans", 11),
            )
            task_y += line_h
            if isinstance(plan_rows, list) and plan_rows:
                self.canvas.create_text(
                    content_x,
                    task_y,
                    anchor="nw",
                    text=truncate_text(" -> ".join(translate_task_plan_rows(plan_rows)[:5]), max(44, left_w // 8)),
                    fill=MUTED_COLOR,
                    font=("Sans", 10),
                )
            y_cursor += task_card_h + 8

        det_cursor = body_y
        self.draw_feedback_card(right_x - 4, det_cursor - 4, right_w + 8, body_h, "方向决策 / 感知结果", "#f2f5f8")
        det_cursor += 18
        prompt_model = str((prompt_reasoner or {}).get("model") or "-")
        prompt_type = translate_reasoner_type((prompt_reasoner or {}).get("reasoner", "-"))
        self.canvas.create_text(
            right_x,
            det_cursor,
            anchor="nw",
            text=truncate_text("当前探索决策  %s / %s" % (prompt_model, prompt_type), max(30, right_w // 8)),
            fill="#86e1ff",
            font=("Sans", 12, "bold"),
        )
        det_cursor += line_h
        if prompt_lines:
            decision_rows = min(len(prompt_lines), max(3, min(6, int((body_h * 0.48) / line_h))))
            for idx, line in enumerate(prompt_lines[:decision_rows]):
                yy = det_cursor + idx * line_h
                self.canvas.create_text(
                    right_x,
                    yy,
                    anchor="nw",
                    text=truncate_text(line, max(30, right_w // 8)),
                    fill="#ffd966" if idx == 0 else "#dbe7ef",
                    font=("Sans", 10, "bold" if idx in (0, 2) else "normal"),
                )
            det_cursor += decision_rows * line_h + 10
        else:
            self.canvas.create_text(
                right_x,
                det_cursor,
                anchor="nw",
                text="等待下一次探索决策；收到目标后会显示方向和选择原因",
                fill=MUTED_COLOR,
                font=("Sans", 10),
            )
            det_cursor += line_h + 10

        self.canvas.create_line(right_x, det_cursor - 4, right_x + right_w - 8, det_cursor - 4, fill="#2e3845", width=1)
        self.canvas.create_text(
            right_x,
            det_cursor,
            anchor="nw",
            text="最新感知检测  延迟=%.1f秒  推理=%.1f秒  分割=%s/mask%s"
            % (det_age, inference_sec, translate_bool(segmentation_requested), segmentation_mask_count),
            fill="#f2f5f8",
            font=("Sans", 12, "bold"),
        )
        det_cursor += line_h
        det_list = detections.get("detections", []) if detections else []
        obs_list = detections.get("observations", []) if detections else []
        available_rows = max(1, int((body_y + body_h - det_cursor - 8) / line_h))
        rendered_rows = min(len(det_list), available_rows)
        if not det_list and available_rows > 0:
            self.canvas.create_text(
                right_x,
                det_cursor,
                anchor="nw",
                text="当前未识别到目标物体；RGB 图不叠加空框",
                fill=MUTED_COLOR,
                font=("Sans", 10),
            )
        for idx, det in enumerate(det_list[:rendered_rows]):
            label = compact_label(str(det.get("label", "")))
            display_label = translate_label_text(label)
            conf = det.get("confidence", 0.0)
            caption = str(det.get("caption", ""))[:46]
            display_caption = translate_label_text(compact_label(caption)) if caption else ""
            obs = obs_list[idx] if idx < len(obs_list) and isinstance(obs_list[idx], dict) else {}
            depth = obs.get("depth_m", None)
            color = label_color(label)
            yy = det_cursor + idx * line_h
            self.canvas.create_oval(right_x, yy + 4, right_x + 10, yy + 14, fill="#%02x%02x%02x" % color, outline="")
            if isinstance(depth, (float, int)):
                text = "%s  置信度%.2f  深度%.2f米  %s" % (display_label, float(conf), float(depth), display_caption)
            else:
                text = "%s  置信度%.2f  %s" % (display_label, float(conf), display_caption)
            self.canvas.create_text(
                right_x + 18,
                yy,
                anchor="nw",
                text=truncate_text(text, max(28, right_w // 8)),
                fill="#dbe7ef",
                font=("Sans", 11),
            )

    def draw_patrol_feedback_panel(
        self,
        title: str,
        rect: Tuple[int, int, int, int],
        display_mode: str,
        search_payload: Dict,
        patrol_status: Optional[str],
        patrol_status_wall_time: float,
        patrol_route: Optional[Path],
        patrol_route_wall_time: float,
        patrol_waypoints: Optional[MarkerArray],
        patrol_waypoints_wall_time: float,
        active_patrol_goal: Optional[MarkerArray],
        active_patrol_goal_wall_time: float,
        fusion_status: Optional[str],
        fusion_status_wall_time: float,
        paths: Dict[str, Path],
        path_times: Dict[str, float],
        grids: Dict[str, OccupancyGrid],
        semantic_markers: Optional[MarkerArray],
    ) -> None:
        x, y, w, h = rect
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_BG, outline=PANEL_BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 42, fill="#111722", outline="")
        self.canvas.create_text(
            x + 16,
            y + 10,
            anchor="nw",
            text=title,
            fill=TITLE_COLOR,
            font=self.font_title,
        )
        self.draw_mode_switch(x, y, w, display_mode)

        content_x = x + 16
        content_y = y + 54
        line_h = 23
        parsed = parse_patrol_status(patrol_status)
        fields = parsed.get("fields", {}) if parsed else {}
        event = parsed.get("event", "") if parsed else ""
        status_age = max(0.0, time.monotonic() - patrol_status_wall_time) if patrol_status_wall_time else 0.0
        route_age = max(0.0, time.monotonic() - patrol_route_wall_time) if patrol_route_wall_time else 0.0
        waypoint_age = (
            max(0.0, time.monotonic() - patrol_waypoints_wall_time) if patrol_waypoints_wall_time else 0.0
        )
        active_age = (
            max(0.0, time.monotonic() - active_patrol_goal_wall_time) if active_patrol_goal_wall_time else 0.0
        )
        fusion = parse_json_object(fusion_status)
        fusion_age = max(0.0, time.monotonic() - fusion_status_wall_time) if fusion_status_wall_time else 0.0
        route_points = patrol_route_count(patrol_route)
        waypoint_total = patrol_waypoint_count(patrol_waypoints)
        semantic_objects_total = len(cluster_semantic_objects(semantic_objects(semantic_markers)))
        total_goals = fields.get("goals") or (str(waypoint_total) if waypoint_total else str(route_points))
        current_name = fields.get("name") or active_patrol_goal_label(active_patrol_goal)
        if current_name == "-":
            current_name = "等待巡检目标"
        progress = "-"
        if fields.get("index") is not None:
            try:
                progress = "第 %d / %s 个目标" % (int(fields.get("index", "0")) + 1, total_goals)
            except Exception:
                progress = "第 %s / %s 个目标" % (fields.get("index"), total_goals)
        elif event == "route_complete":
            progress = "全部完成"
        elif route_points:
            progress = "路线预览 %d 个路径点" % route_points
        active_xy = active_patrol_goal_xy(active_patrol_goal)
        active_xy_text = "x=%.2f  y=%.2f" % active_xy if active_xy is not None else "-"
        mode_text = fields.get("mode") or "move_base"

        summary = "当前展示=巡检模式  执行阶段=%s  当前目标=%s  进度=%s" % (
            translate_patrol_event(event) if event else "等待巡检启动",
            truncate_text(current_name, 26),
            progress,
        )
        self.canvas.create_text(
            content_x,
            content_y,
            anchor="nw",
            text=truncate_text(summary, max(58, (w - 32) // 8)),
            fill="#dbe7ef",
            font=("Sans", 12, "bold"),
        )
        self.canvas.create_text(
            content_x,
            content_y + line_h,
            anchor="nw",
            text="同一套已知地图展示: 橙色=巡检目标点 / 绿色=当前巡检点 / 蓝色=当前全局规划 / 黄色=局部避障",
            fill=MUTED_COLOR,
            font=("Sans", 11),
        )

        body_y = content_y + line_h * 2 + 10
        body_h = max(90, y + h - body_y - 10)
        content_w = w - 32
        left_w = max(380, int(content_w * 0.58))
        divider_x = content_x + left_w + 10
        right_x = divider_x + 16
        right_w = max(260, content_x + content_w - right_x)
        self.canvas.create_line(divider_x, body_y, divider_x, body_y + body_h, fill="#2e3845", width=1)

        card_h = min(128, max(102, int((body_h - 10) * 0.47)))
        self.draw_feedback_card(content_x - 4, body_y - 4, left_w, card_h, "巡检执行", "#4af574")
        exec_lines = [
            "状态: %s  延迟 %.1f 秒" % (translate_patrol_event(event) if event else "等待状态话题", status_age),
            "目标: %s" % truncate_text(current_name, max(28, left_w // 8)),
            "进度: %s  控制方式: %s" % (progress, mode_text),
            "原始状态: %s" % truncate_text(parsed.get("raw", "尚未收到巡检执行状态"), max(34, left_w // 8)),
        ]
        for idx, line in enumerate(exec_lines):
            self.canvas.create_text(
                content_x,
                body_y + 18 + idx * line_h,
                anchor="nw",
                text=line,
                fill="#dbe7ef" if idx else "#4af574",
                font=("Sans", 11, "bold" if idx == 0 else "normal"),
            )

        route_y = body_y + card_h + 12
        route_h = max(92, body_y + body_h - route_y)
        self.draw_feedback_card(content_x - 4, route_y - 4, left_w, route_h, "路线与语义", "#ff5e38")
        route_lines = [
            "预置巡检路书点: %d  巡检目标点: %d" % (route_points, waypoint_total),
            "当前巡检点坐标: %s  更新时间 %.1f 秒" % (active_xy_text, active_age),
            "路书话题/预览: %.1f 秒  巡检点话题/预览: %.1f 秒" % (route_age, waypoint_age),
            "全局规划只针对当前巡检点在已知地图上求解；运行中继续更新 LIO/语义图；实体 %d 个" % semantic_objects_total,
        ]
        for idx, line in enumerate(route_lines):
            self.canvas.create_text(
                content_x,
                route_y + 18 + idx * line_h,
                anchor="nw",
                text=truncate_text(line, max(36, left_w // 8)),
                fill="#dbe7ef" if idx else "#ffb199",
                font=("Sans", 11),
            )

        plan_card_h = min(132, max(108, int((body_h - 10) * 0.50)))
        self.draw_feedback_card(right_x - 4, body_y - 4, right_w + 8, plan_card_h, "避障与局部规划", "#ffd966")
        task_active = search_task_active(search_payload)
        patrol_active = patrol_runtime_active(
            search_payload,
            patrol_status,
            patrol_status_wall_time,
            active_patrol_goal_wall_time,
        )
        overlay_enabled = navigation_overlay_enabled(search_payload, patrol_active)
        global_path = None
        local_path = None
        if overlay_enabled:
            global_path = fresh_path(paths, path_times, "global") or paths.get("service_global")
            local_path = fresh_path(paths, path_times, "local") or paths.get("service_local")
        plan_lines = [
            "避障链路: 点云BEV -> costmap -> DWA/TEB",
            "局部代价地图: %s" % ("已接入" if "local" in grids else "等待"),
            "全局路径点: %d  局部路径点: %d"
            % (len(global_path.poses) if global_path is not None else 0, len(local_path.poses) if local_path is not None else 0),
            "巡检阶段按当前巡检点实时求全局规划；不再把整条预置路书当成全局路径展示。",
        ]
        for idx, line in enumerate(plan_lines):
            self.canvas.create_text(
                right_x,
                body_y + 18 + idx * line_h,
                anchor="nw",
                text=truncate_text(line, max(26, right_w // 9)),
                fill="#ffd966" if idx == 0 else "#dbe7ef",
                font=("Sans", 11),
            )

        flow_y = body_y + plan_card_h + 12
        flow_h = max(92, body_y + body_h - flow_y)
        self.draw_feedback_card(right_x - 4, flow_y - 4, right_w + 8, flow_h, "地图更新", "#86e1ff")
        seed_loaded = bool(fusion.get("initial_occupancy_known_cells", 0))
        flow_lines = [
            "地图初始: %s  更新延迟 %.1f 秒" % ("已加载已有图" if seed_loaded else "实时增量建图", fusion_age),
            "雷达帧: %s  点数: %s" % (fusion.get("processed_clouds", "-"), fusion.get("processed_points", "-")),
            "栅格: 空闲%s  障碍%s  未知%s"
            % (fusion.get("free_cells", "-"), fusion.get("occupied_cells", "-"), fusion.get("unknown_cells", "-")),
            "语义图版本: %s  实体: %s"
            % (truncate_text(fusion.get("scene_graph_version", "-"), 22), fusion.get("scene_graph_objects", "-")),
        ]
        for idx, line in enumerate(flow_lines):
            self.canvas.create_text(
                right_x,
                flow_y + 18 + idx * line_h,
                anchor="nw",
                text=truncate_text(line, max(31, right_w // 8)),
                fill="#dbe7ef",
                font=("Sans", 11),
            )

    def draw_feedback_card(self, x: int, y: int, w: int, h: int, title: str, accent: str) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill="#101720", outline="#2e3845", width=1)
        self.canvas.create_rectangle(x, y, x + 4, y + h, fill=accent, outline="")
        self.canvas.create_text(
            x + 12,
            y + 5,
            anchor="nw",
            text=title,
            fill="#f2f5f8",
            font=("Sans", 10, "bold"),
        )

    def draw_reasoner_block(
        self,
        x: int,
        y: int,
        width: int,
        line_h: int,
        decision: Optional[Dict],
        reasoner: Dict,
        age: float,
        title: str,
    ) -> int:
        decision = decision or {}
        height = line_h * 7 + 12
        self.canvas.create_rectangle(
            x - 4,
            y - 3,
            x + width,
            y + height,
            fill="#101a25",
            outline="#2a9fd6",
            width=1,
        )
        target_type = decision.get("target_type") or "-"
        target_id = decision.get("target_id") or "-"
        parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
        model_return = reasoner.get("raw_response") or reasoner.get("error") or ""
        text_limit = max(38, width // 8)
        model_text = "%s  延迟=%.1f秒" % (title, age)
        self.canvas.create_text(x, y, anchor="nw", text=truncate_text(model_text, text_limit), fill="#86e1ff", font=("Sans", 11, "bold"))
        y += line_h
        row = "模型=%s  推理类型=%s  使用回退=%s" % (
            reasoner.get("model", "-"),
            translate_reasoner_type(reasoner.get("reasoner", "-")),
            translate_bool(reasoner.get("used_fallback", "-")),
        )
        self.canvas.create_text(x, y, anchor="nw", text=truncate_text(row, text_limit), fill="#dbe7ef", font=("Sans", 10, "bold"))
        y += line_h
        target_text = "选择=%s:%s  分数=%s  原因=%s" % (
            translate_target_type(target_type),
            translate_identifier(target_id),
            truncate_text(decision.get("score", "-"), 12),
            decision.get("reason", ""),
        )
        self.canvas.create_text(x, y, anchor="nw", text=truncate_text(target_text, text_limit), fill="#ffd966", font=("Sans", 10))
        y += line_h
        if parsed:
            parsed_text = "解析结果=%s:%s  %s" % (
                translate_target_type(parsed.get("target_type", "-")),
                translate_identifier(parsed.get("target_id", "-")),
                parsed.get("reason", ""),
            )
        else:
            parsed_text = "解析结果=-"
        self.canvas.create_text(x, y, anchor="nw", text=truncate_text(parsed_text, text_limit), fill="#dbe7ef", font=("Sans", 10))
        y += line_h
        selected = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}
        if selected:
            score_text = "打分=%.2f  信息=%.1f  代价=%.1f  风险=%.2f  语义=%.2f" % (
                safe_float(selected.get("score"), 0.0) or 0.0,
                safe_float(selected.get("information_gain"), 0.0) or 0.0,
                safe_float(selected.get("travel_cost"), 0.0) or 0.0,
                safe_float(selected.get("risk_score"), 0.0) or 0.0,
                safe_float(selected.get("semantic_score"), 0.0) or 0.0,
            )
            self.canvas.create_text(x, y, anchor="nw", text=truncate_text(score_text, text_limit), fill="#4af574", font=("Sans", 10, "bold"))
            y += line_h
        request_payload = reasoner.get("request_payload") if isinstance(reasoner.get("request_payload"), dict) else {}
        if request_payload:
            request_text = "模型输入候选 object=%d frontier=%d" % (
                len(request_payload.get("object_candidates", [])) if isinstance(request_payload.get("object_candidates"), list) else 0,
                len(request_payload.get("frontier_candidates", [])) if isinstance(request_payload.get("frontier_candidates"), list) else 0,
            )
            self.canvas.create_text(x, y, anchor="nw", text=truncate_text(request_text, text_limit), fill="#86e1ff", font=("Sans", 10))
            y += line_h
        raw_text = "原始返回=" + (str(model_return) if model_return else "-")
        self.canvas.create_text(x, y, anchor="nw", text=truncate_text(raw_text, text_limit), fill=MUTED_COLOR, font=("Sans", 10))
        return y + line_h + 8

    def build_reasoner_prompt_lines(self, reasoner: Dict, payload: Dict, odom: Optional[Odometry] = None) -> List[str]:
        reasoner = reasoner if isinstance(reasoner, dict) else {}
        payload = payload if isinstance(payload, dict) else {}
        decision = decision_dict_from_payload(payload)
        goal = goal_dict_from_payload(decision, payload)
        reasoner_type = str(reasoner.get("reasoner", "") or "").strip().lower()
        parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
        target_type = translate_target_type(
            canonical_target_type(
                decision.get("target_type")
                or payload.get("target_type")
                or reasoner_field(parsed, "target_type", "目标类型", "目标类别", "类型")
                or "-"
            )
        )
        target_id = translate_identifier(
            decision.get("target_id")
            or payload.get("target_id")
            or reasoner_field(parsed, "target_id", "候选编号", "候选ID", "目标编号", "目标ID", "编号")
            or "-"
        )
        reason = localize_decision_reason(
            reasoner_field(parsed, "reason", "原因", "总原因", "选择原因")
            or decision.get("reason")
            or payload.get("reason")
        )
        semantic_reason = reasoner_field(parsed, "semantic_reason", "语义依据", "语义原因", "语义价值依据") or ""
        map_reason = reasoner_field(parsed, "map_reason", "地图依据", "地图原因", "信息增益依据") or ""
        memory_reason = reasoner_field(parsed, "memory_reason", "避重依据", "避免重复探索依据", "记忆依据") or ""
        model = str(reasoner.get("model") or "-").strip()
        used_fallback = translate_bool(reasoner.get("used_fallback", "-"))
        selected_candidate = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}

        if not decision and not reasoner:
            return []

        lines = [
            goal_direction_line(goal, odom),
            "选择目标: %s %s  目标点=(%.2f, %.2f)" % (
                target_type,
                target_id,
                safe_float(goal.get("x"), 0.0) or 0.0,
                safe_float(goal.get("y"), 0.0) or 0.0,
            ),
            "为什么: %s" % truncate_text(reason, 68),
        ]
        if selected_candidate:
            hint = translate_direction_hint(selected_candidate.get("direction_hint", "-"))
            bearing = selected_candidate.get("bearing_deg", "-")
            info = selected_candidate.get("information_gain", "-")
            risk = selected_candidate.get("risk_score", "-")
            semantic = selected_candidate.get("semantic_score", "-")
            lines.append("候选依据: %s  相对角=%s度  信息增益=%s  风险=%s  语义=%s" % (hint, bearing, info, risk, semantic))
            lines.append("语义为什么高: %s" % truncate_text(semantic_reason or selected_candidate.get("semantic_score_reason") or semantic_evidence_text(selected_candidate), 68))
        elif semantic_reason:
            lines.append("语义为什么高: %s" % truncate_text(semantic_reason, 68))
        if map_reason:
            lines.append("地图依据: %s" % truncate_text(map_reason, 68))
        if memory_reason:
            lines.append("避重依据: %s" % truncate_text(memory_reason, 68))
        if reasoner_type in {"vlm_frontier", "visual_frontier", "vlm"}:
            lines.append("模型输入: RGB + 候选边界方向/收益/风险 + 已探索记忆")
        elif reasoner_type == "llm":
            lines.append("模型输入: 候选边界/目标 + 地图统计 + 已探索记忆")
        elif reasoner_type == "rule":
            lines.append("决策方式: 规则评分，无外部模型调用")
        else:
            lines.append("决策方式: %s" % (translate_reasoner_type(reasoner_type) if reasoner_type else "等待模型返回"))
        lines.append("模型返回: %s:%s  回退=%s  模型=%s" % (target_type, target_id, used_fallback, model))
        lines.append("避重逻辑: 已访问、已尝试、失败区域会降权，优先探索未知且安全的边界")
        return lines


class MoveBasePlanOverlay:
    def __init__(self, state: SharedState) -> None:
        self.state = state
        self.proxy = rospy.ServiceProxy("/move_base/NavfnROS/make_plan", GetPlan)
        self.last_error = ""
        rospy.Timer(rospy.Duration(1.0), self.timer)

    def timer(self, _event) -> None:
        (
            _display_mode,
            grids,
            _paths,
            _path_times,
            _markers,
            odom,
            goal,
            _rgb,
            _rgb_wall_time,
            _fusion_status,
            _fusion_status_wall_time,
            _model_status,
            _model_status_wall_time,
            _model_detections,
            _model_detections_wall_time,
            _search_status,
            _search_status_wall_time,
            search_decision,
            _search_decision_wall_time,
            _search_markers,
            _search_markers_wall_time,
            latest_reasoned_decision,
            _latest_reasoned_decision_wall_time,
            _task_plan,
            _task_plan_wall_time,
            _patrol_status,
            _patrol_status_wall_time,
            _patrol_route,
            _patrol_route_wall_time,
            _patrol_waypoints,
            _patrol_waypoints_wall_time,
            active_patrol_goal,
            active_patrol_goal_wall_time,
        ) = self.state.snapshot()
        search_payload = parse_json_object(_search_status)
        search_active = search_task_active(search_payload)
        patrol_active = patrol_runtime_active(
            search_payload,
            _patrol_status,
            _patrol_status_wall_time,
            active_patrol_goal_wall_time,
        )
        if not navigation_overlay_enabled(search_payload, patrol_active):
            self.state.set_path("service_global", Path())
            self.state.set_path("service_local", Path())
            return
        if search_active and goal is None:
            goal = pose_from_search_payload(parse_json_object(search_decision)) or pose_from_search_payload(
                parse_json_object(latest_reasoned_decision)
            )
        if not search_active:
            goal = pose_from_active_patrol_goal(active_patrol_goal)
        if odom is None or goal is None:
            self.state.set_path("service_global", Path())
            self.state.set_path("service_local", Path())
            return
        if "local" not in grids:
            return
        start = PoseStamped()
        start.header.frame_id = "world"
        start.header.stamp = rospy.Time.now()
        start.pose = odom.pose.pose
        request_goal = PoseStamped()
        request_goal.header.frame_id = goal.header.frame_id or "world"
        request_goal.header.stamp = rospy.Time.now()
        request_goal.pose = goal.pose
        try:
            response = self.proxy(start, request_goal, 0.35)
        except Exception as exc:
            text = str(exc)
            if text != self.last_error:
                rospy.logwarn("move_base make_plan overlay unavailable: %s", exc)
                self.last_error = text
            return
        plan = response.plan
        if len(plan.poses) < 2:
            self.state.set_path("service_global", Path())
            self.state.set_path("service_local", Path())
            return
        if not plan.header.frame_id:
            plan.header.frame_id = "world"
        self.state.set_path("service_global", plan)
        self.state.set_path("service_local", local_plan_segment(plan))


def main() -> None:
    rospy.init_node("mapping_semantic_planning_dashboard", anonymous=True)
    state = SharedState()
    rospy.Subscriber(
        "/semantic_lio_fusion/lio_occupancy_grid",
        OccupancyGrid,
        lambda msg: state.set_grid("lio", msg),
        queue_size=1,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/semantic_object_costmap",
        OccupancyGrid,
        lambda msg: state.set_grid("semantic", msg),
        queue_size=1,
    )
    rospy.Subscriber(
        "/move_base/local_costmap/costmap",
        OccupancyGrid,
        lambda msg: state.set_grid("local", msg),
        queue_size=1,
    )
    rospy.Subscriber(
        "/move_base/NavfnROS/plan",
        Path,
        lambda msg: state.set_path("global", msg),
        queue_size=1,
    )
    rospy.Subscriber(
        "/move_base/TebLocalPlannerROS/local_plan",
        Path,
        lambda msg: state.set_path("local", msg),
        queue_size=1,
    )
    rospy.Subscriber("/semantic_lio_fusion/object_markers", MarkerArray, state.set_markers, queue_size=1)
    rospy.Subscriber("/smart_car/odom", Odometry, state.set_odom, queue_size=10)
    rgb_topic = rospy.get_param("~rgb_topic", os.environ.get("DASHBOARD_RGB_TOPIC", "/smart_car/depth_camera/rgb/image_raw"))
    rospy.loginfo("dashboard RGB topic: %s", rgb_topic)
    rospy.Subscriber(rgb_topic, RosImage, state.set_rgb, queue_size=2)
    rospy.Subscriber(
        "/semantic_lio_fusion/status",
        String,
        state.set_fusion_status,
        queue_size=2,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/online_semantic_observer/status",
        String,
        state.set_model_status,
        queue_size=2,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/online_semantic_observer/detections",
        String,
        state.set_model_detections,
        queue_size=2,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/search_status",
        String,
        state.set_search_status,
        queue_size=2,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/search_decision",
        String,
        state.set_search_decision,
        queue_size=2,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/search_markers",
        MarkerArray,
        state.set_search_markers,
        queue_size=1,
    )
    rospy.Subscriber(
        "/semantic_lio_fusion/task_plan",
        String,
        state.set_task_plan,
        queue_size=1,
    )
    rospy.Subscriber(
        "/semantic_map/patrol_execution_status",
        String,
        state.set_patrol_status,
        queue_size=5,
    )
    rospy.Subscriber(
        "/semantic_map/patrol_route",
        Path,
        state.set_patrol_route,
        queue_size=1,
    )
    rospy.Subscriber(
        "/semantic_map/patrol_waypoints",
        MarkerArray,
        state.set_patrol_waypoints,
        queue_size=1,
    )
    rospy.Subscriber(
        "/semantic_map/active_patrol_goal",
        MarkerArray,
        state.set_active_patrol_goal,
        queue_size=1,
    )
    rospy.Subscriber("/move_base_simple/goal", PoseStamped, state.set_goal, queue_size=1)
    rospy.Subscriber(
        "/move_base/goal",
        MoveBaseActionGoal,
        lambda msg: state.set_goal(msg.goal.target_pose),
        queue_size=1,
    )
    MoveBasePlanOverlay(state)

    dashboard = Dashboard(state)
    dashboard.run()


if __name__ == "__main__":
    main()
