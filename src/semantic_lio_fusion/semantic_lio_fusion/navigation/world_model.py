from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


UNKNOWN = -1
FREE = 0
OCCUPIED = 100


def is_excluded_semantic_label(label: object) -> bool:
    text = str(label or "").strip().lower()
    normalized = text.replace("-", "_").replace(" ", "_")
    tokens = {token for token in normalized.split("_") if token}
    return "门" in text or bool(tokens & {"door", "doors", "doorway", "entryway"})


def semantic_terms(*values: object) -> List[str]:
    text = " ".join(str(item or "") for item in values).strip().lower()
    if not text:
        return []
    for ch in ",.;:，。；：/\\|()[]{}-_":
        text = text.replace(ch, " ")
    return [part for part in text.split() if part]


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float = 0.0
    timestamp: float = 0.0
    confidence: float = 1.0

    def xy(self) -> Tuple[float, float]:
        return self.x, self.y


@dataclass(frozen=True)
class NavigationGoal:
    x: float
    y: float
    yaw: float = 0.0
    frame_id: str = "world"
    name: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "frame_id": self.frame_id,
            "x": self.x,
            "y": self.y,
            "yaw": self.yaw,
        }


@dataclass
class Frontier:
    id: str
    cells: List[Tuple[int, int]]
    centroid_cell: Tuple[int, int]
    centroid_world: Tuple[float, float]
    information_gain: float
    travel_cost: float = 0.0
    revisit_penalty: float = 0.0
    attempt_penalty: float = 0.0
    failed_penalty: float = 0.0
    risk_score: float = 0.0
    semantic_score: float = 0.0
    score: float = 0.0
    nearby_objects: List[str] = field(default_factory=list)
    semantic_reason: str = ""
    semantic_evidence: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class SemanticObject2D:
    id: str
    label: str
    position: Tuple[float, float]
    confidence: float = 1.0
    caption: str = ""
    status: str = "active"
    source: str = ""
    class_names: List[str] = field(default_factory=list)
    feature_path: str = ""
    feature_model: str = ""
    num_observations: int = 0
    bbox_center: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_extent: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_3d: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class SearchHistory:
    attempted_goals: List[Tuple[float, float]] = field(default_factory=list)
    visited_goals: List[Tuple[float, float]] = field(default_factory=list)
    failed_goals: List[Tuple[float, float]] = field(default_factory=list)
    rejected_objects: List[str] = field(default_factory=list)
    last_decisions: List[Dict[str, object]] = field(default_factory=list)

    def add_attempted(self, goal: Tuple[float, float]) -> None:
        self.attempted_goals.append(goal)

    def add_visited(self, goal: Tuple[float, float]) -> None:
        self.visited_goals.append(goal)

    def add_failed(self, goal: Tuple[float, float]) -> None:
        self.failed_goals.append(goal)

    def add_rejected_object(self, object_id: str) -> None:
        if object_id not in self.rejected_objects:
            self.rejected_objects.append(object_id)

    def add_decision(self, decision: Dict[str, object], max_items: int = 50) -> None:
        self.last_decisions.append(decision)
        if len(self.last_decisions) > max_items:
            self.last_decisions = self.last_decisions[-max_items:]

    def revisit_penalty(self, goal: Tuple[float, float], radius: float = 1.0) -> float:
        if not self.visited_goals:
            return 0.0
        point = np.asarray(goal, dtype=float)
        close_visits = sum(
            np.linalg.norm(point - np.asarray(old, dtype=float)) < radius
            for old in self.visited_goals
        )
        return float(close_visits)

    def attempt_penalty(self, goal: Tuple[float, float], radius: float = 1.0) -> float:
        if not self.attempted_goals:
            return 0.0
        point = np.asarray(goal, dtype=float)
        close_attempts = sum(
            np.linalg.norm(point - np.asarray(old, dtype=float)) < radius
            for old in self.attempted_goals
        )
        return float(close_attempts)

    def failed_penalty(self, goal: Tuple[float, float], radius: float = 1.0) -> float:
        if not self.failed_goals:
            return 0.0
        point = np.asarray(goal, dtype=float)
        close_failures = sum(
            np.linalg.norm(point - np.asarray(old, dtype=float)) < radius
            for old in self.failed_goals
        )
        return float(close_failures)

    def was_failed(self, goal: Tuple[float, float], radius: float = 1.0) -> bool:
        if not self.failed_goals:
            return False
        point = np.asarray(goal, dtype=float)
        return any(np.linalg.norm(point - np.asarray(old, dtype=float)) < radius for old in self.failed_goals)


class WorldModel:
    """Shared state for patrol/search/navigation decisions."""

    def __init__(self, resolution: float = 0.1, origin: Tuple[float, float] = (0.0, 0.0)):
        self.resolution = resolution
        self.origin = origin
        self.pose = Pose2D(0.0, 0.0, 0.0)
        self.occupancy_grid: Optional[np.ndarray] = None
        self.occupancy_updated_at: float = 0.0
        self.pose_updated_at: float = 0.0
        self.semantic_updated_at: float = 0.0
        self.search_stage: str = "INIT"
        self.frontiers: List[Frontier] = []
        self.semantic_objects: Dict[str, SemanticObject2D] = {}
        self._last_semantic_graph_version: str = ""
        self.semantic_merge_radius_m: float = 0.9
        self.history = SearchHistory()

    def update_pose(self, pose: Pose2D) -> None:
        if pose.timestamp <= 0.0:
            pose.timestamp = time.time()
        self.pose = pose
        self.pose_updated_at = pose.timestamp

    def update_occupancy_grid(
        self,
        grid: np.ndarray,
        resolution: Optional[float] = None,
        origin: Optional[Tuple[float, float]] = None,
    ) -> None:
        if grid.ndim != 2:
            raise ValueError("occupancy grid must be a 2D array")
        self.occupancy_grid = grid.astype(np.int16, copy=True)
        self.occupancy_updated_at = time.time()
        if resolution is not None:
            self.resolution = resolution
        if origin is not None:
            self.origin = origin

    def update_frontiers(self, frontiers: Iterable[Frontier]) -> None:
        self.frontiers = list(frontiers)

    def add_semantic_object(self, obj: SemanticObject2D) -> None:
        if is_excluded_semantic_label(obj.label):
            return
        if obj.id in self.history.rejected_objects and obj.status == "active":
            obj.status = "rejected"
        current_id = obj.id if obj.id in self.semantic_objects else self._find_matching_semantic_object_id(obj)
        if current_id:
            obj = self._merge_semantic_objects(self.semantic_objects[current_id], obj, object_id=current_id)
        self.semantic_objects[obj.id] = obj
        self.semantic_updated_at = time.time()

    def add_semantic_objects(self, objects: Iterable[SemanticObject2D], graph_version: str = "") -> None:
        if graph_version:
            self._last_semantic_graph_version = str(graph_version)
        for obj in objects:
            self.add_semantic_object(obj)

    def set_search_stage(self, stage: str) -> None:
        self.search_stage = stage

    def mark_object_rejected(self, object_id: str) -> None:
        self.history.add_rejected_object(object_id)
        obj = self.semantic_objects.get(object_id)
        if obj is not None:
            obj.status = "rejected"

    def mark_object_verified(self, object_id: str) -> None:
        obj = self.semantic_objects.get(object_id)
        if obj is not None:
            obj.status = "verified"

    def _find_matching_semantic_object_id(self, obj: SemanticObject2D) -> str:
        if not self.semantic_objects:
            return ""
        target_terms = set(self._semantic_object_terms(obj))
        if not target_terms:
            return ""
        point = np.asarray(obj.position, dtype=float)
        best_object_id = ""
        best_distance = None
        for object_id, current in self.semantic_objects.items():
            if current.status == "rejected" and obj.status == "active":
                continue
            current_terms = set(self._semantic_object_terms(current))
            if not current_terms or not (target_terms & current_terms):
                continue
            distance = float(np.linalg.norm(point - np.asarray(current.position, dtype=float)))
            if distance > self.semantic_merge_radius_m:
                continue
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_object_id = object_id
        return best_object_id

    def _semantic_object_terms(self, obj: SemanticObject2D) -> List[str]:
        return semantic_terms(obj.label, obj.caption, *obj.class_names)

    def _merge_semantic_objects(
        self,
        current: SemanticObject2D,
        incoming: SemanticObject2D,
        object_id: str,
    ) -> SemanticObject2D:
        current_weight = max(1, int(current.num_observations or 1))
        incoming_weight = max(1, int(incoming.num_observations or 1))
        total_weight = current_weight + incoming_weight
        current_xy = np.asarray(current.position, dtype=float)
        incoming_xy = np.asarray(incoming.position, dtype=float)
        merged_xy = (current_xy * current_weight + incoming_xy * incoming_weight) / float(total_weight)
        current_xyz = np.asarray(current.position_3d, dtype=float)
        incoming_xyz = np.asarray(incoming.position_3d, dtype=float)
        use_current_xyz = bool(np.linalg.norm(current_xyz) > 0.0)
        use_incoming_xyz = bool(np.linalg.norm(incoming_xyz) > 0.0)
        if use_current_xyz and use_incoming_xyz:
            merged_xyz = (current_xyz * current_weight + incoming_xyz * incoming_weight) / float(total_weight)
        elif use_incoming_xyz:
            merged_xyz = incoming_xyz
        else:
            merged_xyz = current_xyz
        merged_class_names = list(dict.fromkeys(list(current.class_names) + list(incoming.class_names)))
        status = incoming.status or current.status
        if current.status in {"verified", "rejected"} and status == "active":
            status = current.status
        return SemanticObject2D(
            id=object_id,
            label=incoming.label or current.label,
            position=(float(merged_xy[0]), float(merged_xy[1])),
            confidence=max(float(current.confidence), float(incoming.confidence)),
            caption=incoming.caption or current.caption or incoming.label or current.label,
            status=status,
            source=incoming.source or current.source,
            class_names=merged_class_names,
            feature_path=incoming.feature_path or current.feature_path,
            feature_model=incoming.feature_model or current.feature_model,
            num_observations=max(int(current.num_observations or 0), 0)
            + max(int(incoming.num_observations or 0), 1),
            bbox_center=tuple(float(v) for v in (incoming.bbox_center or current.bbox_center)),
            bbox_extent=tuple(float(v) for v in (incoming.bbox_extent or current.bbox_extent)),
            position_3d=tuple(float(v) for v in merged_xyz),
        )

    def record_decision(self, decision: Dict[str, object]) -> None:
        self.history.add_decision(decision)

    def record_goal_attempt(self, goal: Tuple[float, float]) -> None:
        self.history.add_attempted(goal)

    def world_to_cell(self, point: Tuple[float, float]) -> Tuple[int, int]:
        col = int(round((point[0] - self.origin[0]) / self.resolution))
        row = int(round((point[1] - self.origin[1]) / self.resolution))
        return row, col

    def cell_to_world(self, cell: Tuple[int, int]) -> Tuple[float, float]:
        row, col = cell
        return self.origin[0] + col * self.resolution, self.origin[1] + row * self.resolution

    def in_bounds(self, cell: Tuple[int, int]) -> bool:
        if self.occupancy_grid is None:
            return False
        row, col = cell
        return 0 <= row < self.occupancy_grid.shape[0] and 0 <= col < self.occupancy_grid.shape[1]

    def cell_value(self, cell: Tuple[int, int]) -> Optional[int]:
        if self.occupancy_grid is None or not self.in_bounds(cell):
            return None
        row, col = cell
        return int(self.occupancy_grid[row, col])

    def is_free_cell(self, cell: Tuple[int, int]) -> bool:
        return self.cell_value(cell) == FREE

    def nearest_free_world(
        self,
        point: Tuple[float, float],
        max_radius_cells: int = 16,
        min_clearance_cells: int = 0,
    ) -> Optional[Tuple[float, float]]:
        if self.occupancy_grid is None:
            return None
        center = self.world_to_cell(point)
        if self.is_free_cell(center) and self.has_obstacle_clearance(center, min_clearance_cells):
            return self.cell_to_world(center)

        best_cell = None
        best_distance = None
        center_arr = np.asarray(center, dtype=float)
        for radius in range(1, max_radius_cells + 1):
            r0 = max(0, center[0] - radius)
            r1 = min(self.occupancy_grid.shape[0], center[0] + radius + 1)
            c0 = max(0, center[1] - radius)
            c1 = min(self.occupancy_grid.shape[1], center[1] + radius + 1)
            free_rows, free_cols = np.where(self.occupancy_grid[r0:r1, c0:c1] == FREE)
            for rel_row, rel_col in zip(free_rows, free_cols):
                cell = (int(r0 + rel_row), int(c0 + rel_col))
                if not self.has_obstacle_clearance(cell, min_clearance_cells):
                    continue
                distance = float(np.linalg.norm(np.asarray(cell, dtype=float) - center_arr))
                if best_distance is None or distance < best_distance:
                    best_cell = cell
                    best_distance = distance
            if best_cell is not None:
                return self.cell_to_world(best_cell)
        return None

    def has_obstacle_clearance(self, cell: Tuple[int, int], min_clearance_cells: int = 0) -> bool:
        if self.occupancy_grid is None or not self.in_bounds(cell):
            return False
        if not self.is_free_cell(cell):
            return False
        radius = max(0, int(min_clearance_cells))
        if radius == 0:
            return True
        row, col = cell
        r0 = max(0, row - radius)
        r1 = min(self.occupancy_grid.shape[0], row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(self.occupancy_grid.shape[1], col + radius + 1)
        patch = self.occupancy_grid[r0:r1, c0:c1]
        return not bool(np.any(patch >= OCCUPIED))

    def objects_near(self, point: Tuple[float, float], radius: float) -> List[SemanticObject2D]:
        center = np.asarray(point, dtype=float)
        result = []
        for obj in self.semantic_objects.values():
            distance = float(np.linalg.norm(center - np.asarray(obj.position, dtype=float)))
            if distance <= radius:
                result.append(obj)
        return result

    def map_stats(self) -> Dict[str, float]:
        if self.occupancy_grid is None:
            return {"unknown": 0.0, "free": 0.0, "occupied": 0.0, "known_ratio": 0.0}
        total = float(self.occupancy_grid.size)
        unknown = float(np.sum(self.occupancy_grid == UNKNOWN))
        free = float(np.sum(self.occupancy_grid == FREE))
        occupied = float(np.sum(self.occupancy_grid >= OCCUPIED))
        return {
            "unknown": unknown,
            "free": free,
            "occupied": occupied,
            "known_ratio": (free + occupied) / max(total, 1.0),
        }

    def has_known_space(self, min_known_cells: int = 1) -> bool:
        stats = self.map_stats()
        return (float(stats["free"]) + float(stats["occupied"])) >= float(min_known_cells)

    def summary(self, max_frontiers: int = 5, max_objects: int = 8) -> str:
        stats = self.map_stats()
        lines = [
            "pose: x=%.2f, y=%.2f, yaw=%.2f" % (self.pose.x, self.pose.y, self.pose.yaw),
            "map: free=%d, occupied=%d, unknown=%d, known_ratio=%.3f"
            % (int(stats["free"]), int(stats["occupied"]), int(stats["unknown"]), stats["known_ratio"]),
            "search_stage: %s" % self.search_stage,
            "frontier_count: %d" % len(self.frontiers),
            "attempted_goal_count: %d" % len(self.history.attempted_goals),
            "visited_goal_count: %d" % len(self.history.visited_goals),
            "failed_goal_count: %d" % len(self.history.failed_goals),
            "rejected_object_count: %d" % len(self.history.rejected_objects),
            "frontiers:",
        ]
        for frontier in sorted(self.frontiers, key=lambda item: item.score, reverse=True)[:max_frontiers]:
            lines.append(
                "- %s: pos=%s, score=%.3f, info=%.1f, cost=%.2f, attempt=%.1f, revisit=%.1f, failed=%.1f, risk=%.2f, semantic=%.2f"
                % (
                    frontier.id,
                    frontier.centroid_world,
                    frontier.score,
                    frontier.information_gain,
                    frontier.travel_cost,
                    frontier.attempt_penalty,
                    frontier.revisit_penalty,
                    frontier.failed_penalty,
                    frontier.risk_score,
                    frontier.semantic_score,
                )
            )
        lines.append("semantic_objects:")
        for obj in list(self.semantic_objects.values())[:max_objects]:
            lines.append(
                "- %s: %s, pos=%s, confidence=%.2f, status=%s"
                % (obj.id, obj.label, obj.position, obj.confidence, obj.status)
            )
        return "\n".join(lines)
