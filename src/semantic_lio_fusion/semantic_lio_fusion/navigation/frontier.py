from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from semantic_lio_fusion.navigation.world_model import FREE, OCCUPIED, UNKNOWN, Frontier, WorldModel
from semantic_lio_fusion.navigation.conceptgraph_reasoning import ConceptGraphFeatureScorer


class FrontierExplorer:
    """Extract and score free/unknown boundaries from an OccupancyGrid."""

    def __init__(
        self,
        min_cluster_size: int = 3,
        information_radius_cells: int = 4,
        obstacle_radius_cells: int = 2,
        semantic_radius_m: float = 2.5,
        information_weight: float = 1.0,
        travel_weight: float = 1.0,
        revisit_weight: float = 20.0,
        risk_weight: float = 3.0,
        semantic_weight: float = 2.0,
        attempt_weight: float = 8.0,
        failed_weight: float = 30.0,
        memory_radius_m: float = 1.2,
        min_information_gain: int = 1,
        conceptgraph_scorer: Optional[ConceptGraphFeatureScorer] = None,
        goal_text: str = "",
    ):
        self.min_cluster_size = min_cluster_size
        self.information_radius_cells = information_radius_cells
        self.obstacle_radius_cells = obstacle_radius_cells
        self.semantic_radius_m = semantic_radius_m
        self.information_weight = information_weight
        self.travel_weight = travel_weight
        self.revisit_weight = revisit_weight
        self.risk_weight = risk_weight
        self.semantic_weight = semantic_weight
        self.attempt_weight = attempt_weight
        self.failed_weight = failed_weight
        self.memory_radius_m = memory_radius_m
        self.min_information_gain = int(min_information_gain)
        self.conceptgraph_scorer = conceptgraph_scorer
        self.goal_text = goal_text

    def set_goal_text(self, goal_text: str) -> None:
        self.goal_text = str(goal_text or "")

    def extract(self, world: WorldModel) -> List[Frontier]:
        if world.occupancy_grid is None:
            return []

        grid = world.occupancy_grid
        clusters = self._cluster(self._frontier_mask(grid))
        pose_xy = np.asarray([world.pose.x, world.pose.y], dtype=float)
        frontiers = []
        for idx, cells in enumerate(clusters):
            if len(cells) < self.min_cluster_size:
                continue
            centroid_cell = self._representative_cell(grid, cells)
            centroid_world = world.cell_to_world(centroid_cell)
            travel_cost = float(np.linalg.norm(np.asarray(centroid_world, dtype=float) - pose_xy))
            information_gain = float(self._cluster_information_gain(grid, cells))
            if information_gain < self.min_information_gain:
                continue
            revisit_penalty = world.history.revisit_penalty(centroid_world, radius=self.memory_radius_m)
            attempt_penalty = world.history.attempt_penalty(centroid_world, radius=self.memory_radius_m)
            failed_penalty = world.history.failed_penalty(centroid_world, radius=self.memory_radius_m)
            risk_score = self._risk_near_obstacle(grid, centroid_cell)
            nearby_objects = world.objects_near(centroid_world, self.semantic_radius_m)
            if self.conceptgraph_scorer is not None and self.goal_text:
                semantic_score, semantic_reason, semantic_evidence = self.conceptgraph_scorer.score_frontier(
                    self.goal_text,
                    Frontier(
                        id="frontier_%03d" % idx,
                        cells=cells,
                        centroid_cell=centroid_cell,
                        centroid_world=centroid_world,
                        information_gain=information_gain,
                    ),
                    world,
                )
                nearby_object_ids = [str(item.get("id")) for item in semantic_evidence if item.get("id")]
            else:
                semantic_score = sum(max(0.0, min(float(obj.confidence), 1.0)) for obj in nearby_objects)
                semantic_reason = "附近对象置信度累加=%.3f；未启用ConceptGraph神经语义评分" % semantic_score
                semantic_evidence = []
                nearby_object_ids = [obj.id for obj in nearby_objects]
            score = (
                self.information_weight * information_gain
                - self.travel_weight * travel_cost
                - self.attempt_weight * attempt_penalty
                - self.revisit_weight * revisit_penalty
                - self.failed_weight * failed_penalty
                - self.risk_weight * risk_score
                + self.semantic_weight * semantic_score
            )
            frontiers.append(
                Frontier(
                    id="frontier_%03d" % idx,
                    cells=cells,
                    centroid_cell=centroid_cell,
                    centroid_world=centroid_world,
                    information_gain=information_gain,
                    travel_cost=travel_cost,
                    revisit_penalty=revisit_penalty,
                    attempt_penalty=attempt_penalty,
                    failed_penalty=failed_penalty,
                    risk_score=risk_score,
                    semantic_score=semantic_score,
                    score=score,
                    nearby_objects=nearby_object_ids,
                    semantic_reason=semantic_reason,
                    semantic_evidence=semantic_evidence,
                )
            )
        frontiers.sort(key=lambda item: item.score, reverse=True)
        return frontiers

    def _frontier_mask(self, grid: np.ndarray) -> np.ndarray:
        free = grid == FREE
        unknown_neighbor = np.zeros_like(free, dtype=bool)
        for dr, dc in _NEIGHBORS_4:
            shifted_unknown = np.zeros_like(free, dtype=bool)
            src_r, dst_r = _shift_slices(grid.shape[0], dr)
            src_c, dst_c = _shift_slices(grid.shape[1], dc)
            shifted_unknown[dst_r, dst_c] = grid[src_r, src_c] == UNKNOWN
            unknown_neighbor |= shifted_unknown
        return free & unknown_neighbor

    def _cluster(self, mask: np.ndarray) -> List[List[Tuple[int, int]]]:
        visited = np.zeros_like(mask, dtype=bool)
        clusters = []
        rows, cols = mask.shape
        for row in range(rows):
            for col in range(cols):
                if visited[row, col] or not mask[row, col]:
                    continue
                queue = deque([(row, col)])
                visited[row, col] = True
                cells = []
                while queue:
                    cell = queue.popleft()
                    cells.append(cell)
                    for dr, dc in _NEIGHBORS_8:
                        nr, nc = cell[0] + dr, cell[1] + dc
                        if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            queue.append((nr, nc))
                clusters.append(cells)
        return clusters

    def _representative_cell(self, grid: np.ndarray, cells: List[Tuple[int, int]]) -> Tuple[int, int]:
        center = np.asarray(cells, dtype=float).mean(axis=0)
        best_cell = cells[0]
        best_key = None
        for cell in cells:
            info = self._count_unknown_near(grid, cell)
            distance_to_center = float(np.linalg.norm(np.asarray(cell, dtype=float) - center))
            key = (-info, distance_to_center)
            if best_key is None or key < best_key:
                best_key = key
                best_cell = cell
        return best_cell

    def _cluster_information_gain(self, grid: np.ndarray, cells: List[Tuple[int, int]]) -> int:
        unknown_cells = set()
        for row, col in cells:
            radius = self.information_radius_cells
            r0 = max(0, row - radius)
            r1 = min(grid.shape[0], row + radius + 1)
            c0 = max(0, col - radius)
            c1 = min(grid.shape[1], col + radius + 1)
            unknown_rows, unknown_cols = np.where(grid[r0:r1, c0:c1] == UNKNOWN)
            for rel_row, rel_col in zip(unknown_rows, unknown_cols):
                unknown_cells.add((int(r0 + rel_row), int(c0 + rel_col)))
        return len(unknown_cells)

    def _count_unknown_near(self, grid: np.ndarray, cell: Tuple[int, int]) -> int:
        return int(np.sum(_patch(grid, cell, self.information_radius_cells) == UNKNOWN))

    def _risk_near_obstacle(self, grid: np.ndarray, cell: Tuple[int, int]) -> float:
        patch = _patch(grid, cell, self.obstacle_radius_cells)
        return float(np.sum(patch >= OCCUPIED)) / max(float(patch.size), 1.0)


def _patch(grid: np.ndarray, cell: Tuple[int, int], radius: int) -> np.ndarray:
    row, col = cell
    r0 = max(0, row - radius)
    r1 = min(grid.shape[0], row + radius + 1)
    c0 = max(0, col - radius)
    c1 = min(grid.shape[1], col + radius + 1)
    return grid[r0:r1, c0:c1]


def _shift_slices(size: int, delta: int):
    if delta > 0:
        return slice(0, size - delta), slice(delta, size)
    if delta < 0:
        return slice(-delta, size), slice(0, size + delta)
    return slice(0, size), slice(0, size)


_NEIGHBORS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_NEIGHBORS_8 = _NEIGHBORS_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
