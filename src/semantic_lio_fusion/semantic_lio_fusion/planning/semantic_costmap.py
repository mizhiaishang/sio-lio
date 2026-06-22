from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np

from semantic_lio_fusion.domain import ObjectNode, SceneGraph


@dataclass(frozen=True)
class Costmap2D:
    origin_xy: tuple
    resolution_m: float
    width: int
    height: int
    data: np.ndarray

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(np.floor((x - self.origin_xy[0]) / self.resolution_m))
        gy = int(np.floor((y - self.origin_xy[1]) / self.resolution_m))
        return gx, gy


class SemanticCostmapProjector:
    """Projects object bboxes into a conservative 2D occupancy grid."""

    def __init__(self, resolution_m: float = 0.1, inflation_m: float = 0.25) -> None:
        self.resolution_m = resolution_m
        self.inflation_m = inflation_m

    def project(
        self,
        graph: SceneGraph,
        origin_xy: tuple,
        width: int,
        height: int,
        occupied_value: int = 100,
    ) -> Costmap2D:
        data = np.zeros((height, width), dtype=np.int16)
        costmap = Costmap2D(origin_xy, self.resolution_m, width, height, data)
        for obj in graph.objects:
            if obj.status in {"deleted", "merged"}:
                continue
            self._mark_object(costmap, obj, occupied_value)
        return costmap

    def _mark_object(self, costmap: Costmap2D, obj: ObjectNode, value: int) -> None:
        cx, cy, _ = obj.bbox_map.center
        sx, sy, _ = obj.bbox_map.size
        half_x = sx / 2.0 + self.inflation_m
        half_y = sy / 2.0 + self.inflation_m
        min_gx, min_gy = costmap.world_to_grid(cx - half_x, cy - half_y)
        max_gx, max_gy = costmap.world_to_grid(cx + half_x, cy + half_y)
        min_gx = max(0, min_gx)
        min_gy = max(0, min_gy)
        max_gx = min(costmap.width - 1, max_gx)
        max_gy = min(costmap.height - 1, max_gy)
        if min_gx > max_gx or min_gy > max_gy:
            return
        costmap.data[min_gy : max_gy + 1, min_gx : max_gx + 1] = value
