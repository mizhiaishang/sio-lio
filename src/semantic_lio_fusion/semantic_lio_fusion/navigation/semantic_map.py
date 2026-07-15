from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from semantic_lio_fusion.navigation.world_model import NavigationGoal, SemanticObject2D, WorldModel
from semantic_lio_fusion.navigation.conceptgraph_reasoning import ConceptGraphFeatureScorer


OBJECT_CATEGORY_ALIASES = {
    "refrigerator": {"refrigerator", "fridge", "freezer", "冰箱", "冷柜"},
    "fridge": {"refrigerator", "fridge", "freezer", "冰箱", "冷柜"},
    "printer": {"printer", "scanner", "打印机", "复印机"},
    "microwave": {"microwave", "微波炉"},
    "coffee_maker": {"coffee", "coffee_maker", "coffeemaker", "咖啡机"},
    "coffee maker": {"coffee", "coffee_maker", "coffeemaker", "咖啡机"},
    "chair": {"chair", "seat", "椅子", "座椅"},
    "table": {"table", "desk", "桌子", "办公桌"},
    "desk": {"table", "desk", "桌子", "办公桌"},
    "cabinet": {"cabinet", "shelf", "storage", "柜子", "储物柜", "架子"},
    "monitor": {"monitor", "screen", "display", "显示器", "屏幕"},
    "sofa": {"sofa", "couch", "沙发"},
    "plant": {"plant", "盆栽", "植物"},
    "sink": {"sink", "水槽"},
    "trash_can": {"trash", "trash_can", "bin", "垃圾桶"},
    "trash can": {"trash", "trash_can", "bin", "垃圾桶"},
}


@dataclass(frozen=True)
class ObjectCandidate:
    id: str
    label: str
    goal: NavigationGoal
    object_position: Tuple[float, float]
    score: float
    confidence: float
    reason: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "label": self.label,
            "goal": self.goal.as_dict(),
            "object_position": {"x": self.object_position[0], "y": self.object_position[1]},
            "score": self.score,
            "confidence": self.confidence,
            "reason": self.reason,
        }


class SemanticMap:
    """Object query layer over the fused ConceptGraph/LIO world state."""

    def __init__(
        self,
        world: WorldModel,
        standoff_m: float = 1.0,
        max_goal_search_cells: int = 16,
        min_goal_clearance_cells: int = 2,
        conceptgraph_scorer: Optional[ConceptGraphFeatureScorer] = None,
    ):
        self.world = world
        self.standoff_m = standoff_m
        self.max_goal_search_cells = max_goal_search_cells
        self.min_goal_clearance_cells = min_goal_clearance_cells
        self.conceptgraph_scorer = conceptgraph_scorer

    def find_object_candidates(
        self,
        goal_text: str,
        min_score: float = 0.15,
        max_results: int = 5,
    ) -> List[ObjectCandidate]:
        query_tokens = _tokens(goal_text)
        candidates = []
        for obj in self.world.semantic_objects.values():
            if obj.status in {"failed", "rejected"}:
                continue
            score, reason = self._object_match_score(goal_text, query_tokens, obj)
            if self.conceptgraph_scorer is not None:
                score, reason, _metadata = self.conceptgraph_scorer.score_object_candidate(
                    goal_text,
                    obj,
                    fallback_score=score,
                    fallback_reason=reason,
                )
                if not semantic_label_gate(goal_text, obj):
                    score = 0.0
                    reason = "对象标签/类别与目标类别不一致，拒绝仅凭CLIP相似度作为已发现目标: label=%s, target=%s" % (
                        obj.label,
                        goal_text,
                    )
            if score < min_score:
                continue
            nav_goal = self._standoff_goal(obj)
            if nav_goal is None:
                continue
            if self.world.history.was_failed((nav_goal.x, nav_goal.y)):
                continue
            candidates.append(
                ObjectCandidate(
                    id=obj.id,
                    label=obj.label,
                    goal=nav_goal,
                    object_position=obj.position,
                    score=score,
                    confidence=obj.confidence,
                    reason=reason,
                )
            )
        robot = np.asarray(self.world.pose.xy(), dtype=float)
        candidates.sort(
            key=lambda item: (
                -item.score,
                float(np.linalg.norm(np.asarray((item.goal.x, item.goal.y), dtype=float) - robot)),
            )
        )
        return candidates[:max_results]

    def _object_match_score(self, raw_query: str, query_tokens: set, obj: SemanticObject2D) -> Tuple[float, str]:
        object_text = " ".join([obj.label, obj.caption, obj.source, " ".join(obj.class_names)])
        query_compact = _compact_text(raw_query)
        object_compact = _compact_text(object_text)
        if query_compact and object_compact and (query_compact in object_compact or object_compact in query_compact):
            return float(obj.confidence), "substring match in label/caption"

        object_tokens = _tokens(object_text)
        if not query_tokens or not object_tokens:
            return 0.0, "no searchable token"
        overlap = query_tokens & object_tokens
        token_score = len(overlap) / float(len(query_tokens))
        score = float(token_score * max(0.0, min(obj.confidence, 1.0)))
        return score, "matched tokens: %s" % ", ".join(sorted(overlap)) if overlap else "label/caption similarity"

    def _standoff_goal(self, obj: SemanticObject2D) -> Optional[NavigationGoal]:
        robot = np.asarray(self.world.pose.xy(), dtype=float)
        center = np.asarray(obj.position, dtype=float)
        direction = robot - center
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            direction = np.array([1.0, 0.0])
        else:
            direction = direction / norm
        raw_goal = tuple((center + direction * self.standoff_m).tolist())
        free_goal = self.world.nearest_free_world(
            raw_goal,
            max_radius_cells=self.max_goal_search_cells,
            min_clearance_cells=self.min_goal_clearance_cells,
        )
        if free_goal is None:
            free_goal = raw_goal
        yaw = float(np.arctan2(center[1] - free_goal[1], center[0] - free_goal[0]))
        return NavigationGoal(
            x=float(free_goal[0]),
            y=float(free_goal[1]),
            yaw=yaw,
            frame_id="world",
            name=obj.label,
        )


def _tokens(text: str) -> set:
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text or "")
    normalized = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", " ", normalized)
    return {token for token in normalized.lower().split() if token}


def _compact_text(text: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", (text or "").lower())


def semantic_label_gate(goal_text: str, obj: SemanticObject2D) -> bool:
    goal_aliases = aliases_for_goal(goal_text)
    if not goal_aliases:
        return True
    object_text = " ".join([obj.label, obj.caption, " ".join(obj.class_names)])
    object_compact = _compact_text(object_text)
    object_tokens = _tokens(object_text)
    for alias in goal_aliases:
        alias_compact = _compact_text(alias)
        if alias_compact and alias_compact in object_compact:
            return True
        if alias.lower() in object_tokens:
            return True
    return False


def aliases_for_goal(goal_text: str) -> set:
    compact_goal = _compact_text(goal_text)
    goal_tokens = _tokens(goal_text)
    aliases = set()
    for key, values in OBJECT_CATEGORY_ALIASES.items():
        key_compact = _compact_text(key)
        if key_compact and key_compact in compact_goal:
            aliases.update(values)
        if key.lower() in goal_tokens:
            aliases.update(values)
        for value in values:
            value_compact = _compact_text(value)
            if value_compact and value_compact in compact_goal:
                aliases.update(values)
                break
            if str(value).lower() in goal_tokens:
                aliases.update(values)
                break
    return aliases
