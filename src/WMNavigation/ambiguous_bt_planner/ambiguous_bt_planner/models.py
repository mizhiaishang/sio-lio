from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Intent:
    raw_instruction: str
    task_type: str
    target_category: str
    area_scope: str = "any"
    ordering: str = "best"
    target_count: int = 1
    inspection_required: bool = False
    ambiguity_level: str = "medium"
    confidence: float = 0.0
    missing_slots: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_instruction": self.raw_instruction,
            "task_type": self.task_type,
            "target_category": self.target_category,
            "area_scope": self.area_scope,
            "ordering": self.ordering,
            "target_count": self.target_count,
            "inspection_required": self.inspection_required,
            "ambiguity_level": self.ambiguity_level,
            "confidence": self.confidence,
            "missing_slots": list(self.missing_slots),
        }


@dataclass(frozen=True)
class ActionStep:
    step_id: str
    action_type: str
    description: str
    params: Dict[str, Any] = field(default_factory=dict)
    fallback: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "step_id": self.step_id,
            "action_type": self.action_type,
            "description": self.description,
            "params": dict(self.params),
        }
        if self.fallback:
            data["fallback"] = self.fallback
        return data


@dataclass(frozen=True)
class BehaviorTreeNode:
    node_type: str
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    children: List["BehaviorTreeNode"] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "type": self.node_type,
            "name": self.name,
        }
        if self.params:
            data["params"] = dict(self.params)
        if self.children:
            data["children"] = [child.to_dict() for child in self.children]
        return data


@dataclass(frozen=True)
class PlanResult:
    intent: Intent
    action_sequence: List[ActionStep]
    behavior_tree: BehaviorTreeNode
    behavior_tree_xml: str
    bt_generation_spec: Dict[str, Any] = field(default_factory=dict)
    validation: Dict[str, Any] = field(default_factory=dict)
    generation: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent.to_dict(),
            "action_sequence": [step.to_dict() for step in self.action_sequence],
            "behavior_tree": self.behavior_tree.to_dict(),
            "behavior_tree_xml": self.behavior_tree_xml,
            "bt_generation_spec": dict(self.bt_generation_spec),
            "validation": dict(self.validation),
            "generation": dict(self.generation),
            "notes": list(self.notes),
        }
