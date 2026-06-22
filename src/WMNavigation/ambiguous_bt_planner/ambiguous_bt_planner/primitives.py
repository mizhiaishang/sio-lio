from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class Primitive:
    name: str
    kind: str
    description: str
    required_attrs: List[str] = field(default_factory=list)
    optional_attrs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "required_attrs": list(self.required_attrs),
            "optional_attrs": list(self.optional_attrs),
        }


class PrimitiveCatalog:
    """BTGen-style registry of legal condition/action nodes."""

    def __init__(self, primitives: List[Primitive] = None) -> None:
        self.primitives = primitives or default_primitives()
        self._by_name = {item.name: item for item in self.primitives}

    def has(self, name: str) -> bool:
        return name in self._by_name

    def get(self, name: str) -> Primitive:
        return self._by_name[name]

    def to_dict(self) -> Dict[str, object]:
        return {"primitives": [item.to_dict() for item in self.primitives]}

    def prompt_block(self) -> str:
        lines = ["Allowed behavior tree primitives:"]
        for item in self.primitives:
            attrs = item.required_attrs + ["%s?" % attr for attr in item.optional_attrs]
            attr_text = ", ".join(attrs) if attrs else "no attributes"
            lines.append("- %s (%s): %s; attrs: %s" % (item.name, item.kind, item.description, attr_text))
        return "\n".join(lines)


def default_primitives() -> List[Primitive]:
    return [
        Primitive("WorldModelReady", "condition", "world model, pose, and map are available"),
        Primitive("HasSemanticCandidate", "condition", "semantic object candidates are available"),
        Primitive("HasFrontier", "condition", "frontier exploration goals are available"),
        Primitive("GoalReachable", "condition", "selected navigation goal is reachable"),
        Primitive("ArrivedAtGoal", "condition", "robot is within goal tolerance"),
        Primitive("TargetVerified", "condition", "target has been confirmed by perception"),
        Primitive("TaskTimeout", "condition", "task time budget is exhausted"),
        Primitive("FireRiskAcceptable", "condition", "fire is small enough for robot intervention"),
        Primitive("HasExtinguisherCandidate", "condition", "an extinguisher candidate is available"),
        Primitive("ExtinguisherSecured", "condition", "robot has successfully picked or secured extinguisher"),
        Primitive("FireExtinguished", "condition", "fire is confirmed extinguished"),
        Primitive("TaskExecutable", "condition", "task is safe and feasible for the robot"),
        Primitive("HasRequiredResource", "condition", "required task resource is available"),
        Primitive("TaskDone", "condition", "task completion condition is satisfied"),
        Primitive("ParseInstruction", "action", "parse fuzzy instruction into slots", ["text"]),
        Primitive("QuerySemanticCandidates", "action", "query known objects by target category", ["category"]),
        Primitive("RankCandidates", "action", "rank candidates by policy", ["policy"]),
        Primitive("SelectCandidate", "action", "select current best candidate"),
        Primitive("ComputeViewGoal", "action", "compute a safe standoff navigation goal", ["standoff_m"]),
        Primitive("MoveTo", "action", "send navigation goal to robot navigation stack", [], ["location", "goal"]),
        Primitive("InspectTarget", "action", "inspect current target using camera or semantic verifier", ["target"]),
        Primitive("ExtractFrontiers", "action", "extract unknown-space frontier candidates"),
        Primitive("ScoreFrontiers", "action", "score frontier candidates using distance and information gain"),
        Primitive("SelectFrontier", "action", "select next frontier exploration goal"),
        Primitive("UpdateWorldModel", "action", "refresh map, pose, objects, and search history"),
        Primitive("MarkRejected", "action", "mark a candidate as rejected"),
        Primitive("SelectNextCandidate", "action", "switch to the next candidate"),
        Primitive("AskClarification", "action", "ask user for missing target or area information", ["missing"]),
        Primitive("ReportResult", "action", "report final task result"),
        Primitive("ReportFailure", "action", "report why the task cannot be completed"),
        Primitive("RaiseFireAlert", "action", "raise fire alarm and switch to emergency task mode"),
        Primitive("PickExtinguisher", "action", "pick up or secure a fire extinguisher"),
        Primitive("SearchFireSource", "action", "find the active fire source", [], ["area"]),
        Primitive("AssessFireSafety", "action", "assess whether robot can safely fight the fire"),
        Primitive("DischargeExtinguisher", "action", "aim and discharge extinguisher at fire source"),
        Primitive("ReturnExtinguisher", "action", "return extinguisher to original or safe storage point"),
        Primitive("EvacuateAndAlert", "action", "retreat to safety and request human intervention"),
        Primitive("DecomposeTask", "action", "decompose ambiguous task into resources, target, execution, verification, cleanup", ["task"]),
        Primitive("InferRequiredResources", "action", "infer tools or objects required by the task"),
        Primitive("ResolveResourceCandidates", "action", "find resource candidates in semantic map"),
        Primitive("PrepareResources", "action", "navigate to and acquire or prepare resources"),
        Primitive("ResolveTaskTarget", "action", "find or infer the target or area where the task must be performed"),
        Primitive("AssessTaskSafety", "action", "check whether task can be safely performed by robot"),
        Primitive("ExecuteTaskSkill", "action", "execute a high-level skill chosen from task semantics", ["skill"]),
        Primitive("VerifyTaskDone", "action", "verify completion using perception or world state"),
        Primitive("CleanupTask", "action", "return tools, restore state, or record cleanup result"),
        Primitive("EscalateToHuman", "action", "request human help when task is unsafe or under-specified"),
    ]
