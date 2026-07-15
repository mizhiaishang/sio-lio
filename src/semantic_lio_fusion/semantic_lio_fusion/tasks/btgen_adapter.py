from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from semantic_lio_fusion.navigation.llm_client import OpenAICompatibleChatClient
from semantic_lio_fusion.navigation.world_model import WorldModel


WORKTREE_ROOT = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))
DEFAULT_AMBIGUOUS_BT_PATH = str(WORKTREE_ROOT / "src" / "WMNavigation" / "ambiguous_bt_planner")


@dataclass(frozen=True)
class BTGenPlannerConfig:
    import_path: str = DEFAULT_AMBIGUOUS_BT_PATH
    generator: str = "auto"
    max_tokens: int = 1800
    temperature: float = 0.0
    include_runtime_context: bool = True
    allow_local_fallback: bool = True


@dataclass
class BTPlan:
    instruction: str
    behavior_tree_xml: str
    validation: Dict[str, object]
    planner_backend: str
    raw_response: str = ""
    generated_at: float = field(default_factory=time.time)
    runtime_context: Dict[str, object] = field(default_factory=dict)
    fallback_reason: str = ""
    prompt: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "instruction": self.instruction,
            "execution_mode": "btgen_primitive_executor",
            "behavior_tree_id": "btgen_runtime_tree",
            "behavior_tree_xml": self.behavior_tree_xml,
            "validation": dict(self.validation),
            "planner_backend": self.planner_backend,
            "raw_response": self.raw_response,
            "generated_at": self.generated_at,
            "runtime_context": dict(self.runtime_context),
            "fallback_reason": self.fallback_reason,
            "prompt": self.prompt,
        }


def plan_with_btgen(
    instruction: str,
    world: WorldModel,
    client: Optional[OpenAICompatibleChatClient] = None,
    config: Optional[BTGenPlannerConfig] = None,
    failure_context: Optional[Dict[str, object]] = None,
) -> BTPlan:
    cfg = config or BTGenPlannerConfig()
    modules = load_ambiguous_bt_modules(cfg.import_path)
    catalog = runtime_primitive_catalog(modules)
    validator = modules["BehaviorTreeValidator"](catalog)
    runtime_context = build_runtime_context(world, failure_context=failure_context)
    generator = (cfg.generator or "auto").lower()

    if generator in {"llm", "auto"} and client is not None and client.available:
        prompt = build_btgen_prompt(
            instruction=instruction,
            catalog=catalog,
            modules=modules,
            runtime_context=runtime_context if cfg.include_runtime_context else {},
            failure_context=failure_context,
        )
        try:
            content, _raw = client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "你是服务机器人 BehaviorTree.CPP 行为树生成器。"
                            "必须只输出 XML，不输出解释。"
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=int(cfg.max_tokens),
                temperature=float(cfg.temperature),
            )
            xml = modules["extract_xml"](content)
            validation = validator.validate(xml) if xml else modules["ValidationResult"](False, ["BT XML not found"])
            if validation.ok or generator == "llm":
                return BTPlan(
                    instruction=instruction,
                    behavior_tree_xml=xml,
                    validation=validation.to_dict(),
                    planner_backend="btgen_llm",
                    raw_response=content,
                    runtime_context=runtime_context,
                    prompt=prompt,
                )
        except Exception as exc:
            if generator == "llm" or not cfg.allow_local_fallback:
                return BTPlan(
                    instruction=instruction,
                    behavior_tree_xml="",
                    validation={"ok": False, "errors": [str(exc)], "warnings": []},
                    planner_backend="btgen_llm_error",
                    runtime_context=runtime_context,
                    fallback_reason=str(exc),
                    prompt=prompt,
                )

    if not cfg.allow_local_fallback:
        return BTPlan(
            instruction=instruction,
            behavior_tree_xml="",
            validation={"ok": False, "errors": ["LLM unavailable and local fallback disabled"], "warnings": []},
            planner_backend="btgen_unavailable",
            runtime_context=runtime_context,
        )

    planner = modules["AmbiguousInstructionPlanner"]()
    result = planner.plan(instruction, generator="local")
    return BTPlan(
        instruction=instruction,
        behavior_tree_xml=result.behavior_tree_xml,
        validation=dict(result.validation),
        planner_backend="ambiguous_bt_local_fallback",
        raw_response=json.dumps(result.to_dict(), ensure_ascii=False),
        runtime_context=runtime_context,
        fallback_reason="LLM unavailable or invalid; used ambiguous_bt local generator.",
        prompt=build_btgen_prompt(
            instruction=instruction,
            catalog=catalog,
            modules=modules,
            runtime_context=runtime_context if cfg.include_runtime_context else {},
            failure_context=failure_context,
        ),
    )


def load_ambiguous_bt_modules(import_path: str) -> Dict[str, object]:
    root = str(Path(import_path).expanduser())
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from ambiguous_bt_planner import AmbiguousInstructionPlanner
    from ambiguous_bt_planner.btgen_spec import default_one_shot, generation_rules
    from ambiguous_bt_planner.llm_generator import extract_xml
    from ambiguous_bt_planner.primitives import Primitive, PrimitiveCatalog, default_primitives
    from ambiguous_bt_planner.validator import BehaviorTreeValidator, ValidationResult

    return {
        "AmbiguousInstructionPlanner": AmbiguousInstructionPlanner,
        "BehaviorTreeValidator": BehaviorTreeValidator,
        "Primitive": Primitive,
        "PrimitiveCatalog": PrimitiveCatalog,
        "ValidationResult": ValidationResult,
        "default_primitives": default_primitives,
        "default_one_shot": default_one_shot,
        "generation_rules": generation_rules,
        "extract_xml": extract_xml,
    }


def runtime_primitive_catalog(modules: Dict[str, object]):
    Primitive = modules["Primitive"]
    PrimitiveCatalog = modules["PrimitiveCatalog"]
    primitives = list(modules["default_primitives"]())
    existing = {item.name for item in primitives}
    extras = [
        Primitive("RememberPose", "action", "store the current robot pose for possible later use", [], ["name"]),
        Primitive("ReturnToPose", "action", "navigate back to a previously stored pose", [], ["name"]),
        Primitive("SetTaskMemory", "action", "store a short symbolic value on the task blackboard", ["key", "value"]),
    ]
    primitives.extend(item for item in extras if item.name not in existing)
    return PrimitiveCatalog(primitives)


def build_btgen_prompt(
    instruction: str,
    catalog,
    modules: Dict[str, object],
    runtime_context: Dict[str, object],
    failure_context: Optional[Dict[str, object]] = None,
) -> str:
    one_shot = modules["default_one_shot"]()
    rules = list(modules["generation_rules"]())
    rules.extend(
        [
            "The language model decides whether the task should return to a remembered pose; do not add return steps unless the instruction or task semantics require it.",
            "If a physical action is needed but no real actuator is available, use ExecuteTaskSkill with an explicit skill name; the runtime capability registry will decide real, virtual, or blocked execution.",
            "Use RememberPose and ReturnToPose only when returning is semantically useful, such as bringing an item back to the requester.",
            "For delivery tasks, finish at the delivery destination unless the instruction asks to return.",
            "When lower-level feedback says a target is missing or unreachable, generate a new branch that tries alternatives, explores frontiers, asks clarification, or reports failure.",
        ]
    )
    blocks = [
        "You are a BTGen-style behavior tree generator for an indoor mobile service robot.",
        catalog.prompt_block(),
        "Rules:\n" + "\n".join("- " + rule for rule in rules),
        "Runtime robot capabilities:\n" + json.dumps(runtime_capabilities(), ensure_ascii=False, indent=2),
        "Current world model summary:\n" + json.dumps(runtime_context, ensure_ascii=False, indent=2),
    ]
    if failure_context:
        blocks.append("Previous execution failure feedback:\n" + json.dumps(failure_context, ensure_ascii=False, indent=2))
    blocks.extend(
        [
            "One-shot task:\n" + one_shot["task"],
            "One-shot behavior tree:\n" + one_shot["tree"],
            "New user instruction:\n" + instruction,
            "Return only a valid BehaviorTree.CPP XML tree.",
        ]
    )
    return "\n\n".join(blocks)


def runtime_capabilities() -> Dict[str, object]:
    return {
        "real_capabilities": [
            "WorldModelReady",
            "QuerySemanticCandidates",
            "ExtractFrontiers",
            "ScoreFrontiers",
            "SelectCandidate",
            "SelectFrontier",
            "ComputeViewGoal",
            "MoveTo",
            "ArrivedAtGoal",
            "InspectTarget",
            "UpdateWorldModel",
            "RememberPose",
            "ReturnToPose",
            "ReportResult",
            "ReportFailure",
        ],
        "virtual_or_configurable_capabilities": [
            "ExecuteTaskSkill",
            "PrepareResources",
            "PickExtinguisher",
            "DischargeExtinguisher",
            "ReturnExtinguisher",
            "CleanupTask",
        ],
        "blocked_without_external_skill": [
            "low_level_velocity_control",
            "direct_coordinate_invention",
            "unlisted_primitives",
        ],
    }


def build_runtime_context(world: WorldModel, failure_context: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    objects = []
    for obj in list(world.semantic_objects.values())[:20]:
        objects.append(
            {
                "id": obj.id,
                "label": obj.label,
                "position": list(obj.position),
                "confidence": obj.confidence,
                "status": obj.status,
                "caption": obj.caption,
            }
        )
    frontiers = []
    for frontier in list(world.frontiers)[:12]:
        frontiers.append(
            {
                "id": frontier.id,
                "position": list(frontier.centroid_world),
                "score": frontier.score,
                "information_gain": frontier.information_gain,
                "semantic_score": frontier.semantic_score,
                "semantic_reason": frontier.semantic_reason,
            }
        )
    context = {
        "pose": {"x": world.pose.x, "y": world.pose.y, "yaw": world.pose.yaw},
        "map_stats": world.map_stats(),
        "search_stage": world.search_stage,
        "semantic_objects": objects,
        "frontiers": frontiers,
        "history": {
            "attempted_goal_count": len(world.history.attempted_goals),
            "visited_goal_count": len(world.history.visited_goals),
            "failed_goal_count": len(world.history.failed_goals),
            "rejected_object_count": len(world.history.rejected_objects),
        },
    }
    if failure_context:
        context["previous_failure"] = failure_context
    return context
