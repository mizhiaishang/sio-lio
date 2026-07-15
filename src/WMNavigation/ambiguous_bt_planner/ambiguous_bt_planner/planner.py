from __future__ import annotations

from ambiguous_bt_planner.action_planner import ActionSequencePlanner
from ambiguous_bt_planner.behavior_tree import BehaviorTreeBuilder
from ambiguous_bt_planner.btgen_generator import BTGenStyleGenerator
from ambiguous_bt_planner.btgen_spec import BTGenerationSpec, default_one_shot
from ambiguous_bt_planner.instruction_parser import AmbiguousInstructionParser
from ambiguous_bt_planner.llm_generator import OpenAICompatibleBTGenerator
from ambiguous_bt_planner.models import PlanResult
from ambiguous_bt_planner.primitives import PrimitiveCatalog
from ambiguous_bt_planner.validator import BehaviorTreeValidator


class AmbiguousInstructionPlanner:
    """End-to-end planner: fuzzy instruction -> intent -> actions -> behavior tree."""

    def __init__(self) -> None:
        self.parser = AmbiguousInstructionParser()
        self.action_planner = ActionSequencePlanner()
        self.bt_builder = BehaviorTreeBuilder()
        self.catalog = PrimitiveCatalog()
        self.btgen_generator = BTGenStyleGenerator()
        self.validator = BehaviorTreeValidator(self.catalog)

    def plan(self, instruction: str, generator: str = "local", model: str = None) -> PlanResult:
        intent = self.parser.parse(instruction)
        actions = self.action_planner.build(intent)
        behavior_tree = self.bt_builder.build(intent, actions)
        one_shot = default_one_shot()
        spec = BTGenerationSpec(
            task_description=instruction,
            intent=intent,
            primitive_catalog=self.catalog,
            one_shot_task=one_shot["task"],
            one_shot_tree=one_shot["tree"],
        )
        behavior_tree_xml, validation, generation_meta = self._generate_xml(generator, model, spec, intent)
        notes = self._notes(intent)
        if generation_meta.get("fallback_reason"):
            notes.append(generation_meta["fallback_reason"])
        return PlanResult(
            intent=intent,
            action_sequence=actions,
            behavior_tree=behavior_tree,
            behavior_tree_xml=behavior_tree_xml,
            bt_generation_spec=spec.to_dict(),
            validation=validation.to_dict(),
            generation=generation_meta,
            notes=notes,
        )

    def _generate_xml(self, generator: str, model: str, spec: BTGenerationSpec, intent):
        generator = generator.lower()
        if generator not in {"local", "llm", "auto"}:
            raise ValueError("generator must be one of: local, llm, auto")

        if generator in {"llm", "auto"}:
            llm = OpenAICompatibleBTGenerator(model=model)
            if generator == "llm" or llm.available():
                llm_result = llm.generate(spec)
                if llm_result.used_llm and llm_result.validation.ok:
                    return llm_result.xml, llm_result.validation, {
                        "generator": "llm",
                        "model": llm.model,
                        "attempts": llm_result.attempts,
                        "used_llm": True,
                        "fallback_used": False,
                    }
                if generator == "llm":
                    return llm_result.xml, llm_result.validation, {
                        "generator": "llm",
                        "model": llm.model,
                        "attempts": llm_result.attempts,
                        "used_llm": llm_result.used_llm,
                        "fallback_used": False,
                        "fallback_reason": llm_result.fallback_reason or "LLM generation failed validation.",
                    }

        xml = self.btgen_generator.generate(intent)
        validation = self.validator.validate(xml)
        meta = {
            "generator": "local",
            "model": None,
            "attempts": 1,
            "used_llm": False,
            "fallback_used": generator == "auto",
        }
        if generator == "auto":
            meta["fallback_reason"] = "LLM not configured or invalid, used local BT generator fallback."
        return xml, validation, meta

    @staticmethod
    def _notes(intent) -> list:
        notes = []
        if intent.ambiguity_level != "low":
            notes.append("指令存在歧义，计划中包含候选切换、默认补全或用户澄清分支。")
        if intent.task_type == "search_target":
            notes.append("该任务适合未知环境搜索：优先验证已观测候选，失败后探索 frontier。")
        if intent.task_type == "patrol_area":
            notes.append("巡检任务会生成多目标访问路线，单点失败不终止总任务。")
        return notes
