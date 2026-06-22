from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List

from semantic_lio_fusion.navigation.llm_client import OpenAICompatibleChatClient, parse_json_response


VOCAB = {
    "meeting_room": ["会议室", "开会", "meeting room", "conference"],
    "office": ["办公室", "办公间", "office"],
    "cafe": ["咖啡", "茶水", "休息区", "cafe", "coffee"],
    "bathroom": ["卫生间", "洗手间", "bathroom", "toilet"],
    "printer": ["打印机", "printer"],
    "monitor": ["显示器", "屏幕", "monitor", "screen"],
    "chair": ["椅子", "座椅", "chair"],
    "cabinet": ["柜子", "cabinet"],
    "refrigerator": ["冰箱", "refrigerator", "fridge"],
    "coffee_maker": ["咖啡机", "coffee maker", "coffee_maker", "coffee machine"],
}

AREA_CATEGORIES = {"meeting_room", "office", "cafe", "bathroom"}


@dataclass(frozen=True)
class InstructionPlan:
    instruction: str
    task_type: str
    target_category: str
    ambiguity_level: str
    execution_mode: str
    behavior_tree_id: str
    task_plan: List[str] = field(default_factory=list)
    fallback_policy: str = "next_candidate_or_frontier"
    confidence: float = 0.0
    planner_backend: str = "keyword"
    planner_reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "instruction": self.instruction,
            "intent": {
                "task_type": self.task_type,
                "target_category": self.target_category,
                "ambiguity_level": self.ambiguity_level,
                "confidence": self.confidence,
            },
            "task_plan": list(self.task_plan),
            "behavior_tree_id": self.behavior_tree_id,
            "execution_mode": self.execution_mode,
            "fallback_policy": self.fallback_policy,
            "planner_backend": self.planner_backend,
            "planner_reason": self.planner_reason,
        }


def parse_instruction(instruction: str) -> InstructionPlan:
    text = (instruction or "").strip()
    lowered = text.lower()
    task_type = infer_task_type(lowered)
    matches = []
    target = ""
    confidence = 0.0
    for category, words in VOCAB.items():
        for word in words:
            if word.lower() in lowered:
                matches.append(category)
                break

    if matches:
        target = choose_target_for_task(task_type, matches)
        confidence = 0.85
    if not target:
        target = compact_default_target(lowered)
        confidence = 0.35 if target else 0.0
    ambiguity = "medium" if target and confidence >= 0.5 else "high"
    if task_type == "patrol_area":
        ambiguity = "low" if target else "medium"
    if not target:
        target = "frontier"

    return InstructionPlan(
        instruction=text,
        task_type=task_type,
        target_category=target,
        ambiguity_level=ambiguity,
        confidence=confidence,
        execution_mode="ros_move_base",
        behavior_tree_id=behavior_tree_for(task_type),
        task_plan=task_steps(task_type),
        planner_backend="keyword",
        planner_reason="关键词规则解析，仅作为LLM不可用时的降级",
    )


def parse_instruction_with_llm(instruction: str, client: OpenAICompatibleChatClient) -> InstructionPlan:
    text = (instruction or "").strip()
    if not text:
        return parse_instruction(text)
    if not client.available:
        return parse_instruction(text)
    fallback = parse_instruction(text)
    payload = {
        "instruction": text,
        "allowed_task_types": ["inspect_place", "find_nearest", "navigate_to_place", "patrol_area"],
        "allowed_execution_mode": "ros_move_base",
        "allowed_fallback_policy": "next_candidate_or_frontier",
        "known_categories": sorted(VOCAB.keys()),
        "required_output": {
            "task_type": "one allowed task type",
            "target_category": "semantic target category or concise object name",
            "ambiguity_level": "low/medium/high",
            "confidence": "0.0-1.0",
            "reason": "简体中文解释",
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "你是服务机器人未知环境探索导航的任务解析器。"
                "只把自然语言指令解析成受控任务字段，不输出坐标、速度或额外动作。"
                "必须只输出JSON对象，所有解释用简体中文。"
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        content, _ = client.chat(messages, max_tokens=256, temperature=0.0)
        data = parse_json_response(content)
        task_type = normalize_task_type(data.get("task_type"), fallback.task_type)
        target = normalize_target(data.get("target_category"), fallback.target_category)
        ambiguity = normalize_ambiguity(data.get("ambiguity_level"), fallback.ambiguity_level)
        confidence = clamp01(float(data.get("confidence", fallback.confidence)))
        return InstructionPlan(
            instruction=text,
            task_type=task_type,
            target_category=target,
            ambiguity_level=ambiguity,
            confidence=confidence,
            execution_mode="ros_move_base",
            behavior_tree_id=behavior_tree_for(task_type),
            task_plan=task_steps(task_type),
            fallback_policy="next_candidate_or_frontier",
            planner_backend="llm",
            planner_reason=str(data.get("reason", "LLM解析完成")),
        )
    except Exception as exc:
        return InstructionPlan(
            instruction=fallback.instruction,
            task_type=fallback.task_type,
            target_category=fallback.target_category,
            ambiguity_level=fallback.ambiguity_level,
            execution_mode=fallback.execution_mode,
            behavior_tree_id=fallback.behavior_tree_id,
            task_plan=fallback.task_plan,
            fallback_policy=fallback.fallback_policy,
            confidence=fallback.confidence,
            planner_backend="keyword_fallback",
            planner_reason="LLM解析失败，降级到关键词解析: %s" % exc,
        )


def choose_target_for_task(task_type: str, matches: List[str]) -> str:
    if not matches:
        return ""
    if task_type in {"inspect_place", "find_nearest", "navigate_to_place"}:
        for category in matches:
            if category not in AREA_CATEGORIES:
                return category
    return matches[0]


def infer_task_type(text: str) -> str:
    if any(token in text for token in ["巡检", "检查公共", "patrol", "inspect area"]):
        return "patrol_area"
    if any(token in text for token in ["看看", "检查", "确认", "inspect"]):
        return "inspect_place"
    if any(token in text for token in ["最近", "nearest"]):
        return "find_nearest"
    if any(token in text for token in ["去", "导航", "到", "navigate", "go to"]):
        return "navigate_to_place"
    if any(token in text for token in ["找", "搜索", "find", "search"]):
        return "inspect_place"
    return "inspect_place"


def compact_default_target(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" else " " for ch in text)
    tokens = [token for token in cleaned.split() if token]
    return tokens[-1].lower() if tokens else ""


def behavior_tree_for(task_type: str) -> str:
    if task_type == "patrol_area":
        return "patrol_area_with_recovery"
    if task_type == "find_nearest":
        return "find_nearest_then_verify"
    if task_type == "navigate_to_place":
        return "navigate_to_semantic_target"
    return "inspect_place_with_fallback"


def task_steps(task_type: str) -> List[str]:
    common = ["CheckMapReady", "CheckSceneGraphReady", "ParseInstruction", "ResolveTargetCandidates"]
    if task_type == "patrol_area":
        return common + ["BuildPatrolGoalSequence", "NavigateGoalSequence", "ReportResult"]
    if task_type == "navigate_to_place":
        return common + ["SelectBestCandidate", "NavigateToTarget", "ReportResult"]
    return common + [
        "SelectBestCandidate",
        "NavigateToTarget",
        "InspectTarget",
        "VerifyTarget",
        "FallbackToNextCandidateOrFrontier",
        "ReportResult",
    ]


def normalize_task_type(value: object, fallback: str) -> str:
    text = str(value or "").strip()
    if text in {"inspect_place", "find_nearest", "navigate_to_place", "patrol_area"}:
        return text
    return fallback


def normalize_target(value: object, fallback: str) -> str:
    text = str(value or "").strip()
    if not text:
        return fallback
    return text.replace(" ", "_").lower()


def normalize_ambiguity(value: object, fallback: str) -> str:
    text = str(value or "").strip().lower()
    if text in {"low", "medium", "high"}:
        return text
    return fallback


def clamp01(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)
