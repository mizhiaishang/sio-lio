from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple

from ambiguous_bt_planner.models import Intent


CATEGORY_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "person": ("人", "人员", "用户", "访客", "老人", "孩子", "目标人", "human", "person"),
    "chair": ("椅子", "座椅", "凳子", "chair", "seat"),
    "table": ("桌子", "桌面", "餐桌", "办公桌", "table", "desk"),
    "door": ("门", "门口", "入口", "出口", "door", "entrance", "exit"),
    "room": ("房间", "区域", "地方", "room", "area"),
    "office": ("办公室", "办公区", "office"),
    "meeting_room": ("会议室", "开会", "meeting room", "conference room"),
    "bathroom": ("卫生间", "厕所", "洗手间", "bathroom", "toilet", "restroom"),
    "cafe": ("咖啡", "茶水间", "休息区", "cafe", "coffee"),
    "printer": ("打印机", "复印机", "printer"),
    "fire": ("火", "火源", "着火点", "火点", "fire", "flame"),
    "fire_extinguisher": ("灭火器", "消防器材", "extinguisher", "fire extinguisher"),
    "water_leak": ("漏水", "积水", "水渍", "leak", "water leak"),
    "trash": ("垃圾", "杂物", "污渍", "trash", "garbage", "mess"),
    "unknown": ("目标", "东西", "物体", "object", "target"),
}

AREA_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "nearby": ("附近", "周围", "旁边", "就近", "最近", "nearby", "nearest"),
    "front": ("前面", "前方", "那边", "front", "ahead"),
    "left": ("左边", "左侧", "left"),
    "right": ("右边", "右侧", "right"),
    "public": ("公共", "public"),
    "private": ("私人", "private"),
    "unknown": ("未知", "没去过", "未探索", "unknown", "unexplored"),
}

INSPECTION_WORDS = ("看看", "检查", "确认", "观察", "scan", "inspect")
SEARCH_WORDS = ("找找", "搜索", "寻找", "搜寻", "找一下", "search", "find")
NAVIGATION_WORDS = ("去", "到", "靠近", "前往", "移动", "navigate", "go")
PATROL_WORDS = ("巡逻", "巡检", "检查一下", "全部", "一圈", "patrol")
COUNT_ALL_WORDS = ("全部", "所有", "每个", "all")
FIREFIGHTING_WORDS = ("灭火", "救火", "扑火", "着火", "起火", "firefighting", "put out fire")
GENERIC_TASK_WORDS = (
    "处理",
    "解决",
    "处置",
    "帮我",
    "准备",
    "整理",
    "清理",
    "修一下",
    "弄一下",
    "handle",
    "prepare",
    "clean",
    "fix",
)


class AmbiguousInstructionParser:
    """Rule baseline for Chinese/English fuzzy navigation instructions."""

    def parse(self, instruction: str) -> Intent:
        text = self._normalize(instruction)
        category, category_hits = self._match_category(text)
        area_scope, area_hits = self._match_area(text)
        task_type = self._infer_task_type(text, category, area_scope)
        if task_type == "firefighting":
            category = "fire"
            category_hits = max(category_hits, 1)
        target_count = self._infer_target_count(text, task_type)
        ordering = self._infer_ordering(text, area_scope)
        inspection_required = task_type in {"inspect_place", "search_target", "patrol_area", "firefighting"}

        missing_slots: List[str] = []
        if category == "unknown" and task_type not in {"patrol_area", "firefighting"}:
            missing_slots.append("target_category")
        if area_scope == "any" and any(word in text for word in ("那边", "那里", "那儿", "that way")):
            missing_slots.append("area_scope")

        ambiguity_level = self._ambiguity_level(category, task_type, missing_slots)
        confidence = self._confidence(category_hits, area_hits, missing_slots, task_type)

        return Intent(
            raw_instruction=instruction,
            task_type=task_type,
            target_category=category,
            area_scope=area_scope,
            ordering=ordering,
            target_count=target_count,
            inspection_required=inspection_required,
            ambiguity_level=ambiguity_level,
            confidence=confidence,
            missing_slots=missing_slots,
        )

    def _match_category(self, text: str) -> Tuple[str, int]:
        best_category = "unknown"
        best_hits = 0
        for category, words in CATEGORY_SYNONYMS.items():
            hits = sum(1 for word in words if word.lower() in text)
            if hits > best_hits:
                best_category = category
                best_hits = hits
        return best_category, best_hits

    def _match_area(self, text: str) -> Tuple[str, int]:
        best_area = "any"
        best_hits = 0
        for area, words in AREA_SYNONYMS.items():
            hits = sum(1 for word in words if word.lower() in text)
            if hits > best_hits:
                best_area = area
                best_hits = hits
        return best_area, best_hits

    def _infer_task_type(self, text: str, category: str, area_scope: str) -> str:
        if self._contains_any(text, FIREFIGHTING_WORDS):
            return "firefighting"
        if self._contains_any(text, GENERIC_TASK_WORDS):
            return "generic_task"
        if self._contains_any(text, PATROL_WORDS) and (category in {"room", "unknown"} or area_scope != "any"):
            return "patrol_area"
        if self._contains_any(text, SEARCH_WORDS):
            return "search_target"
        if self._contains_any(text, INSPECTION_WORDS):
            if category == "unknown" or area_scope == "unknown":
                return "search_target"
            return "inspect_place"
        if self._contains_any(text, NAVIGATION_WORDS):
            return "navigate_to_place"
        if category != "unknown":
            return "inspect_place"
        return "clarify_required"

    def _infer_target_count(self, text: str, task_type: str) -> int:
        if task_type == "patrol_area" or self._contains_any(text, COUNT_ALL_WORDS):
            return 0
        if "一下" in text:
            return 1
        match = re.search(r"(\d+|一|两|二|三|四|五)个?", text)
        if not match:
            return 1
        value = match.group(1)
        cn_numbers = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}
        if value in cn_numbers:
            return cn_numbers[value]
        return int(value)

    def _infer_ordering(self, text: str, area_scope: str) -> str:
        if area_scope == "nearby" or "最近" in text or "就近" in text:
            return "nearest"
        if area_scope in {"public", "private", "front", "left", "right", "unknown"}:
            return "%s_first" % area_scope
        return "best"

    def _ambiguity_level(self, category: str, task_type: str, missing_slots: Iterable[str]) -> str:
        missing = list(missing_slots)
        if task_type == "generic_task":
            return "medium" if missing else "low"
        if task_type == "clarify_required" or len(missing) >= 2:
            return "high"
        if missing or category == "unknown":
            return "medium"
        return "low"

    def _confidence(self, category_hits: int, area_hits: int, missing_slots: List[str], task_type: str) -> float:
        score = 0.35
        if task_type != "clarify_required":
            score += 0.25
        if category_hits:
            score += 0.25
        if area_hits:
            score += 0.10
        score -= 0.15 * len(missing_slots)
        return max(0.05, min(0.98, round(score, 2)))

    @staticmethod
    def _contains_any(text: str, words: Iterable[str]) -> bool:
        return any(word.lower() in text for word in words)

    @staticmethod
    def _normalize(instruction: str) -> str:
        return re.sub(r"\s+", " ", instruction.strip().lower())
