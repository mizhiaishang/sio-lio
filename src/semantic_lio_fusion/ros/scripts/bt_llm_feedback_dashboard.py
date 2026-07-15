#!/usr/bin/env python3
"""Portrait dashboard for BT planning and language-model feedback."""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
import tkinter as tk
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

from semantic_lio_fusion import rclpy_compat as ros
from std_msgs.msg import String


BG = "#0b0f14"
PANEL = "#121922"
PANEL_2 = "#0f151e"
BORDER = "#2c3746"
TEXT = "#f2f5f8"
MUTED = "#9ca8b5"
SECONDARY = "#c8d2de"
BLUE = "#35b6e8"
YELLOW = "#ffd966"
GREEN = "#4af574"
RED = "#ff6b6b"
PINK = "#ff5c93"


NODE_LABELS = {
    "WorldModelReady": "世界模型就绪",
    "CheckMapReady": "检查地图",
    "CheckSceneGraphReady": "检查语义图",
    "ParseInstruction": "解析指令",
    "RememberPose": "记录当前位置",
    "ReturnToPose": "返回记忆点",
    "QuerySemanticCandidates": "查询语义候选",
    "ResolveTargetCandidates": "解析目标候选",
    "HasSemanticCandidate": "存在语义候选",
    "ExtractFrontiers": "提取 frontier",
    "ScoreFrontiers": "评估 frontier",
    "SelectCandidate": "选择候选",
    "SelectBestCandidate": "选择最佳候选",
    "SelectFrontier": "选择探索边界",
    "ComputeViewGoal": "计算观察点",
    "MoveTo": "导航",
    "NavigateToTarget": "导航到目标",
    "NavigateToFrontier": "导航到边界",
    "ArrivedAtGoal": "确认到达",
    "InspectTarget": "观察目标",
    "TargetVerified": "目标确认",
    "VerifyTarget": "验证目标",
    "FallbackToNextCandidateOrFrontier": "失败恢复",
    "ExecuteTaskSkill": "执行任务技能",
    "SetTaskMemory": "写入任务记忆",
    "UpdateWorldModel": "更新世界模型",
    "ReportResult": "报告结果",
    "ReportFailure": "报告失败",
    "Sequence": "顺序节点",
    "Fallback": "回退节点",
    "RetryUntilSuccessful": "重试节点",
}


STAGE_LABELS = {
    "WAIT_FOR_MAP": "等待地图",
    "EXPLORE": "探索",
    "NAVIGATE_TO_FRONTIER": "导航到边界",
    "NAVIGATE_TO_OBJECT": "导航到目标",
    "VERIFY_TARGET": "验证目标",
    "NAVIGATION_FAILED": "导航失败",
    "VERIFY_FAILED": "验证失败",
    "SUCCESS": "成功",
    "SEARCH_EXHAUSTED": "搜索结束",
    "ERROR": "错误",
    "RUNNING": "运行中",
    "FAILURE": "失败",
    "INTERRUPT_TARGET_DETECTED": "目标检测中断",
}


def parse_json(text: Optional[str]) -> Dict[str, object]:
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def waiting_for_runtime_instruction(status: Dict[str, object]) -> bool:
    if not isinstance(status, dict) or not status:
        return True
    stage = str(status.get("stage") or "").strip().upper()
    execution = str(status.get("execution") or "").strip().lower()
    if stage == "WAIT_FOR_INSTRUCTION":
        return True
    if execution == "waiting_for_runtime_instruction":
        return True
    qqbot = status.get("qqbot_instruction")
    if isinstance(qqbot, dict) and qqbot.get("awaiting_runtime_instruction"):
        return True
    return False


def truncate(value: object, limit: int) -> str:
    text = str(value or "").replace("\n", " ").replace("\r", " ").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "..."


def wrap(value: object, limit: int, max_lines: int) -> List[str]:
    text = str(value or "").replace("\r", " ").strip()
    if not text:
        return []
    chunks: List[str] = []
    for raw_line in text.splitlines() or [text]:
        line = raw_line.strip()
        while line and len(chunks) < max_lines:
            if len(line) <= limit:
                chunks.append(line)
                break
            chunks.append(line[:limit])
            line = line[limit:].lstrip()
        if len(chunks) >= max_lines:
            break
    if len(chunks) == max_lines:
        chunks[-1] = truncate(chunks[-1], limit)
    return chunks


def compact_xml(value: object, limit: int = 420) -> str:
    text = str(value or "").replace("\n", " ").replace("\r", " ").strip()
    while "  " in text:
        text = text.replace("  ", " ")
    return truncate(text, limit)


def compact_age(stamp: float) -> str:
    if not stamp:
        return "等待"
    delta = max(0.0, time.monotonic() - stamp)
    if delta < 60:
        return "%.1fs" % delta
    return "%.1fm" % (delta / 60.0)


def label_node(name: object) -> str:
    text = str(name or "").strip()
    if not text:
        return "-"
    return NODE_LABELS.get(text, text)


def label_stage(name: object) -> str:
    text = str(name or "").strip()
    return STAGE_LABELS.get(text, text or "-")


def flatten_bt_xml(xml_text: object, limit: int = 28) -> List[Dict[str, object]]:
    xml = str(xml_text or "").strip()
    if not xml:
        return []
    try:
        root = ET.fromstring(xml)
    except Exception:
        return []
    nodes: List[Dict[str, object]] = []

    def visit(node, depth: int = 0) -> None:
        if len(nodes) >= limit:
            return
        tag = str(node.tag)
        if tag not in {"root", "BehaviorTree"}:
            attrs = dict(node.attrib)
            title = attrs.get("name") or attrs.get("ID") or tag
            nodes.append({"node": tag, "title": title, "attrs": attrs, "depth": depth})
        for child in list(node):
            visit(child, depth + (0 if tag in {"root", "BehaviorTree"} else 1))

    visit(root)
    return nodes


def task_plan_nodes(task: Dict[str, object]) -> List[Dict[str, object]]:
    rows = task.get("task_plan")
    if isinstance(rows, list) and rows:
        return [{"node": str(item), "title": str(item), "attrs": {}, "depth": 0} for item in rows]
    return flatten_bt_xml(task.get("behavior_tree_xml"))


TASK_NODE_LABELS = {
    "WorldModelReady": "确认地图、位姿和语义对象图在线",
    "QuerySemanticCandidates": "查询目标语义候选",
    "HasSemanticCandidate": "判断是否存在可靠语义候选",
    "RankCandidates": "按语义置信度、距离和失败历史排序候选",
    "SelectCandidate": "选择当前目标候选",
    "ComputeViewGoal": "计算安全观察点",
    "MoveTo": "调用 Nav2 执行导航",
    "ArrivedAtGoal": "由底层导航确认到达",
    "InspectTarget": "使用视觉模型检查目标是否出现",
    "TargetVerified": "世界模型最终确认任务完成",
    "ExtractFrontiers": "从实时栅格图提取未知区域边界",
    "ScoreFrontiers": "计算 frontier 信息增益、风险、代价和语义收益",
    "SelectFrontier": "模型/评分器选择下一处探索边界",
    "UpdateWorldModel": "等待栅格图和语义图写入新状态",
    "ReportResult": "报告任务成功",
    "ReportFailure": "报告候选和探索均失败",
    "RememberPose": "记录当前位姿",
    "ReturnToPose": "返回记忆位姿",
    "ExecuteTaskSkill": "执行任务级技能",
    "VerifyTaskDone": "验证任务级动作完成",
}


def concrete_task_step_rows(plan: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    branch_index = 0
    for item in flatten_bt_xml(plan.get("behavior_tree_xml"), limit=96):
        node = str(item.get("node") or "")
        if node in {"Sequence", "Fallback"}:
            branch_index += 1 if node == "Sequence" else 0
            continue
        if node == "RetryUntilSuccessful":
            continue
        attrs = item.get("attrs") if isinstance(item.get("attrs"), dict) else {}
        text = TASK_NODE_LABELS.get(node) or label_node(node)
        if node == "QuerySemanticCandidates" and attrs.get("category"):
            text = "查询“%s”的语义候选" % attrs.get("category")
        elif node == "InspectTarget" and attrs.get("target"):
            text = "视觉检查“%s”是否真的出现" % attrs.get("target")
        elif node == "MoveTo":
            goal = attrs.get("goal") or attrs.get("location") or "selected_goal"
            text = "导航到 %s" % ("目标观察点" if "view" in str(goal) else "被选中的frontier" if "frontier" in str(goal) else goal)
        if branch_index >= 2:
            text = "探索分支: " + text
        rows.append({"node": node, "text": text, "attrs": attrs})
    return rows


def step_status_for_node(node_name: str, trace: List[Dict[str, object]]) -> Tuple[str, str]:
    for item in reversed(trace):
        if str(item.get("node") or "") == node_name:
            return str(item.get("status") or ""), str(item.get("reason") or "")
    return "", ""


def active_step_index(step_rows: List[Dict[str, object]], active: str, trace: List[Dict[str, object]]) -> int:
    if active:
        for idx, row in enumerate(step_rows):
            if str(row.get("node") or "") == active:
                return idx
    for item in reversed(trace):
        node = str(item.get("node") or "")
        for idx, row in enumerate(step_rows):
            if str(row.get("node") or "") == node:
                return idx
    return 0


def current_task_sequence_feedback(execution: Dict[str, object], status: Dict[str, object]) -> List[str]:
    active = execution.get("active_node") or status.get("active_node") or ""
    trace = latest_trace(execution)
    lines: List[str] = []
    if active:
        lines.append("当前执行: %s" % label_node(active))
    if trace:
        last = trace[-1]
        reason = last.get("reason") or ""
        state = last.get("status") or last.get("stage") or "-"
        lines.append("底层反馈: %s / %s" % (label_stage(state), reason))
    completion = execution.get("task_completion") if isinstance(execution.get("task_completion"), dict) else {}
    if completion:
        lines.append(
            "世界模型确认: %s"
            % ("已完成" if completion.get("world_model_verified") else "继续验证")
        )
    return lines


def reasoner_from_execution(execution: Dict[str, object]) -> Dict[str, object]:
    blackboard = execution.get("blackboard") if isinstance(execution.get("blackboard"), dict) else {}
    selected_decision = blackboard.get("selected_decision") if isinstance(blackboard.get("selected_decision"), dict) else {}
    reasoner = selected_decision.get("reasoner") if isinstance(selected_decision.get("reasoner"), dict) else {}
    if reasoner:
        return reasoner
    return {}


def planner_feedback_lines(plan: Dict[str, object]) -> List[str]:
    lines: List[str] = []
    backend = plan.get("planner_backend") or plan.get("execution_mode") or "-"
    lines.append("规划模型: %s" % backend)
    if plan.get("instruction"):
        lines.append("用户指令: %s" % plan.get("instruction"))
    context = plan.get("runtime_context") if isinstance(plan.get("runtime_context"), dict) else {}
    if context:
        objects = context.get("semantic_objects") if isinstance(context.get("semantic_objects"), list) else []
        frontiers = context.get("frontiers") if isinstance(context.get("frontiers"), list) else []
        map_stats = context.get("map_stats") if isinstance(context.get("map_stats"), dict) else {}
        known = map_stats.get("known_ratio")
        if isinstance(known, (float, int)):
            lines.append("模型输入: 语义对象%d个, frontier%d个, 已知地图%.1f%%" % (len(objects), len(frontiers), float(known) * 100.0))
        else:
            lines.append("模型输入: 语义对象%d个, frontier%d个" % (len(objects), len(frontiers)))
    raw = str(plan.get("raw_response") or plan.get("behavior_tree_xml") or "").strip()
    if raw:
        lines.append("模型返回: 已生成BehaviorTree XML并转换为上方任务序列")
    fallback = str(plan.get("fallback_reason") or "").strip()
    if fallback:
        lines.append("回退说明: %s" % fallback)
    validation = plan.get("validation") if isinstance(plan.get("validation"), dict) else {}
    if validation:
        lines.append("校验状态: %s" % ("通过" if validation.get("ok") else "未通过"))
    return lines


def reasoner_feedback_rows(reasoner: Dict[str, object], decision: Dict[str, object], status: Dict[str, object]) -> List[str]:
    rows: List[str] = []
    core_decision = decision_core(decision)
    parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
    selected = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}
    request = reasoner.get("request_payload") if isinstance(reasoner.get("request_payload"), dict) else {}
    raw = str(reasoner.get("raw_response") or "").strip()
    candidate_frontiers = reasoner.get("candidate_frontiers") if isinstance(reasoner.get("candidate_frontiers"), list) else []
    object_candidates = reasoner.get("object_candidates") if isinstance(reasoner.get("object_candidates"), list) else []
    if reasoner:
        rows.append("模型: %s / %s" % (reasoner.get("model") or "-", reasoner.get("reasoner") or "-"))
        rows.append("回退: %s" % reasoner.get("used_fallback", False))
        if reasoner.get("error"):
            rows.append("模型异常: %s" % reasoner.get("error"))
    if request:
        rows.append(
            "输入候选: 目标物体%d个, frontier%d个"
            % (
                len(request.get("object_candidates", [])) if isinstance(request.get("object_candidates"), list) else 0,
                len(request.get("frontier_candidates", [])) if isinstance(request.get("frontier_candidates"), list) else 0,
            )
        )
    elif object_candidates or candidate_frontiers:
        rows.append("输入候选: 目标物体%d个, frontier%d个" % (len(object_candidates), len(candidate_frontiers)))
    if parsed:
        rows.append("模型选择: %s / %s" % (parsed.get("target_type") or parsed.get("目标类型") or "-", parsed.get("target_id") or parsed.get("候选编号") or "-"))
        for key in ("reason", "semantic_reason", "map_reason", "memory_reason", "原因", "语义依据", "地图依据", "避重依据"):
            if parsed.get(key):
                rows.append("%s: %s" % (key, parsed.get(key)))
    elif raw:
        rows.append("原始返回: %s" % compact_xml(raw, 520))
    elif core_decision.get("reason") or decision.get("reason") or status.get("reason"):
        rows.append("决策原因: %s" % (core_decision.get("reason") or decision.get("reason") or status.get("reason")))
    if selected:
        rows.append(
            "选中打分: score=%.2f info=%.1f cost=%.1f risk=%.2f sem=%.2f"
            % (
                float(selected.get("score") or 0.0),
                float(selected.get("information_gain") or 0.0),
                float(selected.get("travel_cost") or 0.0),
                float(selected.get("risk_score") or 0.0),
                float(selected.get("semantic_score") or 0.0),
            )
        )
        if selected.get("score_reason"):
            rows.append("评分依据: %s" % selected.get("score_reason"))
        elif selected.get("semantic_score_reason"):
            rows.append("语义依据: %s" % selected.get("semantic_score_reason"))
    if candidate_frontiers:
        top = sorted(
            [item for item in candidate_frontiers if isinstance(item, dict)],
            key=lambda item: float(item.get("score") or -1e9),
            reverse=True,
        )[:3]
        if top:
            rows.append(
                "候选排序: "
                + " | ".join(
                    "%s %.1f" % (item.get("id", "-"), float(item.get("score") or 0.0))
                    for item in top
                )
            )
            best = top[0]
            rows.append(
                "选择条件: score=info-cost-risk-重复惩罚+语义收益；当前最高为%s"
                % best.get("id", "-")
            )
    if not rows:
        rows.append(decision.get("reason") or status.get("reason") or "等待模型反馈")
    return rows


def completion_summary(decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> List[str]:
    task_completion = execution.get("task_completion") if isinstance(execution.get("task_completion"), dict) else {}
    if not task_completion and isinstance(status.get("task_completion"), dict):
        task_completion = status.get("task_completion")
    lines = []
    done = bool(decision.get("done", status.get("done", False)))
    stage = decision.get("stage") or status.get("stage") or "-"
    lines.append("任务状态: %s / %s" % ("已结束" if done else "运行中", label_stage(stage)))
    if task_completion:
        lines.append("世界模型最终确认: %s" % ("是" if task_completion.get("world_model_verified") else "等待确认"))
        reason = task_completion.get("completion_reason")
        if reason:
            lines.append("完成依据: %s" % reason)
    elif not done:
        lines.append("世界模型最终确认: 等待确认")
        lines.append("完成依据: 目标尚未被视觉/语义地图确认，继续执行导航或探索")
    verification = decision.get("verification") if isinstance(decision.get("verification"), dict) else {}
    if verification:
        lines.append(
            "视觉验证: %s  置信度 %.2f"
            % ("发现目标" if verification.get("found") else "未发现目标", float(verification.get("confidence") or 0.0))
        )
        if verification.get("reason"):
            lines.append("验证原因: %s" % verification.get("reason"))
    return lines


def plan_payload(task_plan: Dict[str, object], decision: Dict[str, object]) -> Dict[str, object]:
    embedded = decision.get("task_plan") if isinstance(decision.get("task_plan"), dict) else {}
    return task_plan or embedded


def execution_payload(decision: Dict[str, object], status: Dict[str, object]) -> Dict[str, object]:
    task_execution = decision.get("task_execution")
    if isinstance(task_execution, dict):
        return task_execution
    task_execution = status.get("task_execution")
    if isinstance(task_execution, dict):
        return task_execution
    compact = {
        "active_node": status.get("active_node"),
        "behavior_tree_id": status.get("behavior_tree_id"),
        "failure_counts": status.get("failure_counts"),
    }
    return {k: v for k, v in compact.items() if v is not None}


def completed_set(execution: Dict[str, object]) -> set:
    completed = execution.get("completed_nodes")
    if isinstance(completed, list):
        return {str(item) for item in completed}
    return set()


def latest_trace(execution: Dict[str, object]) -> List[Dict[str, object]]:
    trace = execution.get("node_trace_tail")
    if not isinstance(trace, list):
        return []
    return [item for item in trace[-8:] if isinstance(item, dict)]


def reasoner_from_payload(payload: Dict[str, object]) -> Dict[str, object]:
    decision = payload.get("decision") if isinstance(payload.get("decision"), dict) else {}
    reasoner = decision.get("reasoner") if isinstance(decision.get("reasoner"), dict) else {}
    if reasoner:
        return reasoner
    reasoner = payload.get("reasoner") if isinstance(payload.get("reasoner"), dict) else {}
    if reasoner:
        return reasoner
    blackboard = payload.get("blackboard") if isinstance(payload.get("blackboard"), dict) else {}
    selected_decision = blackboard.get("selected_decision") if isinstance(blackboard.get("selected_decision"), dict) else {}
    reasoner = selected_decision.get("reasoner") if isinstance(selected_decision.get("reasoner"), dict) else {}
    return reasoner


def decision_core(payload: Dict[str, object]) -> Dict[str, object]:
    if isinstance(payload.get("decision"), dict):
        return payload.get("decision") or {}
    return payload if isinstance(payload, dict) else {}


def selected_decision_from_execution(execution: Dict[str, object]) -> Dict[str, object]:
    blackboard = execution.get("blackboard") if isinstance(execution.get("blackboard"), dict) else {}
    selected = blackboard.get("selected_decision") if isinstance(blackboard.get("selected_decision"), dict) else {}
    return selected


def blackboard_from_execution(execution: Dict[str, object]) -> Dict[str, object]:
    return execution.get("blackboard") if isinstance(execution.get("blackboard"), dict) else {}


def latest_world_feedback(execution: Dict[str, object]) -> Dict[str, object]:
    for item in reversed(latest_trace(execution)):
        feedback = item.get("world_feedback")
        if isinstance(feedback, dict):
            return feedback
    return {}


def pose_from_payloads(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> Dict[str, object]:
    feedback = latest_world_feedback(execution)
    pose = feedback.get("pose") if isinstance(feedback.get("pose"), dict) else {}
    if pose:
        return pose
    reasoner = selected_reasoner(plan, decision, status, execution)
    request = reasoner.get("request_payload") if isinstance(reasoner.get("request_payload"), dict) else {}
    pose = request.get("robot_pose") if isinstance(request.get("robot_pose"), dict) else {}
    if pose:
        return pose
    context = plan.get("runtime_context") if isinstance(plan.get("runtime_context"), dict) else {}
    pose = context.get("pose") if isinstance(context.get("pose"), dict) else {}
    return pose if isinstance(pose, dict) else {}


def format_pose_a(pose: Dict[str, object]) -> str:
    if not pose:
        return "A = 等待位姿"
    return "A = (%.2f, %.2f), yaw = %.2f" % (
        float(pose.get("x") or 0.0),
        float(pose.get("y") or 0.0),
        float(pose.get("yaw") or 0.0),
    )


def display_target_name(target: object) -> str:
    text = str(target or "-").strip()
    mapping = {
        "refrigerator": "冰箱 / refrigerator",
        "fridge": "冰箱 / fridge",
        "printer": "打印机 / printer",
        "coffee_maker": "咖啡机 / coffee_maker",
        "monitor": "显示器 / monitor",
        "chair": "椅子 / chair",
    }
    return mapping.get(text, text or "-")


def display_target_type(target_type: object) -> str:
    text = str(target_type or "-").strip()
    mapping = {
        "frontier": "探索边界",
        "object": "语义对象",
        "bbox": "视觉检测目标",
        "detection": "视觉检测目标",
        "目标物体": "语义对象",
        "探索边界": "探索边界",
    }
    return mapping.get(text, text or "-")


def format_ratio(value: object) -> str:
    if isinstance(value, (float, int)):
        return "%.1f%%" % (float(value) * 100.0)
    return "-"


def normalize_display_text(text: object) -> str:
    value = str(text or "").strip()
    replacements = {
        "frontier": "探索边界",
        "RGB": "视觉图像",
        "ConceptGraph": "语义图谱",
        "HasSemanticCandidate": "语义候选判断",
        "FAILURE": "条件不成立",
        "SUCCESS": "条件成立",
        "nav2": "Nav2导航控制器",
        "bbox": "目标检测框",
    }
    for src, dst in replacements.items():
        value = value.replace(src, dst)
    return value


def semantic_candidate_count(execution: Dict[str, object], status: Dict[str, object], decision: Dict[str, object]) -> Optional[int]:
    blackboard = blackboard_from_execution(execution)
    value = blackboard.get("semantic_candidates_count")
    if isinstance(value, (int, float)):
        return int(value)
    feedback = latest_world_feedback(execution)
    value = feedback.get("candidate_count")
    if isinstance(value, (int, float)):
        return int(value)
    for payload in (decision, status):
        reasoner = reasoner_from_payload(payload)
        request = reasoner.get("request_payload") if isinstance(reasoner.get("request_payload"), dict) else {}
        objects = request.get("object_candidates") if isinstance(request.get("object_candidates"), list) else None
        if objects is not None:
            return len(objects)
    return None


def target_has_semantic_candidate(execution: Dict[str, object], status: Dict[str, object], decision: Dict[str, object]) -> Optional[bool]:
    count = semantic_candidate_count(execution, status, decision)
    if count is not None:
        return count > 0
    trace = latest_trace(execution)
    for item in reversed(trace):
        if item.get("node") == "HasSemanticCandidate":
            state = str(item.get("status") or "")
            if state == "SUCCESS":
                return True
            if state == "FAILURE":
                return False
    return None


def selected_target_summary(decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> Tuple[str, str]:
    d = decision_core(decision)
    selected = selected_decision_from_execution(execution)
    return (
        str(d.get("target_type") or selected.get("target_type") or status.get("target_type") or "-"),
        str(d.get("target_id") or selected.get("target_id") or status.get("target_id") or "-"),
    )


def trace_reason(node_name: str, execution: Dict[str, object]) -> str:
    for item in reversed(latest_trace(execution)):
        if item.get("node") == node_name and item.get("reason"):
            return str(item.get("reason"))
    return ""


def actual_branch_text(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> str:
    has_candidate = target_has_semantic_candidate(execution, status, decision)
    target_type, target_id = selected_target_summary(decision, status, execution)
    if decision.get("awaiting_decision") or status.get("awaiting_decision"):
        return "目标检测已触发中断，等待顶层模型复核"
    if has_candidate is True or target_type == "object":
        return "语义候选验证分支"
    if has_candidate is False or target_type == "frontier":
        return "未知区域探索分支"
    if target_id != "-":
        return "候选执行中：%s / %s" % (display_target_type(target_type), target_id)
    return "等待世界模型输出候选"


def world_stats_from_plan_status(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> Dict[str, object]:
    context = plan.get("runtime_context") if isinstance(plan.get("runtime_context"), dict) else {}
    map_stats = context.get("map_stats") if isinstance(context.get("map_stats"), dict) else {}
    objects = context.get("semantic_objects") if isinstance(context.get("semantic_objects"), list) else []
    frontiers = context.get("frontiers") if isinstance(context.get("frontiers"), list) else []
    blackboard = blackboard_from_execution(execution)
    selected_frontier = blackboard.get("selected_frontier") if isinstance(blackboard.get("selected_frontier"), dict) else {}
    if not frontiers:
        reasoner = reasoner_from_payload(decision) or reasoner_from_payload(status)
        request = reasoner.get("request_payload") if isinstance(reasoner.get("request_payload"), dict) else {}
        frontiers = request.get("frontier_candidates") if isinstance(request.get("frontier_candidates"), list) else []
    if selected_frontier and selected_frontier not in frontiers:
        frontiers = [selected_frontier] + list(frontiers)
    return {
        "pose": pose_from_payloads(plan, decision, status, execution),
        "map_stats": map_stats,
        "semantic_objects": objects,
        "frontiers": frontiers,
        "selected_frontier": selected_frontier,
        "current_target": blackboard.get("current_target") or target_from_plan(plan),
        "semantic_candidates_count": semantic_candidate_count(execution, status, decision),
        "frontiers_count": blackboard.get("frontiers_count") or len(frontiers),
        "navigation": blackboard.get("navigation") if isinstance(blackboard.get("navigation"), dict) else {},
    }


def target_from_plan(plan: Dict[str, object]) -> str:
    intent = plan.get("intent") if isinstance(plan.get("intent"), dict) else {}
    if intent.get("target_category"):
        return str(intent.get("target_category"))
    for item in flatten_bt_xml(plan.get("behavior_tree_xml"), limit=64):
        attrs = item.get("attrs") if isinstance(item.get("attrs"), dict) else {}
        if item.get("node") == "QuerySemanticCandidates" and attrs.get("category"):
            return str(attrs.get("category"))
        if item.get("node") == "InspectTarget" and attrs.get("target"):
            return str(attrs.get("target"))
    instruction = str(plan.get("instruction") or "")
    if "冰箱" in instruction:
        return "refrigerator"
    return instruction or "-"


def selected_reasoner(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> Dict[str, object]:
    return reasoner_from_payload(decision) or reasoner_from_execution(execution) or reasoner_from_payload(status)


def current_situation_lines(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> List[str]:
    stats = world_stats_from_plan_status(plan, decision, status, execution)
    pose = stats.get("pose") if isinstance(stats.get("pose"), dict) else {}
    map_stats = stats.get("map_stats") if isinstance(stats.get("map_stats"), dict) else {}
    known = map_stats.get("known_ratio")
    objects = stats.get("semantic_objects") if isinstance(stats.get("semantic_objects"), list) else []
    frontiers_count = stats.get("frontiers_count") or 0
    target = stats.get("current_target") or "-"
    semantic_count = stats.get("semantic_candidates_count")
    has_candidate = target_has_semantic_candidate(execution, status, decision)
    target_type, target_id = selected_target_summary(decision, status, execution)
    awaiting_decision = bool(decision.get("awaiting_decision") or status.get("awaiting_decision"))
    if awaiting_decision and str(target_id).startswith("bbox_detected_"):
        target_type = "bbox"
    lines = [
        "机器人位姿：%s" % format_pose_a(pose),
        "检索目标：%s" % display_target_name(target),
        "语义候选：%s" % ("%d 个" % semantic_count if semantic_count is not None else "待更新"),
    ]
    if has_candidate is True:
        lines.append("语义判定：已发现可验证目标节点")
    elif has_candidate is False:
        lines.append("语义判定：语义图谱中暂无目标节点")
    else:
        lines.append("语义判定：等待候选查询结果")
    lines.append("执行分支：%s" % actual_branch_text(plan, decision, status, execution))
    if isinstance(known, (float, int)):
        lines.append("地图状态：已知区域 %s，未知栅格 %s" % (format_ratio(known), map_stats.get("unknown", "-")))
        lines.append("探索候选：%s 个未知边界" % frontiers_count)
    else:
        lines.append("地图状态：等待实时栅格统计")
        lines.append("探索候选：%s 个未知边界" % frontiers_count)
    if target_type != "-" and target_id != "-":
        lines.append("当前选择：%s / %s" % (display_target_type(target_type), target_id))
    elif objects:
        lines.append("语义图规模：已建对象 %d 个" % len(objects))
    nav = stats.get("navigation") if isinstance(stats.get("navigation"), dict) else {}
    if nav:
        goal = nav.get("goal") if isinstance(nav.get("goal"), dict) else {}
        if goal:
            lines.append("导航目标：%.2f, %.2f（%s）" % (float(goal.get("x") or 0.0), float(goal.get("y") or 0.0), label_stage(nav.get("status", "-"))))
        else:
            lines.append("导航状态：%s / %s" % (label_stage(nav.get("status", "-")), label_stage(nav.get("result", "-"))))
    interrupt = decision.get("interrupt") if isinstance(decision.get("interrupt"), dict) else status.get("interrupt")
    if isinstance(interrupt, dict):
        det = interrupt.get("detection") if isinstance(interrupt.get("detection"), dict) else {}
        lines.append("中断状态：%s conf=%.2f，等待顶层复核" % (det.get("label") or interrupt.get("target") or "target", float(interrupt.get("confidence") or 0.0)))
    return lines


def what_to_do_lines(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> List[str]:
    target = target_from_plan(plan)
    target_type, target_id = selected_target_summary(decision, status, execution)
    semantic_count = semantic_candidate_count(execution, status, decision)
    query_reason = trace_reason("QuerySemanticCandidates", execution)
    has_reason = trace_reason("HasSemanticCandidate", execution)
    if decision.get("awaiting_decision") or status.get("awaiting_decision"):
        return [
            "任务状态：目标检测触发中断",
            "控制动作：暂停探索与导航执行",
            "决策需求：提交视觉证据并等待顶层复核",
        ]
    lines = ["任务目标：定位并确认 %s" % display_target_name(target)]
    if query_reason:
        lines.append("查询反馈：%s" % normalize_display_text(query_reason.replace("found", "候选数").replace("semantic candidates for", "目标类别")))
    elif semantic_count is not None:
        lines.append("查询反馈：当前语义候选数 = %d" % semantic_count)
    if has_reason:
        lines.append("条件结果：%s" % normalize_display_text(has_reason.replace("no semantic candidate", "目标候选不存在").replace("semantic candidate exists", "目标候选存在")))
    if target_type == "object":
        lines.append("执行策略：导航至候选 %s 的观察位姿" % target_id)
        lines.append("验证方式：RGB 检测与语义图一致性确认")
    elif target_type == "frontier":
        lines.append("执行策略：探索 %s 扩展可见区域" % target_id)
        lines.append("预期收益：获得新栅格与新语义观测")
    else:
        lines.append("执行策略：等待候选目标或探索边界")
    lines.append("完成条件：视觉检测与世界模型同时确认")
    return lines


def decomposition_reason_lines(plan: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> List[str]:
    target = target_from_plan(plan)
    trace = latest_trace(execution)
    has_candidate_failure = any(item.get("node") == "HasSemanticCandidate" and item.get("status") == "FAILURE" for item in trace)
    has_candidate_success = any(item.get("node") == "HasSemanticCandidate" and item.get("status") == "SUCCESS" for item in trace)
    reasoner = selected_reasoner(plan, decision, status, execution)
    scenegraph = reasoner.get("conceptgraph_scenegraph_planner") if isinstance(reasoner.get("conceptgraph_scenegraph_planner"), dict) else {}
    semantic_count = semantic_candidate_count(execution, status, decision)
    target_type, target_id = selected_target_summary(decision, status, execution)
    awaiting_decision = bool(decision.get("awaiting_decision") or status.get("awaiting_decision"))
    lines = ["指令解析：模糊需求被归一化为目标类别 %s。" % display_target_name(target)]
    if awaiting_decision:
        lines.append("世界模型结论：视觉检测已命中目标，需要顶层模型复核任务是否完成。")
        lines.append("规划链路：冻结导航 -> 汇总检测证据 -> 语义图谱复核 -> 输出下一步决策。")
    elif has_candidate_success:
        lines.append("世界模型结论：目标候选数为 %s，进入候选验证链路。" % (semantic_count if semantic_count is not None else "若干"))
        lines.append("规划链路：候选排序 -> 观察位姿 -> 导航 -> 视觉验证 -> 任务确认。")
    elif has_candidate_failure or semantic_count == 0:
        lines.append("世界模型结论：目标候选数为 0，直接目标导航不可用。")
        lines.append("规划链路：边界提取 -> 综合评分 -> 边界选择 -> 导航探索 -> 地图更新。")
    else:
        lines.append("世界模型结论：候选查询尚未稳定，保留目标验证与探索两类分支。")
    if target_type == "frontier" and target_id != "-":
        lines.append("选择依据：%s 具有更高地图信息增益，可触发新的视觉与语义观测。" % target_id)
    elif awaiting_decision and target_id != "-":
        lines.append("选择依据：%s 来自当前视觉检测结果，需与语义图谱进行一致性确认。" % target_id)
    elif target_type == "object" and target_id != "-":
        lines.append("选择依据：%s 是语义图中当前最可信目标候选。" % target_id)
    if has_candidate_failure:
        lines.append("分支条件：语义候选判断不成立，系统切换至探索分支。")
    explanation = scenegraph.get("explanation") or scenegraph.get("scenegraph_note") or reasoner.get("scenegraph_note")
    if explanation:
        lines.append("场景图反馈：%s" % truncate(normalize_display_text(explanation), 120))
    return lines


def how_to_do_lines(plan: Dict[str, object], execution: Dict[str, object], status: Dict[str, object]) -> List[str]:
    target = target_from_plan(plan)
    trace = latest_trace(execution)
    has_candidate = None
    for item in reversed(trace):
        if item.get("node") == "HasSemanticCandidate":
            if item.get("status") == "SUCCESS":
                has_candidate = True
            elif item.get("status") == "FAILURE":
                has_candidate = False
            break
    if has_candidate is None:
        count = semantic_candidate_count(execution, status, {})
        if count is not None:
            has_candidate = count > 0
    target_type, _target_id = selected_target_summary({}, status, execution)
    if target_type == "frontier":
        has_candidate = False
    elif target_type == "object":
        has_candidate = True
    if has_candidate is True:
        rows = [
            {"node": "QuerySemanticCandidates", "text": "语义检索：查询目标候选"},
            {"node": "RankCandidates", "text": "候选排序：置信度 / 距离 / 历史失败"},
            {"node": "SelectCandidate", "text": "目标选择：确定当前候选"},
            {"node": "ComputeViewGoal", "text": "视点生成：计算安全观察位姿"},
            {"node": "MoveTo", "text": "导航执行：前往观察位姿"},
            {"node": "InspectTarget", "text": "目标验证：视觉检测与语义复核"},
            {"node": "TargetVerified", "text": "完成确认：世界模型写入结果"},
        ]
    elif has_candidate is False:
        rows = [
            {"node": "QuerySemanticCandidates", "text": "语义检索：查询目标候选"},
            {"node": "HasSemanticCandidate", "text": "条件判断：目标候选数为0"},
            {"node": "ExtractFrontiers", "text": "边界提取：生成未知区域探索边界"},
            {"node": "ScoreFrontiers", "text": "边界评分：信息增益 / 代价 / 风险 / 语义收益"},
            {"node": "SelectFrontier", "text": "边界选择：确定当前探索目标"},
            {"node": "MoveTo", "text": "导航执行：沿规划轨迹前往探索边界"},
            {"node": "UpdateWorldModel", "text": "状态更新：刷新栅格图与语义图谱"},
        ]
    else:
        rows = concrete_task_step_rows(plan)
        if not rows:
            rows = [
                {"node": "QuerySemanticCandidates", "text": "查询目标语义候选"},
                {"node": "SelectFrontier", "text": "没有候选时选择探索边界"},
                {"node": "MoveTo", "text": "调用导航控制器执行移动"},
                {"node": "UpdateWorldModel", "text": "持续更新栅格图和语义图"},
            ]
    active = str(execution.get("active_node") or status.get("active_node") or "")
    active_index = active_step_index(rows, active, trace)
    lines = []
    for idx, row in enumerate(rows[:10]):
        node = str(row.get("node") or "")
        prefix = "[执行中]" if idx == active_index or node == active else "[已完成]" if idx < active_index or node in completed_set(execution) else "[待执行]"
        lines.append("%s %02d  %s" % (prefix, idx + 1, row.get("text") or label_node(node)))
    return lines


def frontier_choice_lines(reasoner: Dict[str, object], decision: Dict[str, object], status: Dict[str, object], execution: Dict[str, object]) -> List[str]:
    d = decision_core(decision)
    selected_decision = selected_decision_from_execution(execution)
    reasoner = reasoner or selected_reasoner({}, decision, status, execution)
    parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
    selected = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}
    if not selected and isinstance(selected_decision.get("reasoner"), dict):
        selected = selected_decision.get("reasoner", {}).get("selected_candidate") if isinstance(selected_decision.get("reasoner", {}).get("selected_candidate"), dict) else {}
    target_id = d.get("target_id") or selected_decision.get("target_id") or selected.get("id") or status.get("target_id") or "-"
    reason = parsed.get("reason") or parsed.get("原因") or d.get("reason") or selected_decision.get("reason") or status.get("reason") or "等待模型选择原因"
    lines = ["选择结果: %s / %s" % (d.get("target_type") or selected_decision.get("target_type") or status.get("target_type") or "-", target_id)]
    if parsed.get("semantic_reason"):
        lines.append("语义原因: %s" % parsed.get("semantic_reason"))
    if parsed.get("map_reason"):
        lines.append("地图原因: %s" % parsed.get("map_reason"))
    if parsed.get("memory_reason"):
        lines.append("避重原因: %s" % parsed.get("memory_reason"))
    if len(lines) == 1:
        lines.append("模型原因: %s" % reason)
    if selected:
        lines.append(
            "打分: score=%.2f info=%.1f cost=%.2f risk=%.2f semantic=%.2f"
            % (
                float(selected.get("score") or 0.0),
                float(selected.get("information_gain") or 0.0),
                float(selected.get("travel_cost") or 0.0),
                float(selected.get("risk_score") or 0.0),
                float(selected.get("semantic_score") or 0.0),
            )
        )
    rows = reasoner.get("candidate_frontiers") if isinstance(reasoner.get("candidate_frontiers"), list) else []
    top = sorted([item for item in rows if isinstance(item, dict)], key=lambda item: float(item.get("score") or -1e9), reverse=True)[:4]
    if top:
        lines.append("候选对比: " + " | ".join("%s %.1f" % (item.get("id", "-"), float(item.get("score") or 0.0)) for item in top))
    return lines


class SharedState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.task_plan_raw = ""
        self.task_plan_time = 0.0
        self.search_decision_raw = ""
        self.search_decision_time = 0.0
        self.search_status_raw = ""
        self.search_status_time = 0.0

    def set_task_plan(self, msg: String) -> None:
        with self.lock:
            self.task_plan_raw = msg.data
            self.task_plan_time = time.monotonic()

    def set_search_decision(self, msg: String) -> None:
        with self.lock:
            self.search_decision_raw = msg.data
            self.search_decision_time = time.monotonic()

    def set_search_status(self, msg: String) -> None:
        with self.lock:
            self.search_status_raw = msg.data
            self.search_status_time = time.monotonic()

    def snapshot(self) -> Tuple[str, float, str, float, str, float]:
        with self.lock:
            return (
                self.task_plan_raw,
                self.task_plan_time,
                self.search_decision_raw,
                self.search_decision_time,
                self.search_status_raw,
                self.search_status_time,
            )


class BTLLMFeedbackDashboard:
    def __init__(self, state: SharedState) -> None:
        self.state = state
        self.root = tk.Tk()
        self.root.title("BT Planner / LLM Feedback")
        default_geometry = "%dx%d+0+0" % (self.root.winfo_screenwidth(), self.root.winfo_screenheight())
        self.root.geometry(os.environ.get("BT_LLM_DASHBOARD_GEOMETRY", default_geometry))
        self.root.configure(bg=BG)
        if os.environ.get("BT_LLM_DASHBOARD_BORDERLESS", "true").lower() not in {"0", "false", "no"}:
            self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.font_title = ("Sans", 22, "bold")
        self.font_h2 = ("Sans", 16, "bold")
        self.font_text = ("Sans", 13)
        self.font_small = ("Sans", 11)
        self.font_card = ("Sans", 13)
        self.font_card_title = ("Sans", 14, "bold")
        self.font_card_key = ("Sans", 13, "bold")
        self.root.after(100, self.refresh)

    def run(self) -> None:
        self.root.mainloop()

    def refresh(self) -> None:
        try:
            ros.spin_once(timeout_sec=0.0)
            self.draw()
        except Exception:
            traceback.print_exc()
        self.root.after(250, self.refresh)

    def draw(self) -> None:
        task_raw, task_time, decision_raw, decision_time, status_raw, status_time = self.state.snapshot()
        task = parse_json(task_raw)
        decision = parse_json(decision_raw)
        status = parse_json(status_raw)
        standby = waiting_for_runtime_instruction(status)
        if standby:
            task = {}
            decision = {}
        plan = plan_payload(task, decision)
        if standby:
            plan = {}
        execution = execution_payload(decision, status)
        reasoner = {}
        if not standby:
            reasoner = reasoner_from_payload(decision) or reasoner_from_execution(execution) or reasoner_from_payload(status)

        width = max(480, self.canvas.winfo_width(), self.root.winfo_width())
        height = max(760, self.canvas.winfo_height(), self.root.winfo_height())
        self.canvas.delete("all")
        self.canvas.create_rectangle(0, 0, width, height, fill=BG, outline="")

        margin = 18
        gap = 16
        header_h = 80
        logic_h = int((height - margin * 2 - header_h - gap) * 0.61)
        feedback_h = height - margin * 2 - header_h - gap - logic_h

        self.draw_header(margin, margin, width - margin * 2, header_h, plan, execution, decision, status, task_time, decision_time, status_time)
        self.draw_task_logic_panel(margin, margin + header_h, width - margin * 2, logic_h, plan, execution, decision, status)
        self.draw_llm_panel(margin, margin + header_h + logic_h + gap, width - margin * 2, feedback_h, plan, decision, status, reasoner)

    def draw_header(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        plan: Dict[str, object],
        execution: Dict[str, object],
        decision: Dict[str, object],
        status: Dict[str, object],
        task_time: float,
        decision_time: float,
        status_time: float,
    ) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill="#101720", outline=BORDER, width=1)
        blackboard = execution.get("blackboard") if isinstance(execution.get("blackboard"), dict) else {}
        instruction = plan.get("instruction") or blackboard.get("instruction") or ""
        if waiting_for_runtime_instruction(status) or not instruction:
            instruction = "等待任务指令"
        self.canvas.create_text(x + 18, y + 12, anchor="nw", text="任务逻辑 / 语言模型反馈", fill=TEXT, font=self.font_title)
        self.canvas.create_text(
            x + 18,
            y + 50,
            anchor="nw",
            text=truncate("当前任务: %s" % instruction, max(24, w // 9)),
            fill=YELLOW if instruction != "等待任务指令" else MUTED,
            font=self.font_text,
        )
        stage = decision.get("stage") or status.get("stage") or "-"
        active = execution.get("active_node") or status.get("active_node") or "-"
        right = "阶段 %s   当前节点 %s   规划 %s / 决策 %s / 状态 %s" % (
            label_stage(stage),
            label_node(active),
            compact_age(task_time),
            compact_age(decision_time),
            compact_age(status_time),
        )
        self.canvas.create_text(x + w - 18, y + 52, anchor="ne", text=truncate(right, max(30, w // 10)), fill=MUTED, font=self.font_small)

    def draw_bt_panel(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        plan: Dict[str, object],
        execution: Dict[str, object],
        decision: Dict[str, object],
        status: Dict[str, object],
    ) -> None:
        self.draw_panel_shell(x, y, w, h, "行为树节点规划")
        content_x = x + 18
        content_y = y + 58
        content_w = w - 36
        tree_id = execution.get("behavior_tree_id") or plan.get("behavior_tree_id") or "-"
        backend = plan.get("planner_backend") or plan.get("execution_mode") or "-"
        validation = plan.get("validation") if isinstance(plan.get("validation"), dict) else {}
        ok = validation.get("ok", "") if validation else ""
        meta = "BT=%s   后端=%s   校验=%s" % (tree_id, backend, ok if ok != "" else "-")
        self.canvas.create_text(content_x, content_y, anchor="nw", text=truncate(meta, max(30, content_w // 8)), fill=MUTED, font=self.font_small)

        nodes = task_plan_nodes(plan)
        if not nodes:
            nodes = [{"node": item, "title": item, "attrs": {}, "depth": 0} for item in [
                "ParseInstruction",
                "ResolveTargetCandidates",
                "SelectBestCandidate",
                "NavigateToTarget",
                "InspectTarget",
                "VerifyTarget",
                "ReportResult",
            ]]
        active = str(execution.get("active_node") or status.get("active_node") or "")
        completed = completed_set(execution)
        trace = latest_trace(execution)
        failed = {str(item.get("node")) for item in trace if str(item.get("status")) in {"FAILURE", "ERROR"}}

        graph_top = content_y + 32
        graph_h = max(180, h - 230)
        self.draw_node_pipeline(content_x, graph_top, content_w, graph_h, nodes, active, completed, failed)
        self.draw_trace_panel(content_x, y + h - 142, content_w, 124, trace, decision, status)

    def draw_node_pipeline(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        nodes: List[Dict[str, object]],
        active: str,
        completed: set,
        failed: set,
    ) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_2, outline="#22303d", width=1)
        visible = nodes[: max(5, min(14, h // 44))]
        if not visible:
            self.canvas.create_text(x + w / 2, y + h / 2, text="等待行为树规划", fill=MUTED, font=self.font_h2)
            return
        step = h / max(1, len(visible))
        center_x = x + 42
        for idx, item in enumerate(visible):
            node = str(item.get("node") or item.get("title") or "-")
            title = str(item.get("title") or node)
            attrs = item.get("attrs") if isinstance(item.get("attrs"), dict) else {}
            cy = y + step * idx + step / 2
            if idx < len(visible) - 1:
                self.canvas.create_line(center_x, cy + 18, center_x, cy + step - 18, fill="#344351", width=3)
            color = "#394656"
            outline = "#617083"
            if node in completed or title in completed:
                color = "#163526"
                outline = GREEN
            if node in failed or title in failed:
                color = "#3a1e27"
                outline = RED
            if active and (node == active or title == active):
                color = "#453a16"
                outline = YELLOW
            self.canvas.create_oval(center_x - 17, cy - 17, center_x + 17, cy + 17, fill=color, outline=outline, width=3)
            self.canvas.create_text(center_x, cy, text=str(idx + 1), fill=TEXT, font=("Sans", 10, "bold"))
            indent = int(item.get("depth") or 0) * 14
            text_x = x + 78 + indent
            label = label_node(node)
            self.canvas.create_text(text_x, cy - 12, anchor="nw", text=truncate(label, max(18, (w - indent - 90) // 9)), fill=TEXT, font=("Sans", 13, "bold"))
            attr_text = ", ".join("%s=%s" % (k, v) for k, v in list(attrs.items())[:3])
            if attr_text:
                self.canvas.create_text(text_x, cy + 8, anchor="nw", text=truncate(attr_text, max(18, (w - indent - 90) // 8)), fill=MUTED, font=self.font_small)

    def draw_trace_panel(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        trace: List[Dict[str, object]],
        decision: Dict[str, object],
        status: Dict[str, object],
    ) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill="#101720", outline="#22303d", width=1)
        self.canvas.create_text(x + 12, y + 10, anchor="nw", text="执行反馈", fill=BLUE, font=("Sans", 12, "bold"))
        if trace:
            row_y = y + 34
            for item in trace[-4:]:
                node = label_node(item.get("node") or item.get("active_node"))
                state = item.get("status") or item.get("stage") or "-"
                reason = item.get("reason") or item.get("target_id") or ""
                color = GREEN if str(state) == "SUCCESS" else RED if str(state) in {"FAILURE", "ERROR"} else YELLOW if str(state) == "RUNNING" else MUTED
                self.canvas.create_text(x + 12, row_y, anchor="nw", text=truncate("%s  %s  %s" % (node, label_stage(state), reason), max(28, w // 8)), fill=color, font=self.font_small)
                row_y += 22
        else:
            stage = decision.get("stage") or status.get("stage") or "-"
            reason = decision.get("reason") or status.get("reason") or "等待执行反馈"
            self.canvas.create_text(x + 12, y + 42, anchor="nw", text=truncate("%s  %s" % (label_stage(stage), reason), max(28, w // 8)), fill=MUTED, font=self.font_small)

    def draw_task_steps_panel(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        plan: Dict[str, object],
        execution: Dict[str, object],
        decision: Dict[str, object],
        status: Dict[str, object],
    ) -> None:
        self.draw_panel_shell(x, y, w, h, "XML 转换后的具体任务序列")
        if waiting_for_runtime_instruction(status):
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="待命中\n收到 QQ 指令后再生成具体任务序列",
                fill=MUTED,
                font=self.font_h2,
                justify="center",
            )
            return
        content_x = x + 18
        content_y = y + 58
        content_w = w - 36
        content_h = h - 76
        step_rows = concrete_task_step_rows(plan)
        if not step_rows:
            step_rows = [
                {"node": "ParseInstruction", "text": "解析用户模糊指令，确定可执行目标", "attrs": {}},
                {"node": "QuerySemanticCandidates", "text": "查询语义地图中的目标候选", "attrs": {}},
                {"node": "MoveTo", "text": "导航到候选位置并观察验证", "attrs": {}},
                {"node": "SelectFrontier", "text": "目标未确认时选择 frontier 继续探索", "attrs": {}},
                {"node": "TargetVerified", "text": "由世界模型最终确认任务是否完成", "attrs": {}},
            ]
        completed = completed_set(execution)
        active = str(execution.get("active_node") or status.get("active_node") or "")
        trace = latest_trace(execution)
        failed = {str(item.get("node")) for item in trace if str(item.get("status")) in {"FAILURE", "ERROR"}}
        active_index = active_step_index(step_rows, active, trace)

        meta_lines = current_task_sequence_feedback(execution, status)
        meta_y = content_y
        if plan.get("behavior_tree_xml"):
            self.canvas.create_text(
                content_x,
                meta_y,
                anchor="nw",
                text=truncate("模型XML已转换为具体执行序列", max(28, content_w // 8)),
                fill=BLUE,
                font=self.font_small,
            )
            meta_y += 22
        for line in meta_lines[:2]:
            self.canvas.create_text(
                content_x,
                meta_y,
                anchor="nw",
                text=truncate(line, max(28, content_w // 8)),
                fill=YELLOW,
                font=self.font_small,
            )
            meta_y += 22

        list_y = meta_y + 6
        list_h = max(150, y + h - 154 - list_y)
        row_h = max(52, min(70, int(list_h / max(5, min(len(step_rows), 9)))))
        visible_count = max(4, min(len(step_rows), int(content_h / row_h)))
        for idx, row in enumerate(step_rows[:visible_count]):
            step = row.get("text") or row.get("node") or "-"
            node_name = str(row.get("node") or "")
            yy = list_y + idx * row_h
            if yy + row_h > y + h - 150:
                break
            node_status, node_reason = step_status_for_node(node_name, trace)
            done = node_name in completed or str(node_status) == "SUCCESS" or idx < active_index
            failed_now = str(node_status) in {"FAILURE", "ERROR"} and idx >= active_index
            is_active = (active and node_name == active) or idx == min(active_index, visible_count - 1)
            color = GREEN if done else RED if failed_now else YELLOW if is_active else MUTED
            fill = "#102318" if done else "#3a1e27" if failed_now else "#2b2410" if is_active else PANEL_2
            outline = color if done or failed_now or is_active else "#22303d"
            self.canvas.create_rectangle(content_x, yy, content_x + content_w, yy + row_h - 10, fill=fill, outline=outline, width=2 if is_active else 1)
            self.canvas.create_oval(content_x + 12, yy + 12, content_x + 42, yy + 42, fill="#0b0f14", outline=color, width=3)
            self.canvas.create_text(content_x + 27, yy + 27, text=str(idx + 1), fill=color, font=("Sans", 10, "bold"))
            for line_idx, line in enumerate(wrap(step, max(24, (content_w - 64) // 12), 2)):
                self.canvas.create_text(
                    content_x + 56,
                    yy + 12 + line_idx * 22,
                    anchor="nw",
                    text=line,
                    fill=TEXT if done or is_active else MUTED,
                    font=("Sans", 13, "bold" if is_active else "normal"),
                )
            if node_reason and row_h >= 64:
                self.canvas.create_text(
                    content_x + 56,
                    yy + row_h - 29,
                    anchor="nw",
                    text=truncate(node_reason, max(24, (content_w - 64) // 11)),
                    fill=MUTED if not failed_now else RED,
                    font=self.font_small,
                )

        self.draw_trace_panel(content_x, y + h - 142, content_w, 124, trace, decision, status)

    def draw_task_logic_panel(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        plan: Dict[str, object],
        execution: Dict[str, object],
        decision: Dict[str, object],
        status: Dict[str, object],
    ) -> None:
        self.draw_panel_shell(x, y, w, h, "任务决策链路")
        if waiting_for_runtime_instruction(status):
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="当前处于待命状态\n等待 QQ 指令触发任务理解、分解与执行",
                fill=MUTED,
                font=self.font_h2,
                justify="center",
            )
            return
        content_x = x + 18
        content_y = y + 58
        content_w = w - 36
        content_h = h - 76
        gap = 14
        top_h = int((content_h - gap) * 0.50)
        lower_h = content_h - gap - top_h
        col_w = int((content_w - gap) / 2)
        self.draw_text_card(content_x, content_y, col_w, top_h, "01 状态摘要", current_situation_lines(plan, decision, status, execution), BLUE)
        self.draw_text_card(content_x + col_w + gap, content_y, content_w - col_w - gap, top_h, "02 判定结论", what_to_do_lines(plan, decision, status, execution), YELLOW)

        lower_y = content_y + top_h + gap
        left_w = col_w
        self.draw_text_card(content_x, lower_y, left_w, lower_h, "03 执行流程", how_to_do_lines(plan, execution, status), GREEN, numbered=False)
        self.draw_text_card(
            content_x + left_w + gap,
            lower_y,
            content_w - left_w - gap,
            lower_h,
            "04 规划依据",
            decomposition_reason_lines(plan, decision, status, execution),
            PINK,
        )

    def draw_llm_panel(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        plan: Dict[str, object],
        decision: Dict[str, object],
        status: Dict[str, object],
        reasoner: Dict[str, object],
    ) -> None:
        self.draw_panel_shell(x, y, w, h, "模型反馈 / frontier选择 / 中断等待")
        if waiting_for_runtime_instruction(status):
            self.canvas.create_text(
                x + w / 2,
                y + h / 2,
                text="待命中\n尚未收到任务，因此没有模型反馈与 frontier 选择结果",
                fill=MUTED,
                font=self.font_h2,
                justify="center",
            )
            return
        content_x = x + 18
        content_y = y + 58
        content_w = w - 36
        half_h = max(108, int((h - 86) * 0.38))
        execution = execution_payload(decision, status)
        reasoner = reasoner or reasoner_from_execution(execution)
        upper_w = int((content_w - 12) * 0.50)
        self.draw_text_card(
            content_x,
            content_y,
            upper_w,
            half_h,
            "顶层规划模型",
            planner_feedback_lines(plan) + decomposition_reason_lines(plan, decision, status, execution)[:1],
            YELLOW,
        )
        interrupt = decision.get("interrupt") if isinstance(decision.get("interrupt"), dict) else status.get("interrupt")
        wait_lines = []
        if isinstance(interrupt, dict):
            det = interrupt.get("detection") if isinstance(interrupt.get("detection"), dict) else {}
            wait_lines = [
                "bbox已命中目标: %s conf=%.2f" % (det.get("label") or interrupt.get("target") or "-", float(interrupt.get("confidence") or 0.0)),
                "当前导航/探索已取消或暂停",
                "等待顶层模型根据该视觉证据决定下一步",
            ]
        else:
            wait_lines = completion_summary(decision, status, execution)
        self.draw_text_card(
            content_x + upper_w + 12,
            content_y,
            content_w - upper_w - 12,
            half_h,
            "世界模型确认 / 中断",
            wait_lines,
            RED if isinstance(interrupt, dict) else BLUE,
        )
        self.draw_reasoner_feedback(content_x, content_y + half_h + 14, content_w, h - 86 - half_h - 14, decision, status, reasoner, execution)

    def draw_planner_feedback(self, x: int, y: int, w: int, h: int, plan: Dict[str, object]) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_2, outline="#22303d", width=1)
        self.canvas.create_text(x + 12, y + 10, anchor="nw", text="顶层模型规划反馈", fill=YELLOW, font=("Sans", 12, "bold"))
        if not plan:
            self.canvas.create_text(x + w / 2, y + h / 2, text="等待 /semantic_lio_fusion/task_plan", fill=MUTED, font=self.font_h2)
            return
        intent = plan.get("intent") if isinstance(plan.get("intent"), dict) else {}
        rows = planner_feedback_lines(plan)
        if intent:
            rows.append("意图: %s / %s" % (intent.get("task_type", "-"), intent.get("target_category", "-")))
        row_y = y + 38
        for line in rows:
            if row_y > y + h - 20:
                break
            for wrapped in wrap(line, max(26, w // 10), 2):
                if row_y > y + h - 20:
                    break
                self.canvas.create_text(x + 12, row_y, anchor="nw", text=wrapped, fill=TEXT, font=self.font_small)
                row_y += 21

    def draw_reasoner_feedback(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        decision: Dict[str, object],
        status: Dict[str, object],
        reasoner: Dict[str, object],
        execution: Dict[str, object],
    ) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_2, outline="#22303d", width=1)
        self.canvas.create_text(x + 12, y + 10, anchor="nw", text="frontier选择原因 / 模型返回", fill=BLUE, font=("Sans", 12, "bold"))
        if not decision and not status:
            self.canvas.create_text(x + w / 2, y + h / 2, text="等待搜索决策反馈", fill=MUTED, font=self.font_h2)
            return
        selected = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}
        parsed = reasoner.get("parsed_response") if isinstance(reasoner.get("parsed_response"), dict) else {}
        d = decision_core(decision)
        selected_decision = selected_decision_from_execution(execution)
        if not selected and isinstance(selected_decision.get("reasoner"), dict):
            selected = selected_decision.get("reasoner", {}).get("selected_candidate") if isinstance(selected_decision.get("reasoner", {}).get("selected_candidate"), dict) else {}
        target_type = d.get("target_type") or status.get("target_type") or parsed.get("target_type") or "-"
        target_id = d.get("target_id") or status.get("target_id") or selected.get("id") or parsed.get("target_id") or "-"
        reason = (
            parsed.get("reason")
            or parsed.get("选择原因")
            or d.get("reason")
            or selected_decision.get("reason")
            or selected.get("reason")
            or selected.get("score_reason")
            or reasoner.get("raw_response")
            or decision.get("reason")
            or status.get("reason")
            or "等待模型返回原因"
        )
        rows = frontier_choice_lines(reasoner, decision, status, execution)
        rows.insert(1, "阶段: %s" % label_stage(decision.get("stage") or status.get("stage") or "-"))
        rows.extend(reasoner_feedback_rows(reasoner, decision, status)[:4])
        row_y = y + 38
        for line in rows:
            if row_y > y + h - 88:
                break
            self.canvas.create_text(x + 12, row_y, anchor="nw", text=truncate(line, max(30, w // 8)), fill=TEXT, font=self.font_small)
            row_y += 22
        self.canvas.create_text(x + 12, row_y + 8, anchor="nw", text="反馈原因:", fill=YELLOW, font=("Sans", 10, "bold"))
        row_y += 32
        for line in wrap(reason, max(24, w // 9), max(3, (y + h - row_y - 10) // 22)):
            self.canvas.create_text(x + 12, row_y, anchor="nw", text=line, fill=MUTED, font=self.font_small)
            row_y += 22

    def draw_text_card(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        lines: List[str],
        accent: str,
        numbered: bool = False,
    ) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL_2, outline="#22303d", width=1)
        self.canvas.create_rectangle(x, y, x + 5, y + h, fill=accent, outline="")
        self.canvas.create_text(x + 16, y + 12, anchor="nw", text=title, fill=accent, font=self.font_card_title)
        self.canvas.create_line(x + 16, y + 39, x + w - 12, y + 39, fill="#22303d", width=1)
        row_y = y + 52
        line_limit = max(16, w // 11)
        row_step = 24
        max_rows = max(1, (h - 60) // row_step)
        used = 0
        for idx, line in enumerate(lines or ["等待数据"]):
            prefix = "%d. " % (idx + 1) if numbered else ""
            text = normalize_display_text(prefix + str(line))
            first_part, sep, rest_part = text.partition("：")
            if sep and len(first_part) <= 8:
                key_text = first_part + sep
                value_text = rest_part.strip() or "-"
                key_px = min(max(82, len(key_text) * 15), max(92, w // 3))
                value_limit = max(9, (w - key_px - 34) // 11)
                value_lines = wrap(value_text, value_limit, 2)
                if used >= max_rows:
                    return
                self.canvas.create_text(x + 16, row_y, anchor="nw", text=key_text, fill=TEXT, font=self.font_card_key)
                self.canvas.create_text(x + 16 + key_px, row_y, anchor="nw", text=value_lines[0] if value_lines else "-", fill=SECONDARY, font=self.font_card)
                row_y += row_step
                used += 1
                for extra in value_lines[1:]:
                    if used >= max_rows:
                        return
                    self.canvas.create_text(x + 16 + key_px, row_y, anchor="nw", text=extra, fill=SECONDARY, font=self.font_card)
                    row_y += row_step
                    used += 1
                continue
            for wrapped in wrap(text, line_limit, 2):
                if used >= max_rows:
                    return
                self.canvas.create_text(x + 16, row_y, anchor="nw", text=wrapped, fill=TEXT if idx == 0 else SECONDARY, font=self.font_card)
                row_y += row_step
                used += 1

    def draw_panel_shell(self, x: int, y: int, w: int, h: int, title: str) -> None:
        self.canvas.create_rectangle(x, y, x + w, y + h, fill=PANEL, outline=BORDER, width=1)
        self.canvas.create_rectangle(x, y, x + w, y + 44, fill="#111722", outline="")
        self.canvas.create_text(x + 16, y + 10, anchor="nw", text=title, fill=TEXT, font=self.font_h2)


def main() -> None:
    ros.init_node("bt_llm_feedback_dashboard", anonymous=True)
    state = SharedState()
    ros.Subscriber("/semantic_lio_fusion/task_plan", String, state.set_task_plan, queue_size=1)
    ros.Subscriber("/semantic_lio_fusion/search_decision", String, state.set_search_decision, queue_size=5)
    ros.Subscriber("/semantic_lio_fusion/search_status", String, state.set_search_status, queue_size=5)
    dashboard = BTLLMFeedbackDashboard(state)
    dashboard.run()


if __name__ == "__main__":
    main()
