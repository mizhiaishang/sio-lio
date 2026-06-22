from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from semantic_lio_fusion.navigation.search_controller import SearchStage, SearchStateMachine
from semantic_lio_fusion.tasks.instruction_planner import InstructionPlan


@dataclass
class TaskExecutionConfig:
    """Runtime limits for the first Python behavior-tree equivalent."""

    max_navigation_failures: int = 6
    max_verification_failures: int = 4
    max_total_ticks: int = 0
    max_runtime_sec: float = 0.0


class TaskExecutionStateMachine:
    """Thin task layer over the object/frontier search state machine.

    The project plan names behavior-tree nodes such as CheckMapReady,
    ResolveTargetCandidates, NavigateToTarget and VerifyTarget.  This class
    gives those nodes concrete runtime semantics without pulling in a new BT
    framework yet.  The wrapped SearchStateMachine remains responsible for the
    actual object/frontier decision and move_base interaction.
    """

    def __init__(
        self,
        search: SearchStateMachine,
        plan: Optional[InstructionPlan] = None,
        config: Optional[TaskExecutionConfig] = None,
    ) -> None:
        self.search = search
        self.plan = plan
        self.config = config or TaskExecutionConfig()
        self.started_at = time.time()
        self.tick_count = 0
        self.navigation_failures = 0
        self.verification_failures = 0
        self.last_failed_decision_key = ""
        self.node_trace: List[Dict[str, object]] = []

    def tick(self) -> Dict[str, object]:
        self.tick_count += 1
        limit_result = self._limit_result()
        if limit_result is not None:
            return limit_result

        result = self.search.tick()
        self._update_failure_counters(result)
        limit_result = self._limit_result(source=result)
        if limit_result is not None:
            return limit_result

        result["task_execution"] = self._task_execution_dict(result)
        return result

    def _limit_result(self, source: Optional[Dict[str, object]] = None) -> Optional[Dict[str, object]]:
        reason = ""
        if self.config.max_total_ticks > 0 and self.tick_count > self.config.max_total_ticks:
            reason = "task tick budget exhausted"
        elif self.config.max_runtime_sec > 0 and time.time() - self.started_at > self.config.max_runtime_sec:
            reason = "task runtime budget exhausted"
        elif self.navigation_failures > self.config.max_navigation_failures:
            reason = "navigation failure budget exhausted"
        elif self.verification_failures > self.config.max_verification_failures:
            reason = "verification failure budget exhausted"
        if not reason:
            return None

        self.search.done = True
        payload = dict(source or {})
        payload.update(
            {
                "mode": "autonomous_search",
                "stage": SearchStage.SEARCH_EXHAUSTED.value,
                "done": True,
                "execution": "executed" if self.search.execute else "dry_run",
                "reason": reason,
                "world_summary": self.search.world.summary(),
            }
        )
        payload["task_execution"] = self._task_execution_dict(payload, forced_active_node="ReportResult")
        return payload

    def _update_failure_counters(self, result: Dict[str, object]) -> None:
        stage = str(result.get("stage", ""))
        if stage not in {SearchStage.NAVIGATION_FAILED.value, SearchStage.VERIFY_FAILED.value}:
            return
        decision = result.get("decision") or {}
        goal = decision.get("goal") or {}
        key = "%s:%s:%.3f:%.3f:%s" % (
            decision.get("target_type", ""),
            decision.get("target_id", ""),
            float(goal.get("x", 0.0) or 0.0),
            float(goal.get("y", 0.0) or 0.0),
            stage,
        )
        if key == self.last_failed_decision_key:
            return
        self.last_failed_decision_key = key
        if stage == SearchStage.NAVIGATION_FAILED.value:
            self.navigation_failures += 1
        elif stage == SearchStage.VERIFY_FAILED.value:
            self.verification_failures += 1

    def _task_execution_dict(
        self,
        result: Dict[str, object],
        forced_active_node: Optional[str] = None,
    ) -> Dict[str, object]:
        active = forced_active_node or active_node_for_result(result)
        completed = completed_nodes_for_result(result, bool(self.plan))
        node_event = {
            "tick": self.tick_count,
            "stage": result.get("stage"),
            "active_node": active,
            "target_type": (result.get("decision") or {}).get("target_type"),
            "target_id": (result.get("decision") or {}).get("target_id"),
            "done": bool(result.get("done", False)),
            "time": time.time(),
        }
        if not self.node_trace or self.node_trace[-1] != node_event:
            self.node_trace.append(node_event)
            self.node_trace = self.node_trace[-80:]
        return {
            "behavior_tree_id": self.plan.behavior_tree_id if self.plan else "search_unknown_target",
            "active_node": active,
            "completed_nodes": completed,
            "task_plan": self.plan.as_dict() if self.plan else None,
            "fallback_policy": self.plan.fallback_policy if self.plan else "next_candidate_or_frontier",
            "failure_counts": {
                "navigation": self.navigation_failures,
                "verification": self.verification_failures,
            },
            "limits": {
                "max_navigation_failures": self.config.max_navigation_failures,
                "max_verification_failures": self.config.max_verification_failures,
                "max_total_ticks": self.config.max_total_ticks,
                "max_runtime_sec": self.config.max_runtime_sec,
            },
            "node_trace_tail": list(self.node_trace[-12:]),
        }


def active_node_for_result(result: Dict[str, object]) -> str:
    stage = str(result.get("stage") or "")
    decision = result.get("decision") or {}
    target_type = decision.get("target_type")
    if stage == SearchStage.WAIT_FOR_MAP.value:
        return "CheckMapReady"
    if stage == SearchStage.EXPLORE.value:
        return "ResolveTargetCandidates"
    if stage == SearchStage.NAVIGATE_TO_FRONTIER.value:
        return "NavigateToFrontier"
    if stage == SearchStage.NAVIGATE_TO_OBJECT.value:
        return "NavigateToTarget"
    if stage == SearchStage.VERIFY_TARGET.value:
        return "VerifyTarget"
    if stage in {SearchStage.NAVIGATION_FAILED.value, SearchStage.VERIFY_FAILED.value}:
        return "FallbackToNextCandidateOrFrontier"
    if stage in {SearchStage.SUCCESS.value, SearchStage.SEARCH_EXHAUSTED.value, SearchStage.ERROR.value}:
        return "ReportResult"
    if target_type == "object":
        return "SelectBestCandidate"
    if target_type == "frontier":
        return "NavigateToFrontier"
    return "ParseInstruction"


def completed_nodes_for_result(result: Dict[str, object], has_instruction: bool) -> List[str]:
    stage = str(result.get("stage") or "")
    completed: List[str] = []
    if has_instruction:
        completed.append("ParseInstruction")
    if stage != SearchStage.WAIT_FOR_MAP.value:
        completed.append("CheckMapReady")
    if result.get("decision"):
        completed.append("ResolveTargetCandidates")
        completed.append("SelectBestCandidate")
    if stage in {
        SearchStage.NAVIGATE_TO_OBJECT.value,
        SearchStage.VERIFY_TARGET.value,
        SearchStage.SUCCESS.value,
        SearchStage.VERIFY_FAILED.value,
    }:
        completed.append("NavigateToTarget")
    if stage in {SearchStage.VERIFY_TARGET.value, SearchStage.SUCCESS.value, SearchStage.VERIFY_FAILED.value}:
        completed.append("InspectTarget")
        completed.append("VerifyTarget")
    if stage == SearchStage.NAVIGATE_TO_FRONTIER.value:
        completed.append("FallbackToNextCandidateOrFrontier")
    if stage in {SearchStage.NAVIGATION_FAILED.value, SearchStage.VERIFY_FAILED.value}:
        completed.append("FallbackToNextCandidateOrFrontier")
    if bool(result.get("done", False)) or stage in {
        SearchStage.SUCCESS.value,
        SearchStage.SEARCH_EXHAUSTED.value,
        SearchStage.ERROR.value,
    }:
        completed.append("ReportResult")
    return dedupe(completed)


def dedupe(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out
