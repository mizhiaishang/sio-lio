from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from semantic_lio_fusion.navigation.frontier import FrontierExplorer
from semantic_lio_fusion.navigation.reasoner import RuleBasedReasoner
from semantic_lio_fusion.navigation.semantic_map import SemanticMap
from semantic_lio_fusion.navigation.target_verifier import NoopTargetVerifier, TargetVerifier
from semantic_lio_fusion.navigation.world_model import Frontier, NavigationGoal, WorldModel


@dataclass
class SearchDecision:
    target_type: str
    target_id: str
    goal: NavigationGoal
    score: float
    reason: str
    reasoner_metadata: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        payload = {
            "target_type": self.target_type,
            "target_id": self.target_id,
            "goal": self.goal.as_dict(),
            "score": self.score,
            "reason": self.reason,
        }
        if self.reasoner_metadata:
            payload["reasoner"] = self.reasoner_metadata
        return payload


class SearchStage(str, Enum):
    INIT = "INIT"
    WAIT_FOR_MAP = "WAIT_FOR_MAP"
    WAIT_FOR_KNOWN_SPACE = "WAIT_FOR_KNOWN_SPACE"
    EXPLORE = "EXPLORE"
    NAVIGATE_TO_FRONTIER = "NAVIGATE_TO_FRONTIER"
    NAVIGATE_TO_OBJECT = "NAVIGATE_TO_OBJECT"
    VERIFY_TARGET = "VERIFY_TARGET"
    SUCCESS = "SUCCESS"
    NAVIGATION_FAILED = "NAVIGATION_FAILED"
    VERIFY_FAILED = "VERIFY_FAILED"
    SEARCH_EXHAUSTED = "SEARCH_EXHAUSTED"
    ERROR = "ERROR"


class RobotAdapter:
    def navigate_to(self, goal: NavigationGoal, wait: bool = False) -> Dict[str, object]:
        raise NotImplementedError

    def navigation_status(self) -> Dict[str, object]:
        return {"status": "unknown"}

    def stop(self) -> None:
        raise NotImplementedError


class SearchController:
    """High-level object/frontier decision core."""

    def __init__(
        self,
        world: WorldModel,
        explorer: Optional[FrontierExplorer] = None,
        semantic_map: Optional[SemanticMap] = None,
        reasoner: Optional[RuleBasedReasoner] = None,
        adapter: Optional[RobotAdapter] = None,
        frontier_goal_search_cells: int = 12,
        frontier_min_clearance_cells: int = 2,
    ):
        self.world = world
        self.explorer = explorer or FrontierExplorer()
        self.semantic_map = semantic_map or SemanticMap(world)
        self.reasoner = reasoner or RuleBasedReasoner()
        self.adapter = adapter
        self.frontier_goal_search_cells = int(frontier_goal_search_cells)
        self.frontier_min_clearance_cells = int(frontier_min_clearance_cells)

    def choose_next(self, goal: str = "", max_frontiers: int = 8) -> SearchDecision:
        if hasattr(self.explorer, "set_goal_text"):
            self.explorer.set_goal_text(goal)
        object_candidates = self.semantic_map.find_object_candidates(goal)
        frontiers = self.explorer.extract(self.world)
        self.world.update_frontiers(frontiers)
        choice = self.reasoner.choose(
            goal=goal,
            world=self.world,
            object_candidates=object_candidates,
            frontiers=frontiers[:max_frontiers],
        )
        if choice.target_type == "object":
            candidate = {item.id: item for item in object_candidates}[choice.target_id]
            return SearchDecision(
                target_type="object",
                target_id=candidate.id,
                goal=candidate.goal,
                score=candidate.score,
                reason=choice.reason or candidate.reason,
                reasoner_metadata=dict(choice.metadata),
            )
        if choice.target_type == "frontier":
            frontier = {item.id: item for item in frontiers}[choice.target_id]
            decision = self._decision_from_frontier(frontier)
            if choice.reason:
                decision.reason = choice.reason
            decision.reasoner_metadata = dict(choice.metadata)
            return decision
        raise RuntimeError(choice.reason or "no valid search target")

    def mark_goal_visited(self, decision: SearchDecision) -> None:
        self.world.history.add_visited((decision.goal.x, decision.goal.y))

    def mark_goal_attempted(self, decision: SearchDecision) -> None:
        self.world.record_goal_attempt((decision.goal.x, decision.goal.y))

    def mark_goal_failed(self, decision: SearchDecision) -> None:
        self.world.history.add_failed((decision.goal.x, decision.goal.y))

    def plan_step(self, goal: str = "") -> Dict[str, object]:
        decision = self.choose_next(goal=goal)
        return {
            "mode": "autonomous_search",
            "execution": "plan_only",
            "decision": decision.as_dict(),
            "world_summary": self.world.summary(),
        }

    def _decision_from_frontier(self, frontier: Frontier) -> SearchDecision:
        x, y = frontier.centroid_world
        safe_goal = self.world.nearest_free_world(
            (x, y),
            max_radius_cells=self.frontier_goal_search_cells,
            min_clearance_cells=self.frontier_min_clearance_cells,
        )
        if safe_goal is not None:
            x, y = safe_goal
        yaw = math.atan2(y - self.world.pose.y, x - self.world.pose.x)
        goal = NavigationGoal(
            x=float(x),
            y=float(y),
            yaw=float(yaw),
            frame_id="world",
            name=frontier.id,
        )
        return SearchDecision(
            target_type="frontier",
            target_id=frontier.id,
            goal=goal,
            score=frontier.score,
            reason=(
                "selected highest-scoring frontier with information_gain=%.1f, travel_cost=%.2f, "
                "attempt_penalty=%.1f, revisit_penalty=%.1f, failed_penalty=%.1f, risk_score=%.2f, semantic_score=%.2f"
                % (
                    frontier.information_gain,
                    frontier.travel_cost,
                    frontier.attempt_penalty,
                    frontier.revisit_penalty,
                    frontier.failed_penalty,
                    frontier.risk_score,
                    frontier.semantic_score,
                )
            ),
        )


class SearchStateMachine:
    """Stateful online search loop for ROS execution."""

    def __init__(
        self,
        controller: SearchController,
        goal: str,
        verifier: Optional[TargetVerifier] = None,
        image_provider: Optional[Callable[[], List[Any]]] = None,
        execute: bool = False,
        wait_for_result: bool = True,
        verify_after_object_navigation: bool = True,
    ):
        self.controller = controller
        self.world = controller.world
        self.goal = goal
        self.verifier = verifier or NoopTargetVerifier()
        self.image_provider = image_provider or (lambda: [])
        self.execute = execute
        self.wait_for_result = wait_for_result
        self.verify_after_object_navigation = verify_after_object_navigation
        self.stage = SearchStage.INIT
        self.current_decision: Optional[SearchDecision] = None
        self.current_navigation: Dict[str, object] = {}
        self.last_result: Dict[str, object] = {}
        self.done = False

    def tick(self) -> Dict[str, object]:
        if self.done:
            if self.last_result:
                result = dict(self.last_result)
                result["done"] = True
                result["reason"] = "search already finished; returning last terminal result"
                return result
            return self._status(self.stage, "search already finished")
        if self.world.occupancy_grid is None:
            self._set_stage(SearchStage.WAIT_FOR_MAP)
            return self._status(self.stage, "waiting for occupancy grid")
        if not self.world.has_known_space():
            self._set_stage(SearchStage.WAIT_FOR_KNOWN_SPACE)
            return self._status(self.stage, "waiting for LIO occupancy grid to contain free or occupied cells")
        if self.execute and self.current_decision is not None and self.stage in {
            SearchStage.NAVIGATE_TO_FRONTIER,
            SearchStage.NAVIGATE_TO_OBJECT,
        }:
            return self._poll_active_navigation()
        try:
            self._set_stage(SearchStage.EXPLORE)
            decision = self.controller.choose_next(goal=self.goal)
        except RuntimeError as exc:
            self._set_stage(SearchStage.SEARCH_EXHAUSTED)
            self.done = True
            return self._status(self.stage, str(exc))
        except Exception as exc:
            self._set_stage(SearchStage.ERROR)
            return self._status(self.stage, str(exc))

        self.current_decision = decision
        self.world.record_decision(decision.as_dict())
        self.controller.mark_goal_attempted(decision)
        if decision.target_type == "object":
            return self._handle_object_decision(decision)
        if decision.target_type == "frontier":
            return self._handle_frontier_decision(decision)
        self._set_stage(SearchStage.SEARCH_EXHAUSTED)
        self.done = True
        return self._status(self.stage, "no executable decision", decision=decision)

    def _handle_frontier_decision(self, decision: SearchDecision) -> Dict[str, object]:
        self._set_stage(SearchStage.NAVIGATE_TO_FRONTIER)
        nav = self._navigate(decision)
        self.current_navigation = nav
        if self.execute and self._navigation_active(nav):
            return self._status(self.stage, "frontier goal sent; navigating asynchronously", decision=decision, navigation=nav)
        if self._navigation_failed(nav):
            self.controller.mark_goal_failed(decision)
            self.current_decision = None
            self.current_navigation = {}
            self._set_stage(SearchStage.NAVIGATION_FAILED)
            return self._status(self.stage, "frontier navigation failed", decision=decision, navigation=nav)
        if self.execute:
            self.controller.mark_goal_visited(decision)
        self.current_decision = None
        self.current_navigation = {}
        return self._status(self.stage, "frontier goal selected", decision=decision, navigation=nav)

    def _handle_object_decision(self, decision: SearchDecision) -> Dict[str, object]:
        self._set_stage(SearchStage.NAVIGATE_TO_OBJECT)
        nav = self._navigate(decision)
        self.current_navigation = nav
        if self.execute and self._navigation_active(nav):
            return self._status(self.stage, "object goal sent; navigating asynchronously", decision=decision, navigation=nav)
        if self._navigation_failed(nav):
            self.controller.mark_goal_failed(decision)
            self.world.mark_object_rejected(decision.target_id)
            self.current_decision = None
            self.current_navigation = {}
            self._set_stage(SearchStage.NAVIGATION_FAILED)
            return self._status(self.stage, "object navigation failed", decision=decision, navigation=nav)

        if self.execute:
            self.controller.mark_goal_visited(decision)
        if not self.verify_after_object_navigation:
            self.done = True
            if self.controller.adapter is not None:
                self.controller.adapter.stop()
            return self._status(self.stage, "object goal reached; verification disabled", decision=decision, navigation=nav)

        self._set_stage(SearchStage.VERIFY_TARGET)
        verification = self.verifier.verify(
            goal=self.goal,
            images=self.image_provider(),
            context=self.world.summary(max_frontiers=5, max_objects=8),
        )
        if verification.found:
            self.world.mark_object_verified(decision.target_id)
            self._set_stage(SearchStage.SUCCESS)
            self.done = True
            if self.controller.adapter is not None:
                self.controller.adapter.stop()
            return self._status(
                self.stage,
                "target verified",
                decision=decision,
                navigation=nav,
                verification=verification.as_dict(),
            )

        self.world.mark_object_rejected(decision.target_id)
        self.controller.mark_goal_failed(decision)
        self.current_decision = None
        self.current_navigation = {}
        self._set_stage(SearchStage.VERIFY_FAILED)
        return self._status(
            self.stage,
            "target verification failed; object rejected",
            decision=decision,
            navigation=nav,
            verification=verification.as_dict(),
        )

    def _navigate(self, decision: SearchDecision) -> Dict[str, object]:
        if not self.execute:
            return {"status": "dry_run", "wait": False, "goal": decision.goal.as_dict()}
        if self.controller.adapter is None:
            raise RuntimeError("online search execution requires a robot adapter")
        return self.controller.adapter.navigate_to(decision.goal, wait=False)

    def _poll_active_navigation(self) -> Dict[str, object]:
        decision = self.current_decision
        if decision is None:
            self._set_stage(SearchStage.EXPLORE)
            return self._status(self.stage, "no active navigation decision")
        if self.controller.adapter is None:
            raise RuntimeError("online search execution requires a robot adapter")
        nav = self.controller.adapter.navigation_status()
        nav.setdefault("goal", decision.goal.as_dict())
        self.current_navigation = nav
        if self._navigation_active(nav):
            return self._status(self.stage, "navigation in progress", decision=decision, navigation=nav)
        if self._navigation_failed(nav):
            self.controller.mark_goal_failed(decision)
            if decision.target_type == "object":
                self.world.mark_object_rejected(decision.target_id)
            self.current_decision = None
            self.current_navigation = {}
            self._set_stage(SearchStage.NAVIGATION_FAILED)
            return self._status(self.stage, "navigation failed", decision=decision, navigation=nav)
        self.controller.mark_goal_visited(decision)
        self.current_decision = None
        self.current_navigation = {}
        if decision.target_type == "frontier":
            return self._status(self.stage, "frontier goal reached", decision=decision, navigation=nav)
        if not self.verify_after_object_navigation:
            self.done = True
            if self.controller.adapter is not None:
                self.controller.adapter.stop()
            return self._status(self.stage, "object goal reached; verification disabled", decision=decision, navigation=nav)
        self._set_stage(SearchStage.VERIFY_TARGET)
        verification = self.verifier.verify(
            goal=self.goal,
            images=self.image_provider(),
            context=self.world.summary(max_frontiers=5, max_objects=8),
        )
        if verification.found:
            self.world.mark_object_verified(decision.target_id)
            self._set_stage(SearchStage.SUCCESS)
            self.done = True
            if self.controller.adapter is not None:
                self.controller.adapter.stop()
            return self._status(
                self.stage,
                "target verified",
                decision=decision,
                navigation=nav,
                verification=verification.as_dict(),
            )
        self.world.mark_object_rejected(decision.target_id)
        self.controller.mark_goal_failed(decision)
        self._set_stage(SearchStage.VERIFY_FAILED)
        return self._status(
            self.stage,
            "target verification failed; object rejected",
            decision=decision,
            navigation=nav,
            verification=verification.as_dict(),
        )

    def _navigation_active(self, navigation: Dict[str, object]) -> bool:
        status = str(navigation.get("status", "")).lower()
        result = str(navigation.get("result", "")).lower()
        return (
            result in {"pending", "active"}
            or status in {"sent_to_move_base", "pending", "active", "navigation_in_progress"}
        )

    def _navigation_failed(self, navigation: Dict[str, object]) -> bool:
        status = str(navigation.get("status", "")).lower()
        result = str(navigation.get("result", "")).lower()
        return any(token in status for token in ["fail", "abort", "reject", "timeout"]) or result in {
            "timeout",
            "aborted",
            "rejected",
            "failed",
            "lost",
            "preempted",
            "recalled",
        }

    def _set_stage(self, stage: SearchStage) -> None:
        self.stage = stage
        self.world.set_search_stage(stage.value)

    def _status(
        self,
        stage: SearchStage,
        reason: str,
        decision: Optional[SearchDecision] = None,
        navigation: Optional[Dict[str, object]] = None,
        verification: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        result: Dict[str, object] = {
            "mode": "autonomous_search",
            "stage": stage.value,
            "done": self.done,
            "execution": "executed" if self.execute else "dry_run",
            "reason": reason,
            "world_summary": self.world.summary(),
        }
        if decision is not None:
            result["decision"] = decision.as_dict()
        if navigation is not None:
            result["navigation"] = navigation
        if verification is not None:
            result["verification"] = verification
        self.last_result = result
        return result
