from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from xml.etree import ElementTree as ET

from semantic_lio_fusion.navigation.frontier import FrontierExplorer
from semantic_lio_fusion.navigation.reasoner import RuleBasedReasoner, candidate_frontiers_payload, selected_candidate_payload
from semantic_lio_fusion.navigation.search_controller import SearchController, SearchDecision
from semantic_lio_fusion.navigation.semantic_map import ObjectCandidate, SemanticMap
from semantic_lio_fusion.navigation.target_verifier import NoopTargetVerifier, TargetVerifier
from semantic_lio_fusion.navigation.world_model import NavigationGoal, Pose2D, WorldModel


SUCCESS = "SUCCESS"
FAILURE = "FAILURE"
RUNNING = "RUNNING"


@dataclass
class PrimitiveExecutorConfig:
    execute: bool = False
    wait_for_result: bool = True
    virtual_skill_mode: str = "virtual_success"
    navigation_timeout_sec: float = 120.0
    max_frontiers: int = 8
    allow_replan: bool = True
    max_replans: int = 2


@dataclass
class PrimitiveContext:
    world: WorldModel
    controller: SearchController
    semantic_map: SemanticMap
    explorer: FrontierExplorer
    verifier: TargetVerifier = field(default_factory=NoopTargetVerifier)
    image_provider: Callable[[], List[Any]] = field(default=lambda: [])
    goal_text: str = ""
    execute: bool = False
    wait_for_result: bool = True
    blackboard: Dict[str, Any] = field(default_factory=dict)


class BehaviorTreeExecutor:
    def __init__(
        self,
        xml_text: str,
        context: PrimitiveContext,
        config: Optional[PrimitiveExecutorConfig] = None,
    ) -> None:
        self.xml_text = xml_text
        self.context = context
        self.config = config or PrimitiveExecutorConfig()
        self.root = ET.fromstring(xml_text)
        behavior_trees = list(self.root.findall("BehaviorTree"))
        if len(behavior_trees) != 1:
            raise ValueError("expected exactly one <BehaviorTree>")
        children = list(behavior_trees[0])
        if not children:
            raise ValueError("<BehaviorTree> has no child")
        self.tree = children[0] if len(children) == 1 else behavior_trees[0]
        self.node_trace: List[Dict[str, Any]] = []
        self.started_at = time.time()
        self.done = False
        self.last_status = ""
        self.last_reason = ""
        self.last_result: Dict[str, Any] = {}

    def tick(self) -> Dict[str, Any]:
        if self.done:
            payload = dict(self.last_result)
            payload["done"] = True
            payload["reason"] = self.last_reason or "BT already finished"
            return payload
        status = self._tick_node(self.tree)
        self.last_status = status
        self.done = status in {SUCCESS, FAILURE}
        self.last_result = self._result_payload(status)
        return self.last_result

    def _tick_node(self, node) -> str:
        tag = node.tag
        if tag == "BehaviorTree":
            children = list(node)
            if not children:
                return self._record(node, FAILURE, "empty BehaviorTree")
            return self._tick_node(children[0])
        if tag == "Sequence":
            for child in list(node):
                status = self._tick_node(child)
                if status != SUCCESS:
                    return self._record(node, status, "Sequence child returned %s" % status)
            return self._record(node, SUCCESS, "Sequence completed")
        if tag == "Fallback":
            last = FAILURE
            for child in list(node):
                status = self._tick_node(child)
                last = status
                if status in {SUCCESS, RUNNING}:
                    return self._record(node, status, "Fallback child returned %s" % status)
            return self._record(node, last, "Fallback exhausted")
        if tag == "RetryUntilSuccessful":
            attempts = int(float(node.attrib.get("num_attempts", "1") or 1))
            children = list(node)
            if len(children) != 1:
                return self._record(node, FAILURE, "RetryUntilSuccessful requires exactly one child")
            last = FAILURE
            for _idx in range(max(1, attempts)):
                last = self._tick_node(children[0])
                if last in {SUCCESS, RUNNING}:
                    return self._record(node, last, "Retry child returned %s" % last)
            return self._record(node, last, "Retry attempts exhausted")
        handler = getattr(self, "_handle_%s" % tag, None)
        if handler is None:
            return self._record(node, FAILURE, "unimplemented primitive")
        try:
            status, reason = handler(dict(node.attrib))
            return self._record(node, status, reason)
        except Exception as exc:
            return self._record(node, FAILURE, "%s failed: %s" % (tag, exc))

    def _record(self, node, status: str, reason: str) -> str:
        event = {
            "time": time.time(),
            "node": node.tag,
            "attrs": dict(node.attrib),
            "status": status,
            "reason": reason,
            "world_feedback": self._world_feedback(),
        }
        self.node_trace.append(event)
        self.node_trace = self.node_trace[-100:]
        self.last_reason = reason
        return status

    def _result_payload(self, status: str) -> Dict[str, Any]:
        bb = self.context.blackboard
        result = {
            "mode": "btgen_primitive_executor",
            "stage": status,
            "done": self.done,
            "execution": "executed" if self.config.execute else "dry_run",
            "reason": self.last_reason,
            "world_summary": self.context.world.summary(),
            "task_execution": {
                "behavior_tree_id": "btgen_runtime_tree",
                "active_node": self._active_node(),
                "completed_nodes": self._completed_nodes(),
                "node_trace_tail": list(self.node_trace[-16:]),
                "blackboard": public_blackboard(bb),
                "task_completion": task_completion_payload(status, bb),
            },
        }
        if bb.get("selected_decision") is not None:
            result["decision"] = bb["selected_decision"].as_dict()
        if bb.get("navigation") is not None:
            result["navigation"] = bb["navigation"]
        if bb.get("verification") is not None:
            result["verification"] = bb["verification"]
        if bb.get("report") is not None:
            result["report"] = bb["report"]
        return result

    def _active_node(self) -> str:
        control_nodes = {"Sequence", "Fallback", "RetryUntilSuccessful", "BehaviorTree"}
        for event in reversed(self.node_trace):
            node = str(event.get("node") or "")
            if node in control_nodes:
                continue
            if event.get("status") == RUNNING:
                return node
        for event in reversed(self.node_trace):
            node = str(event.get("node") or "")
            if node and node not in control_nodes:
                return node
        return "BehaviorTree"

    def _completed_nodes(self) -> List[str]:
        seen = set()
        out = []
        for event in self.node_trace:
            if event.get("status") != SUCCESS:
                continue
            node = str(event.get("node"))
            if node in {"Sequence", "Fallback", "RetryUntilSuccessful"}:
                continue
            if node in seen:
                continue
            seen.add(node)
            out.append(node)
        return out

    def _world_feedback(self) -> Dict[str, Any]:
        world = self.context.world
        nav = self.context.blackboard.get("navigation") or {}
        verification = self.context.blackboard.get("verification") or {}
        return {
            "navigation_arrived": navigation_succeeded(nav),
            "navigation_running": navigation_running(nav),
            "target_verified": bool(verification.get("found", False)),
            "candidate_count": len(self.context.blackboard.get("semantic_candidates") or []),
            "frontier_count": len(world.frontiers),
            "map_ready": world.occupancy_grid is not None and world.has_known_space(),
            "pose": {"x": world.pose.x, "y": world.pose.y, "yaw": world.pose.yaw},
        }

    def _handle_WorldModelReady(self, _attrs: Dict[str, str]):
        world = self.context.world
        if world.occupancy_grid is None:
            return RUNNING, "occupancy grid is not ready"
        if not world.has_known_space():
            return RUNNING, "occupancy grid has no known free/occupied space"
        return SUCCESS, "world model is ready"

    def _handle_ParseInstruction(self, attrs: Dict[str, str]):
        text = attrs.get("text") or self.context.goal_text
        self.context.blackboard["instruction"] = text
        return SUCCESS, "instruction stored"

    def _handle_RememberPose(self, attrs: Dict[str, str]):
        name = attrs.get("name") or "home"
        pose = self.context.world.pose
        self.context.blackboard.setdefault("remembered_poses", {})[name] = Pose2D(pose.x, pose.y, pose.yaw, pose.timestamp)
        return SUCCESS, "remembered pose %s" % name

    def _handle_ReturnToPose(self, attrs: Dict[str, str]):
        name = attrs.get("name") or "home"
        poses = self.context.blackboard.get("remembered_poses") or {}
        pose = poses.get(name)
        if pose is None:
            return FAILURE, "remembered pose %s not found" % name
        goal = NavigationGoal(x=pose.x, y=pose.y, yaw=pose.yaw, frame_id="world", name=name)
        self.context.blackboard["selected_goal"] = goal
        return self._navigate_to_goal(goal, "return_to_%s" % name)

    def _handle_QuerySemanticCandidates(self, attrs: Dict[str, str]):
        category = attrs.get("category") or self.context.goal_text
        if hasattr(self.context.explorer, "set_goal_text"):
            self.context.explorer.set_goal_text(category)
        candidates = self.context.semantic_map.find_object_candidates(category)
        rejected_ids = set(self.context.world.history.rejected_objects)
        candidates = [candidate for candidate in candidates if candidate.id not in rejected_ids]
        self.context.blackboard["current_target"] = category
        self.context.blackboard["semantic_candidates"] = candidates
        self.context.blackboard["rejected_objects"] = list(self.context.world.history.rejected_objects)
        return (SUCCESS, "found %d semantic candidates for %s" % (len(candidates), category))

    def _handle_HasSemanticCandidate(self, _attrs: Dict[str, str]):
        candidates = self.context.blackboard.get("semantic_candidates") or []
        return (SUCCESS, "semantic candidate exists") if candidates else (FAILURE, "no semantic candidate")

    def _handle_HasExtinguisherCandidate(self, attrs: Dict[str, str]):
        return self._handle_HasSemanticCandidate(attrs)

    def _handle_HasRequiredResource(self, attrs: Dict[str, str]):
        resources = self.context.blackboard.get("resource_candidates")
        if resources is None:
            resources = self.context.blackboard.get("semantic_candidates") or []
        return (SUCCESS, "required resource exists") if resources else (FAILURE, "required resource missing")

    def _handle_RankCandidates(self, attrs: Dict[str, str]):
        candidates = list(self.context.blackboard.get("semantic_candidates") or [])
        policy = attrs.get("policy") or "confidence_then_distance"
        if policy in {"nearest", "nearest_reachable"}:
            robot = self.context.world.pose
            candidates.sort(key=lambda item: math.hypot(item.goal.x - robot.x, item.goal.y - robot.y))
        else:
            candidates.sort(key=lambda item: -float(item.score))
        self.context.blackboard["semantic_candidates"] = candidates
        return SUCCESS, "ranked %d candidates by %s" % (len(candidates), policy)

    def _handle_SelectCandidate(self, _attrs: Dict[str, str]):
        existing_nav = self.context.blackboard.get("navigation") or {}
        existing_decision = self.context.blackboard.get("selected_decision")
        if navigation_running(existing_nav) and isinstance(existing_decision, SearchDecision):
            if existing_decision.target_type == "object":
                return SUCCESS, "kept active object navigation decision %s" % existing_decision.target_id
            return FAILURE, "frontier navigation is still active; object branch waits for replanning"
        candidates = self.context.blackboard.get("semantic_candidates") or []
        if not candidates:
            return FAILURE, "no candidate to select"
        candidate = candidates[0]
        decision = SearchDecision(
            target_type="object",
            target_id=candidate.id,
            goal=candidate.goal,
            score=candidate.score,
            reason=candidate.reason,
            reasoner_metadata={
                "reasoner": "btgen_primitive_executor",
                "selected_candidate": selected_candidate_payload(
                    "object",
                    candidate.id,
                    self.context.world,
                    candidates,
                    self.context.world.frontiers,
                ),
                "candidate_frontiers": candidate_frontiers_payload(
                    self.context.world.frontiers,
                    self.context.world,
                    limit=max(1, len(self.context.world.frontiers)),
                ),
            },
        )
        self.context.world.record_decision(decision.as_dict())
        self.context.blackboard["selected_candidate"] = candidate
        self.context.blackboard["selected_decision"] = decision
        self.context.blackboard["selected_goal"] = candidate.goal
        return SUCCESS, "selected candidate %s" % candidate.id

    def _handle_SelectNextCandidate(self, _attrs: Dict[str, str]):
        candidates = list(self.context.blackboard.get("semantic_candidates") or [])
        if len(candidates) <= 1:
            return FAILURE, "no next candidate"
        self.context.blackboard["semantic_candidates"] = candidates[1:]
        return self._handle_SelectCandidate({})

    def _handle_MarkRejected(self, _attrs: Dict[str, str]):
        decision = self.context.blackboard.get("selected_decision")
        if isinstance(decision, SearchDecision):
            if decision.target_type == "object":
                self.context.world.mark_object_rejected(decision.target_id)
                self.context.blackboard["last_rejected_object"] = {
                    "id": decision.target_id,
                    "reason": self.last_reason or "candidate rejected by recovery branch",
                    "time": time.time(),
                }
                self.context.blackboard["rejected_objects"] = list(self.context.world.history.rejected_objects)
                return SUCCESS, "rejected object candidate %s" % decision.target_id
            if decision.target_type == "frontier":
                self.context.world.history.add_failed((decision.goal.x, decision.goal.y))
                return SUCCESS, "marked frontier %s as failed for recovery branch" % decision.target_id
        return SUCCESS, "nothing to reject"

    def _handle_WaitForDecision(self, attrs: Dict[str, str]):
        reason = attrs.get("reason") or "waiting for top-level model decision"
        self.context.blackboard["awaiting_decision"] = {"reason": reason, "time": time.time()}
        return RUNNING, reason

    def _handle_ComputeViewGoal(self, attrs: Dict[str, str]):
        goal = self.context.blackboard.get("selected_goal")
        if goal is None:
            candidate = self.context.blackboard.get("selected_candidate")
            if isinstance(candidate, ObjectCandidate):
                goal = candidate.goal
        if goal is None:
            return FAILURE, "no selected object/frontier goal"
        self.context.blackboard["selected_view_goal"] = goal
        self.context.blackboard["selected_goal"] = goal
        return SUCCESS, "computed view goal with standoff %s" % attrs.get("standoff_m", "default")

    def _handle_GoalReachable(self, _attrs: Dict[str, str]):
        goal = self.context.blackboard.get("selected_goal")
        if not isinstance(goal, NavigationGoal):
            return FAILURE, "no selected goal"
        if self.context.world.occupancy_grid is None:
            return SUCCESS, "no map projection available; assuming goal is reachable"
        free = self.context.world.nearest_free_world((goal.x, goal.y), max_radius_cells=8, min_clearance_cells=1)
        return (SUCCESS, "goal has nearby free cell") if free is not None else (FAILURE, "goal is not reachable")

    def _handle_MoveTo(self, attrs: Dict[str, str]):
        goal_ref = attrs.get("goal") or attrs.get("location") or "selected_goal"
        goal = resolve_goal_reference(goal_ref, self.context.blackboard)
        if goal is None:
            return FAILURE, "goal reference %s is not available" % goal_ref
        return self._navigate_to_goal(goal, goal_ref)

    def _navigate_to_goal(self, goal: NavigationGoal, goal_ref: str):
        self.context.blackboard["selected_goal"] = goal
        existing = self.context.blackboard.get("navigation")
        if same_navigation_goal(existing, goal_ref, goal):
            if navigation_running(existing):
                nav = self.context.controller.adapter.navigation_status() if self.context.controller.adapter is not None else existing
                nav.setdefault("goal", goal.as_dict())
                nav["goal_ref"] = goal_ref
                self.context.blackboard["navigation"] = nav
                if navigation_running(nav):
                    return RUNNING, "navigation in progress"
                if navigation_failed(nav):
                    self.context.world.history.add_failed((goal.x, goal.y))
                    return FAILURE, "navigation failed: %s" % nav.get("result", nav.get("status"))
                self.context.world.history.add_visited((goal.x, goal.y))
                return SUCCESS, "navigation arrived"
            if navigation_succeeded(existing):
                self.context.world.history.add_visited((goal.x, goal.y))
                return SUCCESS, "navigation already arrived"
            if navigation_failed(existing):
                self.context.world.history.add_failed((goal.x, goal.y))
                return FAILURE, "navigation already failed"
        if not self.config.execute or self.context.controller.adapter is None:
            nav = {"status": "dry_run", "result": "succeeded", "goal": goal.as_dict(), "goal_ref": goal_ref}
            self.context.blackboard["navigation"] = nav
            return SUCCESS, "dry-run navigation to %s" % goal_ref
        nav = self.context.controller.adapter.navigate_to(goal, wait=False)
        nav.setdefault("goal", goal.as_dict())
        nav["goal_ref"] = goal_ref
        self.context.blackboard["navigation"] = nav
        if navigation_running(nav):
            return RUNNING, "navigation in progress"
        if navigation_failed(nav):
            self.context.world.history.add_failed((goal.x, goal.y))
            return FAILURE, "navigation failed: %s" % nav.get("result", nav.get("status"))
        self.context.world.history.add_visited((goal.x, goal.y))
        return SUCCESS, "navigation arrived"

    def _handle_ArrivedAtGoal(self, _attrs: Dict[str, str]):
        nav = self.context.blackboard.get("navigation") or {}
        if navigation_running(nav):
            return RUNNING, "navigation still running"
        if navigation_failed(nav):
            return FAILURE, "navigation did not arrive"
        return SUCCESS, "arrived at goal"

    def _handle_ExtractFrontiers(self, _attrs: Dict[str, str]):
        target = self.context.blackboard.get("current_target") or self.context.goal_text
        if hasattr(self.context.explorer, "set_goal_text"):
            self.context.explorer.set_goal_text(str(target))
        frontiers = self.context.explorer.extract(self.context.world)
        self.context.world.update_frontiers(frontiers)
        self.context.blackboard["frontiers"] = frontiers
        return (SUCCESS, "extracted %d frontiers" % len(frontiers)) if frontiers else (FAILURE, "no frontiers")

    def _handle_HasFrontier(self, _attrs: Dict[str, str]):
        frontiers = self.context.blackboard.get("frontiers") or self.context.world.frontiers
        return (SUCCESS, "frontier exists") if frontiers else (FAILURE, "no frontier")

    def _handle_ScoreFrontiers(self, _attrs: Dict[str, str]):
        frontiers = list(self.context.blackboard.get("frontiers") or self.context.world.frontiers)
        frontiers.sort(key=lambda item: -float(item.score))
        self.context.blackboard["frontiers"] = frontiers
        return SUCCESS, "scored %d frontiers" % len(frontiers)

    def _handle_SelectFrontier(self, _attrs: Dict[str, str]):
        existing_nav = self.context.blackboard.get("navigation") or {}
        existing_decision = self.context.blackboard.get("selected_decision")
        if navigation_running(existing_nav) and isinstance(existing_decision, SearchDecision):
            if existing_decision.target_type == "object":
                return FAILURE, "object navigation is still active; frontier branch waits"
        frontiers = self.context.blackboard.get("frontiers") or self.context.world.frontiers
        if not frontiers:
            return FAILURE, "no frontier to select"
        semantic_candidates = self.context.blackboard.get("semantic_candidates") or []
        candidate_frontiers = list(frontiers)[: max(1, int(self.config.max_frontiers))]
        try:
            choice = self.context.controller.reasoner.choose(
                goal=str(self.context.blackboard.get("current_target") or self.context.goal_text),
                world=self.context.world,
                object_candidates=semantic_candidates,
                frontiers=candidate_frontiers,
            )
            if choice.target_type != "frontier":
                return FAILURE, "reasoner selected non-frontier target %s" % choice.target_id
            frontier_lookup = {item.id: item for item in frontiers}
            selected_frontier = frontier_lookup.get(choice.target_id)
            if selected_frontier is None:
                return FAILURE, "reasoner selected frontier outside candidate set %s" % choice.target_id
            decision = self.context.controller._decision_from_frontier(selected_frontier)
            decision.reason = choice.reason or decision.reason
            decision.reasoner_metadata = dict(choice.metadata)
            if not decision.reasoner_metadata.get("selected_candidate"):
                decision.reasoner_metadata["selected_candidate"] = selected_candidate_payload(
                    "frontier",
                    decision.target_id,
                    self.context.world,
                    semantic_candidates,
                    frontiers,
                )
            decision.reasoner_metadata.setdefault(
                "candidate_frontiers",
                candidate_frontiers_payload(frontiers, self.context.world, limit=max(1, len(frontiers))),
            )
        except Exception as exc:
            decision = self.context.controller._decision_from_frontier(frontiers[0])
            decision.reasoner_metadata = {
                "reasoner": "btgen_primitive_executor",
                "used_fallback": True,
                "error": str(exc),
                "selected_candidate": selected_candidate_payload(
                    "frontier",
                    decision.target_id,
                    self.context.world,
                    semantic_candidates,
                    frontiers,
                ),
                "candidate_frontiers": candidate_frontiers_payload(frontiers, self.context.world, limit=max(1, len(frontiers))),
            }
        previous_decision = self.context.blackboard.get("selected_decision")
        new_selection = not (
            isinstance(previous_decision, SearchDecision)
            and previous_decision.target_type == decision.target_type
            and previous_decision.target_id == decision.target_id
        )
        self.context.world.record_decision(decision.as_dict())
        if new_selection:
            self.context.world.record_goal_attempt((decision.goal.x, decision.goal.y))
        selected_frontier = next((item for item in frontiers if item.id == decision.target_id), frontiers[0])
        self.context.blackboard["selected_frontier"] = selected_frontier
        self.context.blackboard["selected_decision"] = decision
        self.context.blackboard["selected_goal"] = decision.goal
        self.context.blackboard["selected_view_goal"] = decision.goal
        return SUCCESS, ("selected frontier %s" if new_selection else "refreshed frontier %s") % decision.target_id

    def _handle_UpdateWorldModel(self, _attrs: Dict[str, str]):
        last = self.context.blackboard.get("last_update_world_model_at", 0.0)
        now = time.time()
        self.context.blackboard["last_update_world_model_at"] = now
        if last <= 0.0:
            return RUNNING, "waiting for ROS world model updates after exploration step"
        decision = self.context.blackboard.get("selected_decision")
        verification = self.context.blackboard.get("verification") or {}
        if isinstance(decision, SearchDecision) and decision.target_type == "frontier" and not verification.get("found"):
            return RUNNING, "world model updated; target is still unverified, continue exploration/reasoning"
        return SUCCESS, "world model update wait completed"

    def _handle_InspectTarget(self, attrs: Dict[str, str]):
        target = attrs.get("target") or self.context.blackboard.get("current_target") or self.context.goal_text
        verification = self.context.verifier.verify(
            goal=str(target),
            images=self.context.image_provider(),
            context=self.context.world.summary(max_frontiers=5, max_objects=8),
        )
        data = verification.as_dict()
        self.context.blackboard["verification"] = data
        decision = self.context.blackboard.get("selected_decision")
        if not verification.found and isinstance(decision, SearchDecision) and decision.target_type == "object":
            self.context.world.mark_object_rejected(decision.target_id)
            self.context.controller.mark_goal_failed(decision)
            self.context.blackboard["last_rejected_object"] = {
                "id": decision.target_id,
                "reason": data.get("reason", "target not verified"),
                "time": time.time(),
            }
            self.context.blackboard["rejected_objects"] = list(self.context.world.history.rejected_objects)
        return (SUCCESS, data.get("reason", "target inspected")) if verification.found else (FAILURE, data.get("reason", "target not verified"))

    def _handle_TargetVerified(self, _attrs: Dict[str, str]):
        verification = self.context.blackboard.get("verification") or {}
        decision = self.context.blackboard.get("selected_decision")
        if verification.get("found"):
            if isinstance(decision, SearchDecision) and decision.target_type == "object":
                self.context.world.mark_object_verified(decision.target_id)
            self.context.blackboard["task_completed"] = {
                "status": "success",
                "reason": verification.get("reason", "target verified"),
                "target": self.context.blackboard.get("current_target") or self.context.goal_text,
                "time": time.time(),
            }
            return SUCCESS, "target verified"
        return FAILURE, "target not verified"

    def _handle_FireExtinguished(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("verify_fire_extinguished", attrs)

    def _handle_TaskDone(self, attrs: Dict[str, str]):
        verification = self.context.blackboard.get("task_done_verification")
        if isinstance(verification, dict) and verification.get("status") == "success":
            self.context.blackboard["task_completed"] = {
                "status": "success",
                "reason": verification.get("reason", "task completion verified"),
                "target": self.context.blackboard.get("current_target") or self.context.goal_text,
                "time": time.time(),
            }
            return SUCCESS, "task completion verified"
        return self._virtual_or_blocked("verify_task_done", attrs)

    def _handle_TaskExecutable(self, _attrs: Dict[str, str]):
        return SUCCESS, "task execution delegated to capability registry"

    def _handle_FireRiskAcceptable(self, _attrs: Dict[str, str]):
        return SUCCESS, "fire risk accepted for demo-level execution"

    def _handle_ExtinguisherSecured(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("extinguisher_secured", attrs)

    def _handle_AskClarification(self, attrs: Dict[str, str]):
        missing = attrs.get("missing") or "unspecified"
        self.context.blackboard["clarification"] = {"missing": missing}
        return FAILURE, "clarification required: %s" % missing

    def _handle_ReportResult(self, _attrs: Dict[str, str]):
        self.context.blackboard["report"] = {
            "status": "completed",
            "physical_action_executed": bool(self.context.blackboard.get("real_skill_executed", False)),
            "virtual_actions": list(self.context.blackboard.get("virtual_actions") or []),
        }
        return SUCCESS, "task result reported"

    def _handle_ReportFailure(self, _attrs: Dict[str, str]):
        self.context.blackboard["report"] = {"status": "failed", "reason": self.last_reason}
        return FAILURE, "task failure reported"

    def _handle_RaiseFireAlert(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("raise_fire_alert", attrs)

    def _handle_PickExtinguisher(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("pick_extinguisher", attrs)

    def _handle_DischargeExtinguisher(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("discharge_extinguisher", attrs)

    def _handle_ReturnExtinguisher(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("return_extinguisher", attrs)

    def _handle_EvacuateAndAlert(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("evacuate_and_alert", attrs)

    def _handle_DecomposeTask(self, attrs: Dict[str, str]):
        task = attrs.get("task") or self.context.blackboard.get("instruction") or self.context.goal_text
        self.context.blackboard["decomposed_task"] = str(task)
        return SUCCESS, "task decomposed"

    def _handle_InferRequiredResources(self, _attrs: Dict[str, str]):
        return SUCCESS, "required resources inferred by BT planner"

    def _handle_ResolveResourceCandidates(self, _attrs: Dict[str, str]):
        self.context.blackboard["resource_candidates"] = list(self.context.blackboard.get("semantic_candidates") or [])
        return SUCCESS, "resource candidates resolved"

    def _handle_PrepareResources(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("prepare_resources", attrs)

    def _handle_ResolveTaskTarget(self, _attrs: Dict[str, str]):
        return SUCCESS, "task target resolved by BT planner"

    def _handle_AssessTaskSafety(self, _attrs: Dict[str, str]):
        return SUCCESS, "task safety accepted for configured execution mode"

    def _handle_ExecuteTaskSkill(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked(attrs.get("skill") or "generic_skill", attrs)

    def _handle_VerifyTaskDone(self, attrs: Dict[str, str]):
        status, reason = self._virtual_or_blocked("verify_task_done", attrs)
        if status == SUCCESS:
            self.context.blackboard["task_done_verification"] = {
                "status": "success",
                "reason": reason,
                "target": self.context.blackboard.get("current_target") or self.context.goal_text,
                "time": time.time(),
            }
            self.context.blackboard["task_completed"] = {
                "status": "success",
                "reason": reason,
                "target": self.context.blackboard.get("current_target") or self.context.goal_text,
                "time": time.time(),
            }
        return status, reason

    def _handle_CleanupTask(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("cleanup_task", attrs)

    def _handle_EscalateToHuman(self, attrs: Dict[str, str]):
        return self._virtual_or_blocked("escalate_to_human", attrs)

    def _handle_SearchFireSource(self, attrs: Dict[str, str]):
        self.context.blackboard["current_target"] = "fire"
        return self._handle_QuerySemanticCandidates({"category": "fire"})

    def _handle_SetTaskMemory(self, attrs: Dict[str, str]):
        key = attrs.get("key")
        if not key:
            return FAILURE, "SetTaskMemory missing key"
        self.context.blackboard[str(key)] = attrs.get("value", "")
        return SUCCESS, "task memory set"

    def _virtual_or_blocked(self, skill: str, attrs: Dict[str, str]):
        mode = str(self.config.virtual_skill_mode or "virtual_success")
        payload = {"skill": skill, "attrs": dict(attrs), "mode": mode, "time": time.time()}
        self.context.blackboard.setdefault("virtual_actions", []).append(payload)
        if mode in {"virtual_success", "demo_success", "assume_success"}:
            return SUCCESS, "virtual skill completed: %s" % skill
        if mode in {"virtual_failure", "blocked"}:
            return FAILURE, "skill not available: %s" % skill
        return SUCCESS, "virtual skill recorded: %s" % skill


def resolve_goal_reference(goal_ref: str, blackboard: Dict[str, Any]) -> Optional[NavigationGoal]:
    value = blackboard.get(goal_ref)
    if isinstance(value, NavigationGoal):
        return value
    if goal_ref == "selected_view_goal":
        value = blackboard.get("selected_view_goal") or blackboard.get("selected_goal")
    elif goal_ref == "selected_frontier":
        decision = blackboard.get("selected_decision")
        value = decision.goal if isinstance(decision, SearchDecision) else blackboard.get("selected_goal")
    elif goal_ref == "selected_goal":
        value = blackboard.get("selected_goal")
    if isinstance(value, NavigationGoal):
        return value
    return None


def navigation_running(nav: Optional[Dict[str, Any]]) -> bool:
    if not nav:
        return False
    status = str(nav.get("status", "")).lower()
    result = str(nav.get("result", "")).lower()
    return status in {"sent_to_move_base", "pending", "active", "navigation_in_progress"} or result in {"pending", "active"}


def navigation_failed(nav: Optional[Dict[str, Any]]) -> bool:
    if not nav:
        return False
    status = str(nav.get("status", "")).lower()
    result = str(nav.get("result", "")).lower()
    return any(token in status for token in ["fail", "abort", "reject", "timeout"]) or result in {
        "timeout",
        "aborted",
        "rejected",
        "failed",
        "lost",
        "preempted",
        "recalled",
    }


def navigation_succeeded(nav: Optional[Dict[str, Any]]) -> bool:
    if not nav:
        return False
    if navigation_running(nav) or navigation_failed(nav):
        return False
    result = str(nav.get("result", "")).lower()
    status = str(nav.get("status", "")).lower()
    return result in {"succeeded", "success", "dry_run"} or status in {"navigation_finished", "dry_run"}


def same_navigation_goal(nav: Optional[Dict[str, Any]], goal_ref: str, goal: NavigationGoal) -> bool:
    if not nav:
        return False
    if str(nav.get("goal_ref") or "") != str(goal_ref):
        return False
    old = nav.get("goal")
    if not isinstance(old, dict):
        return False
    try:
        return (
            str(old.get("frame_id") or "world") == goal.frame_id
            and abs(float(old.get("x", 0.0)) - goal.x) < 1e-3
            and abs(float(old.get("y", 0.0)) - goal.y) < 1e-3
            and abs(float(old.get("yaw", 0.0)) - goal.yaw) < 1e-3
        )
    except (TypeError, ValueError):
        return False


def public_blackboard(blackboard: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for key, value in blackboard.items():
        if key in {"semantic_candidates", "frontiers"}:
            out[key + "_count"] = len(value or [])
        elif key in {"selected_goal", "selected_view_goal"} and isinstance(value, NavigationGoal):
            out[key] = value.as_dict()
        elif key == "selected_decision" and isinstance(value, SearchDecision):
            out[key] = value.as_dict()
        elif key == "remembered_poses":
            out[key] = {name: {"x": pose.x, "y": pose.y, "yaw": pose.yaw} for name, pose in value.items()}
        elif key in {
            "navigation",
            "verification",
            "report",
            "clarification",
            "virtual_actions",
            "task_done_verification",
            "current_target",
            "last_rejected_object",
            "rejected_objects",
            "task_completed",
        }:
            out[key] = value
        elif key == "selected_frontier" and hasattr(value, "id"):
            out[key] = {
                "id": value.id,
                "position": list(value.centroid_world),
                "information_gain": value.information_gain,
                "travel_cost": value.travel_cost,
                "risk_score": value.risk_score,
                "semantic_score": value.semantic_score,
                "score": value.score,
                "semantic_score_reason": value.semantic_reason,
                "nearby_semantic_evidence": list(value.semantic_evidence),
            }
    return out


def task_completion_payload(status: str, blackboard: Dict[str, Any]) -> Dict[str, Any]:
    virtual_actions = list(blackboard.get("virtual_actions") or [])
    explicit_completion = blackboard.get("task_completed") if isinstance(blackboard.get("task_completed"), dict) else {}
    completed = status == SUCCESS or explicit_completion.get("status") == "success"
    return {
        "status": "completed" if completed else "running" if status == RUNNING else "failed",
        "world_model_verified": bool(explicit_completion),
        "completion_reason": explicit_completion.get("reason", ""),
        "physical_action_executed": bool(blackboard.get("real_skill_executed", False)),
        "virtual_action_count": len(virtual_actions),
        "virtual_actions": virtual_actions[-8:],
    }
