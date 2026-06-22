#!/usr/bin/env python3
"""ROS1 autonomous semantic search node for the current Gazebo runtime.

The node consumes the lightweight occupancy map, ConceptGraph semantic objects,
and QQ/OpenClaw instructions. It starts patrol only after the task is confirmed
complete by the world model or verifier.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import rospy
import yaml
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKTREE_ROOT = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))
WORKTREE_OFFICE_WS = WORKTREE_ROOT / "workspaces" / "gazebo_office_validation"
EXTERNAL_DEPS_ROOT = Path(os.environ.get("EXTERNAL_DEPS_ROOT", WORKTREE_ROOT / "deps"))

from semantic_lio_fusion.navigation.conceptgraph_reasoning import (
    ConceptGraphFeatureScorer,
    conceptgraph_status_payload,
)
from semantic_lio_fusion.navigation.frontier import FrontierExplorer
from semantic_lio_fusion.navigation.llm_client import OpenAICompatibleChatClient
from semantic_lio_fusion.navigation.reasoner import (
    ConceptGraphNativeReasoner,
    ConceptGraphNativeVisualReasoner,
    ConceptGraphSceneGraphPlanner,
    LLMCandidateReasoner,
    RuleBasedReasoner,
    VisualCandidateReasoner,
    candidate_frontiers_payload,
)
from semantic_lio_fusion.navigation.ros_adapters import (
    ROS1LatestImageProvider,
    ROS1MoveBaseAdapter,
    ROS1WorldModelBridge,
)
from semantic_lio_fusion.navigation.search_controller import SearchController, SearchStateMachine
from semantic_lio_fusion.navigation.search_logging import SearchRunLogger
from semantic_lio_fusion.navigation.semantic_map import SemanticMap
from semantic_lio_fusion.navigation.target_verifier import NoopTargetVerifier, TextLLMTargetVerifier, VLMTargetVerifier
from semantic_lio_fusion.navigation.world_model import WorldModel
from semantic_lio_fusion.tasks import (
    BTGenPlannerConfig,
    BehaviorTreeExecutor,
    PrimitiveContext,
    PrimitiveExecutorConfig,
    TaskExecutionConfig,
    TaskExecutionStateMachine,
    parse_instruction,
    plan_with_btgen,
)
from semantic_lio_fusion.tasks.instruction_planner import parse_instruction_with_llm


def main() -> None:
    rospy.init_node("semantic_lio_fusion_autonomous_search", anonymous=False)

    config_path = Path(
        rospy.get_param(
            "~config",
            str(ROOT / "config" / "autonomous_search.yaml"),
        )
    )
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    apply_runtime_overrides(cfg)

    instruction = str(rospy.get_param("~instruction", "")).strip()
    task_plan = None
    bt_plan = None
    bt_executor = None
    goal = rospy.get_param("~goal", cfg.get("goal", "printer"))
    wait_for_runtime_instruction = parse_bool(
        rospy.get_param("~wait_for_runtime_instruction", not bool(instruction))
    )
    idle_until_instruction = bool(wait_for_runtime_instruction and not instruction)
    if idle_until_instruction:
        goal = ""
    if task_plan is not None:
        goal = task_plan.target_category
    rate_hz = float(rospy.get_param("~rate_hz", cfg.get("rate_hz", 0.2)))
    execute = parse_bool(rospy.get_param("~execute", cfg.get("execute", False)))
    wait_for_result = parse_bool(rospy.get_param("~wait_for_result", cfg.get("wait_for_result", True)))
    verify_after_object_navigation = parse_bool(
        rospy.get_param(
            "~verify_after_object_navigation",
            cfg.get("verify_after_object_navigation", False),
        )
    )

    topics = cfg.get("topics", {})
    occupancy_topic = rospy.get_param(
        "~occupancy_topic",
        topics.get("occupancy", "/semantic_lio_fusion/lio_occupancy_grid"),
    )
    odom_topic = rospy.get_param("~odom_topic", topics.get("odom", "/smart_car/odom"))
    marker_topic = rospy.get_param(
        "~marker_topic",
        topics.get("object_markers", "/semantic_lio_fusion/object_markers"),
    )
    semantic_json_topic = rospy.get_param(
        "~semantic_json_topic",
        topics.get("semantic_objects", "/semantic_lio_fusion/semantic_objects"),
    )
    rgb_topic = rospy.get_param("~rgb_topic", topics.get("rgb", "/smart_car/depth_camera/rgb/image_raw"))
    decision_topic = rospy.get_param(
        "~decision_topic",
        topics.get("decision", "/semantic_lio_fusion/search_decision"),
    )
    status_topic = rospy.get_param(
        "~status_topic",
        topics.get("status", "/semantic_lio_fusion/search_status"),
    )
    search_markers_topic = rospy.get_param(
        "~search_markers_topic",
        topics.get("search_markers", "/semantic_lio_fusion/search_markers"),
    )
    task_plan_topic = rospy.get_param("~task_plan_topic", "/semantic_lio_fusion/task_plan")
    qqbot_instruction_topic = rospy.get_param(
        "~qqbot_instruction_topic",
        topics.get("qqbot_instruction", "/semantic_lio_fusion/qqbot_instruction"),
    )
    detections_topic = rospy.get_param(
        "~detections_topic",
        topics.get("detections", "/semantic_lio_fusion/online_semantic_observer/detections"),
    )
    use_marker_semantics = parse_bool(rospy.get_param("~use_marker_semantics", cfg.get("use_marker_semantics", True)))

    world = WorldModel()
    ROS1WorldModelBridge(
        world=world,
        occupancy_topic=occupancy_topic,
        odom_topic=odom_topic,
        semantic_json_topic=semantic_json_topic,
        marker_topic=marker_topic,
        use_marker_semantics=use_marker_semantics,
    )
    image_provider = ROS1LatestImageProvider(rgb_topic)

    search_cfg = cfg.get("search", {})
    reasoner_type = str(cfg.get("reasoner", {}).get("type", "rule")).lower()
    conceptgraph_scorer = build_conceptgraph_scorer(cfg, force_enable=reasoner_type in {
        "conceptgraph",
        "conceptgraph_native",
        "conceptgraph_native_vlm",
        "conceptgraph_native_visual",
        "native_conceptgraph",
        "conceptgraph_neural",
    })
    explorer = FrontierExplorer(
        **search_cfg.get("frontier", {}),
        conceptgraph_scorer=conceptgraph_scorer,
        goal_text=str(goal),
    )
    semantic_map = SemanticMap(world, **search_cfg.get("semantic", {}), conceptgraph_scorer=conceptgraph_scorer)
    reasoner = build_reasoner(cfg, image_provider=image_provider.latest_images, conceptgraph_scorer=conceptgraph_scorer)
    move_base_timeout_sec = float(
        rospy.get_param(
            "~move_base_timeout_sec",
            cfg.get("move_base_timeout_sec", 120.0),
        )
    )
    adapter = ROS1MoveBaseAdapter(timeout_sec=move_base_timeout_sec) if execute else None
    controller = SearchController(
        world=world,
        explorer=explorer,
        semantic_map=semantic_map,
        reasoner=reasoner,
        adapter=adapter,
        **search_cfg.get("controller", {}),
    )
    verifier = build_verifier(cfg)
    btgen_cfg = build_btgen_planner_config(cfg)
    primitive_cfg = build_primitive_executor_config(cfg, execute=execute, wait_for_result=wait_for_result)
    def current_interrupt_target() -> str:
        if idle_until_instruction and not instruction and bt_executor is None and task_plan is None:
            return ""
        if bt_executor is not None:
            blackboard = getattr(bt_executor.context, "blackboard", {}) or {}
            current = str(blackboard.get("current_target") or "").strip()
            if current:
                return current
        if task_plan is not None:
            current = str(getattr(task_plan, "target_category", "") or "").strip()
            if current:
                return current
        if instruction:
            return instruction
        if wait_for_runtime_instruction:
            return ""
        return str(goal)

    interrupt_cfg = cfg.get("target_detection_interrupt", {})
    target_interrupt = TargetDetectionInterrupt(
        goal_provider=current_interrupt_target,
        enabled=parse_bool(rospy.get_param("~target_detection_interrupt", interrupt_cfg.get("enabled", True))),
        min_confidence=float(rospy.get_param("~target_detection_interrupt_min_confidence", interrupt_cfg.get("min_confidence", 0.50))),
        max_age_sec=float(rospy.get_param("~target_detection_interrupt_max_age_sec", interrupt_cfg.get("max_age_sec", 5.0))),
        latch_until_replan=parse_bool(
            rospy.get_param("~target_detection_interrupt_latch", interrupt_cfg.get("latch_until_replan", True))
        ),
    )
    rospy.Subscriber(detections_topic, String, target_interrupt.callback, queue_size=1)
    btgen_client = make_chat_client((cfg.get("btgen_planner") or {}).get("llm", (cfg.get("reasoner") or {}).get("llm", {})))
    replan_count = 0
    use_btgen = instruction and parse_bool(rospy.get_param("~use_btgen", (cfg.get("btgen_planner") or {}).get("enabled", True)))
    runtime_instruction = RuntimeInstructionBuffer(initial_instruction=instruction, initial_goal=str(goal))
    completion_latched = False
    rospy.Subscriber(qqbot_instruction_topic, String, runtime_instruction.callback, queue_size=5)
    if use_btgen:
        bt_plan = plan_with_btgen(
            instruction=instruction,
            world=world,
            client=btgen_client,
            config=btgen_cfg,
        )
        if not bt_plan.validation.get("ok", False):
            rospy.logwarn("BTGen plan validation failed; falling back to legacy task parser: %s", bt_plan.validation)
            task_plan = parse_instruction_with_llm(
                instruction,
                make_chat_client((cfg.get("reasoner") or {}).get("llm", {})),
            )
            bt_plan = None
        else:
            bt_executor = BehaviorTreeExecutor(
                xml_text=bt_plan.behavior_tree_xml,
                context=PrimitiveContext(
                    world=world,
                    controller=controller,
                    semantic_map=semantic_map,
                    explorer=explorer,
                    verifier=verifier,
                    image_provider=image_provider.latest_images,
                    goal_text=goal,
                    execute=execute,
                    wait_for_result=wait_for_result,
                ),
                config=primitive_cfg,
            )
    elif instruction:
        task_plan = parse_instruction_with_llm(
            instruction,
            make_chat_client((cfg.get("reasoner") or {}).get("llm", {})),
        )
    if task_plan is not None:
        goal = task_plan.target_category
        runtime_instruction.set_current(instruction or task_plan.instruction, str(goal))
    state_machine = None
    task_executor = None
    if bt_executor is None and not idle_until_instruction:
        state_machine = SearchStateMachine(
            controller=controller,
            goal=goal,
            verifier=verifier,
            image_provider=image_provider.latest_images,
            execute=execute,
            wait_for_result=wait_for_result,
            verify_after_object_navigation=verify_after_object_navigation,
        )
        task_executor = TaskExecutionStateMachine(
            search=state_machine,
            plan=task_plan,
            config=build_task_execution_config(cfg),
        )
    logger_cfg = cfg.get("logging", {})
    run_logger = SearchRunLogger(
        output_dir=str(rospy.get_param("~log_dir", logger_cfg.get("output_dir", ""))),
        enabled=parse_bool(rospy.get_param("~log_enabled", logger_cfg.get("enabled", True))),
    )

    decision_pub = rospy.Publisher(decision_topic, String, queue_size=5, latch=True)
    status_pub = rospy.Publisher(status_topic, String, queue_size=5, latch=True)
    search_marker_pub = rospy.Publisher(search_markers_topic, MarkerArray, queue_size=1, latch=True)
    task_plan_pub = rospy.Publisher(task_plan_topic, String, queue_size=1, latch=True)
    patrol_auto_starter = PatrolAutoStarter(cfg, default_odom_topic=odom_topic)
    rospy.on_shutdown(patrol_auto_starter.shutdown)
    if bt_plan is not None:
        task_plan_pub.publish(String(data=json.dumps(bt_plan.as_dict(), ensure_ascii=False)))
    elif task_plan is not None:
        task_plan_pub.publish(String(data=json.dumps(task_plan.as_dict(), ensure_ascii=False)))
    startup_status = {
        "stage": "WAIT_FOR_INSTRUCTION" if idle_until_instruction else "WAIT_FOR_MAP",
        "done": False,
        "execution": "waiting_for_runtime_instruction" if idle_until_instruction else "starting",
        "reason": "等待 QQ 指令后开始自主搜索与巡检流程" if idle_until_instruction else "等待世界模型首帧事实后开始执行",
        "task_execution": {
            "behavior_tree_id": "btgen_runtime_tree" if bt_executor is not None else "search_unknown_target",
            "active_node": "WaitForInstruction" if idle_until_instruction else "WorldModelReady",
            "node_trace_tail": [],
            "blackboard": {
                "current_target": str(goal),
                "semantic_candidates_count": 0,
                "frontiers_count": 0,
            },
            "task_completion": {
                "status": "running",
                "world_model_verified": False,
                "completion_reason": "",
            },
        },
        "task_plan": bt_plan.as_dict() if bt_plan is not None else task_plan.as_dict() if task_plan is not None else {},
        "auto_patrol": patrol_auto_starter.status(),
    }
    decision_pub.publish(String(data=json.dumps(startup_status, ensure_ascii=False)))
    status_pub.publish(String(data=json.dumps(compact_status(startup_status), ensure_ascii=False)))
    search_marker_pub.publish(clear_search_markers())
    rate = rospy.Rate(rate_hz)

    rospy.loginfo(
        "semantic_lio_fusion autonomous search started: instruction=%s goal=%s execute=%s wait_for_runtime_instruction=%s occupancy=%s odom=%s markers=%s",
        instruction,
        goal,
        execute,
        wait_for_runtime_instruction,
        occupancy_topic,
        odom_topic,
        search_markers_topic,
    )

    while not rospy.is_shutdown():
        try:
            pending_instruction = runtime_instruction.pop_pending()
            if pending_instruction:
                if adapter is not None:
                    try:
                        adapter.stop()
                    except Exception:
                        pass
                target_interrupt.clear()
                instruction = pending_instruction.get("instruction", "")
                use_btgen = bool(instruction) and parse_bool(rospy.get_param("~use_btgen", (cfg.get("btgen_planner") or {}).get("enabled", True)))
                task_plan = None
                bt_plan = None
                bt_executor = None
                state_machine = None
                task_executor = None
                replan_count = 0
                completion_latched = False
                patrol_auto_starter.reset_for_new_task(instruction=instruction, goal=str(goal), stop_running=True)
                if use_btgen:
                    bt_plan = plan_with_btgen(
                        instruction=instruction,
                        world=world,
                        client=btgen_client,
                        config=btgen_cfg,
                    )
                    if not bt_plan.validation.get("ok", False):
                        rospy.logwarn("QQBot BTGen plan validation failed; falling back to legacy task parser: %s", bt_plan.validation)
                        task_plan = parse_instruction_with_llm(
                            instruction,
                            make_chat_client((cfg.get("reasoner") or {}).get("llm", {})),
                        )
                        bt_plan = None
                    else:
                        goal = target_from_bt_plan_or_goal(bt_plan, str(goal))
                        bt_executor = BehaviorTreeExecutor(
                            xml_text=bt_plan.behavior_tree_xml,
                            context=PrimitiveContext(
                                world=world,
                                controller=controller,
                                semantic_map=semantic_map,
                                explorer=explorer,
                                verifier=verifier,
                                image_provider=image_provider.latest_images,
                                goal_text=goal,
                                execute=execute,
                                wait_for_result=wait_for_result,
                            ),
                            config=primitive_cfg,
                        )
                elif instruction:
                    task_plan = parse_instruction_with_llm(
                        instruction,
                        make_chat_client((cfg.get("reasoner") or {}).get("llm", {})),
                    )
                if task_plan is not None:
                    goal = task_plan.target_category
                if bt_executor is None:
                    state_machine = SearchStateMachine(
                        controller=controller,
                        goal=goal,
                        verifier=verifier,
                        image_provider=image_provider.latest_images,
                        execute=execute,
                        wait_for_result=wait_for_result,
                        verify_after_object_navigation=verify_after_object_navigation,
                    )
                    task_executor = TaskExecutionStateMachine(
                        search=state_machine,
                        plan=task_plan,
                        config=build_task_execution_config(cfg),
                    )
                runtime_instruction.set_current(instruction, str(goal))
                idle_until_instruction = False
                plan_payload = bt_plan.as_dict() if bt_plan is not None else task_plan.as_dict() if task_plan is not None else {}
                if plan_payload:
                    task_plan_pub.publish(String(data=json.dumps(plan_payload, ensure_ascii=False)))
                replanned_status = runtime_instruction_status(
                    source_payload=pending_instruction,
                    instruction=instruction,
                    goal=str(goal),
                    plan_payload=plan_payload,
                    world=world,
                    bt_executor=bt_executor,
                )
                replanned_status["auto_patrol"] = patrol_auto_starter.status()
                decision_pub.publish(String(data=json.dumps(replanned_status, ensure_ascii=False)))
                status_pub.publish(String(data=json.dumps(compact_status(replanned_status), ensure_ascii=False)))
                search_marker_pub.publish(clear_search_markers())
                run_logger.write(replanned_status)
                rate.sleep()
                continue
            if idle_until_instruction and bt_executor is None and task_executor is None:
                waiting_status = {
                    "mode": "autonomous_search",
                    "stage": "WAIT_FOR_INSTRUCTION",
                    "done": False,
                    "execution": "waiting_for_runtime_instruction",
                    "reason": "系统已启动，等待 QQ 指令触发完整搜索与巡检流程",
                    "world_summary": world.summary(),
                    "task_execution": {
                        "behavior_tree_id": "search_unknown_target",
                        "active_node": "WaitForInstruction",
                        "completed_nodes": [],
                        "node_trace_tail": [],
                        "blackboard": {
                            "current_target": "",
                            "semantic_candidates_count": 0,
                            "frontiers_count": len(getattr(world, "frontiers", []) or []),
                        },
                        "task_completion": {
                            "status": "waiting_for_instruction",
                            "world_model_verified": False,
                            "completion_reason": "",
                        },
                    },
                    "qqbot_instruction": {
                        "topic": qqbot_instruction_topic,
                        "awaiting_runtime_instruction": True,
                    },
                    "auto_patrol": patrol_auto_starter.status(),
                }
                decision_pub.publish(String(data=json.dumps(waiting_status, ensure_ascii=False)))
                status_pub.publish(String(data=json.dumps(compact_status(waiting_status), ensure_ascii=False)))
                search_marker_pub.publish(clear_search_markers())
                rate.sleep()
                continue
            if completion_latched:
                rate.sleep()
                continue
            semantic_interrupt = None
            if str(goal).strip():
                semantic_interrupt = semantic_goal_completion_interrupt(world, str(goal))
            if semantic_interrupt:
                if adapter is not None:
                    try:
                        adapter.stop()
                    except Exception as exc:
                        semantic_interrupt["cancel_error"] = str(exc)
                result = target_interrupt_payload(semantic_interrupt, world)
                result["auto_patrol"] = patrol_auto_starter.maybe_start(
                    result,
                    instruction=instruction,
                    goal=str(goal),
                )
                decision_pub.publish(String(data=json.dumps(result, ensure_ascii=False)))
                status_pub.publish(String(data=json.dumps(compact_status(result), ensure_ascii=False)))
                search_marker_pub.publish(search_markers_for_result(result))
                completion = task_completion_from_result(result)
                auto_patrol_status = result.get("auto_patrol") if isinstance(result.get("auto_patrol"), dict) else {}
                if str(completion.get("status") or "").strip().lower() == "completed" or auto_patrol_status.get("running"):
                    completion_latched = True
                    target_interrupt.clear()
                run_logger.write(result)
                rate.sleep()
                continue
            interrupt = target_interrupt.active_interrupt()
            if interrupt:
                if adapter is not None:
                    try:
                        adapter.stop()
                    except Exception as exc:
                        interrupt["cancel_error"] = str(exc)
                result = target_interrupt_payload(interrupt, world)
                result["auto_patrol"] = patrol_auto_starter.maybe_start(
                    result,
                    instruction=instruction,
                    goal=str(goal),
                )
                decision_pub.publish(String(data=json.dumps(result, ensure_ascii=False)))
                status_pub.publish(String(data=json.dumps(compact_status(result), ensure_ascii=False)))
                search_marker_pub.publish(search_markers_for_result(result))
                completion = task_completion_from_result(result)
                auto_patrol_status = result.get("auto_patrol") if isinstance(result.get("auto_patrol"), dict) else {}
                if str(completion.get("status") or "").strip().lower() == "completed" or auto_patrol_status.get("running"):
                    completion_latched = True
                    target_interrupt.clear()
                run_logger.write(result)
                rate.sleep()
                continue
            if bt_executor is not None:
                result = bt_executor.tick()
                if (
                    result.get("done")
                    and result.get("stage") == "FAILURE"
                    and primitive_cfg.allow_replan
                    and replan_count < primitive_cfg.max_replans
                ):
                    replan_count += 1
                    new_bt_plan = plan_with_btgen(
                        instruction=instruction,
                        world=world,
                        client=btgen_client,
                        config=btgen_cfg,
                        failure_context={
                            "replan_count": replan_count,
                            "failed_result": compact_failure_context(result),
                        },
                    )
                    if new_bt_plan.validation.get("ok", False):
                        rospy.loginfo("BTGen replanned after failure, attempt=%d", replan_count)
                        bt_plan = new_bt_plan
                        task_plan_pub.publish(String(data=json.dumps(bt_plan.as_dict(), ensure_ascii=False)))
                        bt_executor = BehaviorTreeExecutor(
                            xml_text=bt_plan.behavior_tree_xml,
                            context=PrimitiveContext(
                                world=world,
                                controller=controller,
                                semantic_map=semantic_map,
                                explorer=explorer,
                                verifier=verifier,
                                image_provider=image_provider.latest_images,
                                goal_text=goal,
                                execute=execute,
                                wait_for_result=wait_for_result,
                            ),
                            config=primitive_cfg,
                        )
                        result = bt_executor.tick()
                    else:
                        result["replan"] = {
                            "attempt": replan_count,
                            "ok": False,
                            "validation": new_bt_plan.validation,
                        }
                if bt_plan is not None:
                    result["task_plan"] = bt_plan.as_dict()
            else:
                result = task_executor.tick()
            if task_plan is not None:
                result["task_plan"] = task_plan.as_dict()
            result["auto_patrol"] = patrol_auto_starter.maybe_start(
                result,
                instruction=instruction,
                goal=str(goal),
            )
            decision_pub.publish(String(data=json.dumps(result, ensure_ascii=False)))
            status_pub.publish(String(data=json.dumps(compact_status(result), ensure_ascii=False)))
            search_marker_pub.publish(search_markers_for_result(result))
            completion = task_completion_from_result(result)
            auto_patrol_status = result.get("auto_patrol") if isinstance(result.get("auto_patrol"), dict) else {}
            if str(completion.get("status") or "").strip().lower() == "completed" or auto_patrol_status.get("running"):
                completion_latched = True
            run_logger.write(result)
        except Exception as exc:
            payload = {
                "mode": "autonomous_search",
                "stage": "ERROR",
                "done": False,
                "execution": "error",
                "error": str(exc),
                "world_summary": world.summary(),
                "auto_patrol": patrol_auto_starter.status(),
            }
            decision_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
            status_pub.publish(String(data=json.dumps({"stage": "ERROR", "error": str(exc)}, ensure_ascii=False)))
            search_marker_pub.publish(error_markers(str(exc)))
            run_logger.write(payload)
        rate.sleep()


def compact_status(result: dict) -> dict:
    decision = result.get("decision") or {}
    goal = decision.get("goal") or {}
    task_execution = result.get("task_execution") or {}
    reasoner = decision.get("reasoner") or {}
    task_completion = task_execution.get("task_completion") if isinstance(task_execution.get("task_completion"), dict) else {}
    blackboard = task_execution.get("blackboard") if isinstance(task_execution.get("blackboard"), dict) else {}
    selected_decision = blackboard.get("selected_decision") if isinstance(blackboard.get("selected_decision"), dict) else {}
    if not decision and selected_decision:
        decision = selected_decision
        goal = decision.get("goal") or {}
        reasoner = decision.get("reasoner") or reasoner
    payload = {
        "stage": result.get("stage"),
        "done": result.get("done"),
        "execution": result.get("execution"),
        "reason": result.get("reason"),
        "active_node": task_execution.get("active_node"),
        "behavior_tree_id": task_execution.get("behavior_tree_id"),
        "failure_counts": task_execution.get("failure_counts"),
        "node_trace_tail": task_execution.get("node_trace_tail", [])[-12:],
        "blackboard": compact_blackboard_for_status(blackboard),
        "task_completion": task_completion,
        "world_model_verified": task_completion.get("world_model_verified"),
        "target_type": decision.get("target_type"),
        "target_id": decision.get("target_id"),
        "reasoner": reasoner,
        "navigation": result.get("navigation") or blackboard.get("navigation"),
        "verification": result.get("verification") or blackboard.get("verification"),
        "interrupt": result.get("interrupt"),
        "awaiting_decision": result.get("awaiting_decision"),
        "auto_patrol": result.get("auto_patrol"),
        "goal": {
            "frame_id": goal.get("frame_id"),
            "x": goal.get("x"),
            "y": goal.get("y"),
            "yaw": goal.get("yaw"),
        } if goal else None,
    }
    payload["task_execution"] = {
        "behavior_tree_id": payload.get("behavior_tree_id"),
        "active_node": payload.get("active_node"),
        "failure_counts": payload.get("failure_counts"),
        "node_trace_tail": payload.get("node_trace_tail", []),
        "blackboard": payload.get("blackboard", {}),
        "task_completion": task_completion,
    }
    if "task_plan" in result:
        plan = result.get("task_plan")
        payload["task_plan"] = compact_task_plan_for_status(plan if isinstance(plan, dict) else {})
    return payload


class PatrolAutoStarter:
    """Start the existing patrol executor after a task is truly confirmed."""

    def __init__(self, cfg: dict, default_odom_topic: str = "/smart_car/odom") -> None:
        patrol_cfg = cfg.get("auto_patrol", {}) if isinstance(cfg.get("auto_patrol", {}), dict) else {}
        self.enabled = parse_bool(rospy.get_param("~auto_patrol_enabled", patrol_cfg.get("enabled", True)))
        self.require_world_model_verified = parse_bool(
            rospy.get_param(
                "~auto_patrol_require_world_model_verified",
                patrol_cfg.get("require_world_model_verified", True),
            )
        )
        self.require_search_execution = parse_bool(
            rospy.get_param("~auto_patrol_require_search_execution", patrol_cfg.get("require_search_execution", True))
        )
        self.route = Path(
            rospy.get_param(
                "~auto_patrol_route",
                patrol_cfg.get(
                    "route",
                    str(WORKTREE_OFFICE_WS / "planning" / "office_patrol_route_move_base_executable.yaml"),
                ),
            )
        )
        self.mode = str(rospy.get_param("~auto_patrol_mode", patrol_cfg.get("mode", "auto")))
        self.cmd_vel_topic = str(
            rospy.get_param("~auto_patrol_cmd_vel_topic", patrol_cfg.get("cmd_vel_topic", "/smart_car/cmd_vel"))
        )
        self.odom_topic = str(
            rospy.get_param("~auto_patrol_odom_topic", patrol_cfg.get("odom_topic", default_odom_topic))
        )
        self.status_topic = str(
            rospy.get_param(
                "~auto_patrol_status_topic",
                patrol_cfg.get("status_topic", "/semantic_map/patrol_execution_status"),
            )
        )
        self.active_goal_topic = str(
            rospy.get_param(
                "~auto_patrol_active_goal_topic",
                patrol_cfg.get("active_goal_topic", "/semantic_map/active_patrol_goal"),
            )
        )
        self.goal_timeout = float(rospy.get_param("~auto_patrol_goal_timeout", patrol_cfg.get("goal_timeout", 160.0)))
        self.goal_tolerance = float(
            rospy.get_param("~auto_patrol_goal_tolerance", patrol_cfg.get("goal_tolerance", 0.55))
        )
        self.yaw_tolerance = float(rospy.get_param("~auto_patrol_yaw_tolerance", patrol_cfg.get("yaw_tolerance", 0.25)))
        self.dwell_scale = float(rospy.get_param("~auto_patrol_dwell_scale", patrol_cfg.get("dwell_scale", 1.0)))
        self.linear_speed = float(rospy.get_param("~auto_patrol_linear_speed", patrol_cfg.get("linear_speed", 0.30)))
        self.angular_speed = float(rospy.get_param("~auto_patrol_angular_speed", patrol_cfg.get("angular_speed", 0.80)))
        self.control_rate = float(rospy.get_param("~auto_patrol_control_rate", patrol_cfg.get("control_rate", 20.0)))
        self.start_index = int(rospy.get_param("~auto_patrol_start_index", patrol_cfg.get("start_index", 0)))
        self.max_goals = int(rospy.get_param("~auto_patrol_max_goals", patrol_cfg.get("max_goals", 0)))
        self.avoid_duplicate_executor = parse_bool(
            rospy.get_param("~auto_patrol_avoid_duplicate_executor", patrol_cfg.get("avoid_duplicate_executor", True))
        )
        self.stop_on_new_task = parse_bool(
            rospy.get_param("~auto_patrol_stop_on_new_task", patrol_cfg.get("stop_on_new_task", True))
        )
        self.stop_on_shutdown = parse_bool(
            rospy.get_param("~auto_patrol_stop_on_shutdown", patrol_cfg.get("stop_on_shutdown", True))
        )
        self.log_dir = Path(
            rospy.get_param(
                "~auto_patrol_log_dir",
                patrol_cfg.get(
                    "log_dir",
                    str(WORKTREE_OFFICE_WS / "autonomous_search_logs" / "latest" / "auto_patrol"),
                ),
            )
        )
        self.process: Optional[subprocess.Popen] = None
        self.started_for_key = ""
        self.last_status: Dict[str, object] = {
            "enabled": self.enabled,
            "stage": "idle" if self.enabled else "disabled",
            "running": False,
            "route": str(self.route),
            "mode": self.mode,
            "odom_topic": self.odom_topic,
            "cmd_vel_topic": self.cmd_vel_topic,
        }

    def reset_for_new_task(self, instruction: str = "", goal: str = "", stop_running: bool = True) -> None:
        if stop_running and self.stop_on_new_task:
            self.stop("new runtime instruction received")
        self.started_for_key = ""
        self.last_status.update(
            {
                "stage": "idle" if self.enabled else "disabled",
                "running": False,
                "instruction": instruction,
                "goal": goal,
                "reason": "等待当前任务完成后自动进入巡检" if self.enabled else "auto patrol disabled",
                "pid": None,
                "task_key": "",
                "external_executor": "",
                "exit_code": None,
            }
        )

    def maybe_start(self, result: dict, instruction: str = "", goal: str = "") -> Dict[str, object]:
        self._refresh_process_status()
        if not self.enabled:
            self.last_status.update({"stage": "disabled", "running": False, "reason": "auto patrol disabled"})
            return self.status()
        ok, reason = self._completion_allows_patrol(result)
        if not ok:
            self.last_status.update(
                {
                    "stage": "waiting_for_task_completion",
                    "running": self._running(),
                    "reason": reason,
                    "instruction": instruction,
                    "goal": goal,
                    "pid": self.process.pid if self._running() and self.process is not None else None,
                    "external_executor": "",
                    "exit_code": None,
                }
            )
            return self.status()

        task_key = self._task_key(result, instruction, goal)
        if self.started_for_key == task_key:
            self.last_status.update(
                {
                    "stage": "running" if self._running() else self.last_status.get("stage", "started"),
                    "running": self._running(),
                    "reason": "patrol already started for this completed task",
                    "task_key": task_key,
                }
            )
            return self.status()
        if self.avoid_duplicate_executor:
            existing = self._existing_executor()
            if existing:
                self.started_for_key = task_key
                self.last_status.update(
                    {
                        "stage": "already_running",
                        "running": True,
                        "external_executor": existing,
                        "reason": "detected an existing patrol executor; not starting a duplicate",
                        "task_key": task_key,
                        "pid": None,
                        "exit_code": None,
                    }
                )
                return self.status()
        return self._start(result, instruction, goal, task_key)

    def status(self) -> Dict[str, object]:
        self._refresh_process_status()
        return dict(self.last_status)

    def shutdown(self) -> None:
        if self.stop_on_shutdown:
            self.stop("autonomous search node shutdown")

    def stop(self, reason: str = "") -> None:
        proc = self.process
        self.process = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            deadline = time.time() + 3.0
            while proc.poll() is None and time.time() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self.last_status.update({"stage": "stopped", "running": False, "reason": reason})

    def _completion_allows_patrol(self, result: dict) -> tuple:
        if self.require_search_execution and str(result.get("execution") or "") == "dry_run":
            return False, "任务仍是dry_run结果，不启动小车巡检"
        stage = str(result.get("stage") or "")
        done = bool(result.get("done"))
        if stage in {"FAILURE", "ERROR", "SEARCH_EXHAUSTED", "INTERRUPT_TARGET_DETECTED"}:
            return False, "任务未完成或正在等待顶层决策: %s" % stage
        completion = task_completion_from_result(result)
        if completion:
            if not done:
                return False, "已出现完成证据，但行为树/任务状态机尚未结束"
            if completion.get("status") != "completed":
                return False, "行为树任务尚未完成"
            if self.require_world_model_verified and not completion.get("world_model_verified"):
                return False, "任务完成还没有经过世界模型/感知确认"
            return True, completion.get("completion_reason") or "任务已由世界模型确认完成"
        if done and stage == "SUCCESS":
            verification = result.get("verification") if isinstance(result.get("verification"), dict) else {}
            if not self.require_world_model_verified or parse_bool(verification.get("found", False)):
                return True, verification.get("reason") or "旧搜索流程已验证目标成功"
            return False, "旧搜索流程SUCCESS缺少感知验证字段"
        return False, "等待任务终态与完成确认"

    def _start(self, result: dict, instruction: str, goal: str, task_key: str) -> Dict[str, object]:
        if not self.route.exists():
            self.started_for_key = task_key
            self.last_status.update(
                {
                    "stage": "start_failed",
                    "running": False,
                    "reason": "patrol route does not exist: %s" % self.route,
                    "task_key": task_key,
                }
            )
            rospy.logerr("auto patrol route missing: %s", self.route)
            return self.status()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / ("patrol_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
        cmd = [
            sys.executable,
            str(ROOT / "ros" / "scripts" / "execute_patrol_route.py"),
            "--route",
            str(self.route),
            "--mode",
            self.mode,
            "--cmd-vel-topic",
            self.cmd_vel_topic,
            "--odom-topic",
            self.odom_topic,
            "--status-topic",
            self.status_topic,
            "--active-goal-topic",
            self.active_goal_topic,
            "--start-index",
            str(self.start_index),
            "--max-goals",
            str(self.max_goals),
            "--goal-timeout",
            str(self.goal_timeout),
            "--goal-tolerance",
            str(self.goal_tolerance),
            "--yaw-tolerance",
            str(self.yaw_tolerance),
            "--dwell-scale",
            str(self.dwell_scale),
            "--linear-speed",
            str(self.linear_speed),
            "--angular-speed",
            str(self.angular_speed),
            "--control-rate",
            str(self.control_rate),
        ]
        try:
            log_file = log_path.open("a", encoding="utf-8")
            log_file.write("# auto patrol started after task completion\n")
            log_file.write(json.dumps({"instruction": instruction, "goal": goal, "task_key": task_key}, ensure_ascii=False) + "\n")
            log_file.flush()
            self.process = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            self.started_for_key = task_key
            completion_reason = self._completion_allows_patrol(result)[1]
            self.last_status.update(
                {
                    "stage": "started",
                    "running": True,
                    "pid": self.process.pid,
                    "task_key": task_key,
                    "instruction": instruction,
                    "goal": goal,
                    "reason": "任务确认完成，已自动启动小车巡检模式",
                    "trigger_reason": completion_reason,
                    "command": cmd,
                    "log_path": str(log_path),
                    "route": str(self.route),
                    "mode": self.mode,
                    "odom_topic": self.odom_topic,
                    "cmd_vel_topic": self.cmd_vel_topic,
                    "external_executor": "",
                    "exit_code": None,
                }
            )
            rospy.loginfo("auto patrol started after task completion: pid=%s route=%s", self.process.pid, self.route)
        except Exception as exc:
            self.started_for_key = task_key
            self.last_status.update(
                {
                    "stage": "start_failed",
                    "running": False,
                    "task_key": task_key,
                    "reason": "failed to start patrol: %s" % exc,
                    "command": cmd,
                    "route": str(self.route),
                }
            )
            rospy.logerr("failed to start auto patrol: %s", exc)
        return self.status()

    def _refresh_process_status(self) -> None:
        proc = self.process
        if proc is None:
            return
        code = proc.poll()
        if code is None:
            self.last_status.update({"running": True, "pid": proc.pid})
            if self.last_status.get("stage") == "started":
                self.last_status["stage"] = "running"
            return
        self.process = None
        self.last_status.update({"running": False, "exit_code": code, "stage": "exited" if code == 0 else "failed"})

    def _running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _existing_executor(self) -> str:
        try:
            proc = subprocess.run(
                ["pgrep", "-af", "execute_patrol_route.py"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except Exception:
            return ""
        current_pid = str(os.getpid())
        rows = []
        for line in (proc.stdout or "").splitlines():
            if not line.strip():
                continue
            if line.split(maxsplit=1)[0] == current_pid:
                continue
            if str(self.route) in line or "--route" in line:
                rows.append(line.strip())
        return "\n".join(rows[:5])

    def _task_key(self, result: dict, instruction: str, goal: str) -> str:
        completion = task_completion_from_result(result)
        decision = result.get("decision") if isinstance(result.get("decision"), dict) else {}
        target = completion.get("target") if completion else ""
        if not target:
            target = decision.get("target_id") or goal
        completed_at = completion.get("time") if completion else ""
        return "%s|%s|%s|%s" % (instruction, goal, target, completed_at)


def task_completion_from_result(result: dict) -> Dict[str, object]:
    task_execution = result.get("task_execution") if isinstance(result.get("task_execution"), dict) else {}
    completion = task_execution.get("task_completion") if isinstance(task_execution.get("task_completion"), dict) else {}
    return dict(completion)


def compact_blackboard_for_status(blackboard: dict) -> dict:
    allowed = {
        "current_target",
        "semantic_candidates_count",
        "frontiers_count",
        "selected_decision",
        "selected_goal",
        "selected_view_goal",
        "selected_frontier",
        "navigation",
        "verification",
        "rejected_objects",
        "last_rejected_object",
        "interrupt",
        "awaiting_decision",
        "task_completed",
    }
    out = {key: value for key, value in blackboard.items() if key in allowed}
    selected_frontier = out.get("selected_frontier")
    if isinstance(selected_frontier, dict):
        evidence = selected_frontier.get("nearby_semantic_evidence")
        if isinstance(evidence, list):
            selected_frontier = dict(selected_frontier)
            selected_frontier["nearby_semantic_evidence"] = evidence[:5]
            out["selected_frontier"] = selected_frontier
    selected_decision = out.get("selected_decision")
    if isinstance(selected_decision, dict) and isinstance(selected_decision.get("reasoner"), dict):
        selected_decision = dict(selected_decision)
        selected_decision["reasoner"] = compact_reasoner_for_status(selected_decision.get("reasoner") or {})
        out["selected_decision"] = selected_decision
    return out


def compact_reasoner_for_status(reasoner: dict) -> dict:
    out = dict(reasoner)
    candidates = out.get("candidate_frontiers")
    if isinstance(candidates, list):
        out["candidate_frontiers"] = candidates[:8]
    scenegraph = out.get("conceptgraph_scenegraph_planner")
    if isinstance(scenegraph, dict):
        scenegraph = dict(scenegraph)
        if isinstance(scenegraph.get("scene_description"), list):
            scenegraph["scene_description"] = scenegraph.get("scene_description", [])[:8]
        out["conceptgraph_scenegraph_planner"] = scenegraph
    request = out.get("request_payload")
    if isinstance(request, dict):
        request = dict(request)
        if isinstance(request.get("frontier_candidates"), list):
            request["frontier_candidates"] = request.get("frontier_candidates", [])[:8]
        if isinstance(request.get("object_candidates"), list):
            request["object_candidates"] = request.get("object_candidates", [])[:8]
        out["request_payload"] = request
    raw = out.get("raw_response")
    if isinstance(raw, str) and len(raw) > 1200:
        out["raw_response"] = raw[:1200] + "..."
    return out


def compact_task_plan_for_status(plan: dict) -> dict:
    if not plan:
        return {}
    context = plan.get("runtime_context")
    if isinstance(context, dict):
        context = dict(context)
        if isinstance(context.get("semantic_objects"), list):
            context["semantic_objects"] = context.get("semantic_objects", [])[:12]
        if isinstance(context.get("frontiers"), list):
            context["frontiers"] = context.get("frontiers", [])[:8]
    return {
        "instruction": plan.get("instruction"),
        "execution_mode": plan.get("execution_mode"),
        "behavior_tree_id": plan.get("behavior_tree_id"),
        "behavior_tree_xml": plan.get("behavior_tree_xml"),
        "planner_backend": plan.get("planner_backend"),
        "validation": plan.get("validation"),
        "runtime_context": context if isinstance(context, dict) else plan.get("runtime_context"),
        "fallback_reason": plan.get("fallback_reason"),
    }


class RuntimeInstructionBuffer:
    def __init__(self, initial_instruction: str = "", initial_goal: str = "") -> None:
        self.lock = threading.RLock()
        self.current_instruction = str(initial_instruction or "").strip()
        self.current_goal = str(initial_goal or "").strip()
        self.pending: Optional[Dict[str, object]] = None
        self.seen_keys = set()

    def set_current(self, instruction: str, goal: str) -> None:
        with self.lock:
            self.current_instruction = str(instruction or "").strip()
            self.current_goal = str(goal or "").strip()

    def callback(self, msg: String) -> None:
        payload = parse_instruction_message(msg.data)
        instruction = str(payload.get("instruction") or "").strip()
        if not instruction:
            return
        key = str(payload.get("message_id") or payload.get("id") or instruction)
        with self.lock:
            if key in self.seen_keys:
                return
            self.seen_keys.add(key)
            if len(self.seen_keys) > 500:
                self.seen_keys = set(list(self.seen_keys)[-300:])
            if instruction == self.current_instruction:
                return
            self.pending = dict(payload)
            self.pending["instruction"] = instruction
            self.pending["received_by_search_node_at"] = time.time()
        rospy.loginfo("queued runtime instruction from %s: %s", payload.get("source", "unknown"), instruction)

    def pop_pending(self) -> Optional[Dict[str, object]]:
        with self.lock:
            payload = self.pending
            self.pending = None
            return payload


def parse_instruction_message(raw: str) -> Dict[str, object]:
    text = str(raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except Exception:
        return {"instruction": text, "source": "ros_string"}
    if isinstance(data, dict):
        return data
    return {"instruction": str(data), "source": "ros_json_value"}


def target_from_bt_plan_or_goal(bt_plan, fallback_goal: str) -> str:
    if bt_plan is None:
        return str(fallback_goal or "")
    xml_text = str(getattr(bt_plan, "behavior_tree_xml", "") or "")
    for key in ("category", "target"):
        marker = key + '="'
        idx = xml_text.find(marker)
        if idx >= 0:
            start = idx + len(marker)
            end = xml_text.find('"', start)
            if end > start:
                value = xml_text[start:end].strip()
                if value:
                    return value
    return str(fallback_goal or getattr(bt_plan, "instruction", "") or "")


def runtime_instruction_status(
    source_payload: Dict[str, object],
    instruction: str,
    goal: str,
    plan_payload: Dict[str, object],
    world,
    bt_executor,
) -> dict:
    return {
        "mode": "autonomous_search",
        "stage": "RUNNING",
        "done": False,
        "execution": "runtime_instruction_replanned",
        "reason": "已接收 QQBot 模糊指令，停止旧目标并重新生成任务计划",
        "qqbot_instruction": {
            "instruction": instruction,
            "goal": goal,
            "source": source_payload.get("source"),
            "chat_id": source_payload.get("chat_id"),
            "message_id": source_payload.get("message_id"),
            "sender_id": source_payload.get("sender_id"),
            "trigger": source_payload.get("trigger"),
            "timestamp": source_payload.get("timestamp"),
        },
        "world_summary": world.summary() if world is not None else "",
        "task_plan": plan_payload,
        "task_execution": {
            "behavior_tree_id": "btgen_runtime_tree" if bt_executor is not None else "search_unknown_target",
            "active_node": "ParseInstruction",
            "completed_nodes": [],
            "node_trace_tail": [
                {
                    "time": time.time(),
                    "node": "ParseInstruction",
                    "status": "SUCCESS",
                    "reason": "QQBot instruction accepted: %s" % instruction,
                    "world_feedback": {"runtime_instruction": True},
                }
            ],
            "blackboard": {
                "current_target": goal,
                "semantic_candidates_count": 0,
                "frontiers_count": len(getattr(world, "frontiers", []) or []),
            },
            "task_completion": {
                "status": "running",
                "world_model_verified": False,
                "completion_reason": "",
            },
        },
    }


class TargetDetectionInterrupt:
    def __init__(
        self,
        goal_provider,
        enabled: bool = True,
        min_confidence: float = 0.50,
        max_age_sec: float = 5.0,
        latch_until_replan: bool = True,
    ) -> None:
        self.goal_provider = goal_provider
        self.enabled = bool(enabled)
        self.min_confidence = float(min_confidence)
        self.max_age_sec = float(max_age_sec)
        self.latch_until_replan = bool(latch_until_replan)
        self.lock = threading.RLock()
        self.last_interrupt: Optional[Dict[str, object]] = None

    def callback(self, msg: String) -> None:
        if not self.enabled:
            return
        try:
            payload = json.loads(msg.data or "{}")
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        target = str(self.goal_provider() or "").strip()
        if not target:
            return
        detections = payload.get("detections")
        if not isinstance(detections, list):
            return
        matched = None
        for det in detections:
            if not isinstance(det, dict):
                continue
            confidence = safe_float(det.get("confidence"), 0.0)
            if confidence < self.min_confidence:
                continue
            if detection_matches_target(det, target):
                matched = dict(det)
                matched["confidence"] = confidence
                break
        if matched is None:
            return
        interrupt = {
            "type": "TARGET_BBOX_DETECTED",
            "target": target,
            "detection": compact_detection(matched),
            "confidence": float(matched.get("confidence") or 0.0),
            "bbox": matched.get("bbox") or matched.get("box") or matched.get("bbox_2d"),
            "bbox_source": payload.get("bbox_source"),
            "backend": payload.get("live_detection_backend") or payload.get("perception_backend"),
            "stamp": payload.get("stamp"),
            "time": time.time(),
            "reason": "在线bbox已经识别到目标“%s”，中断当前探索/导航，等待顶层模型根据新证据重新决策" % target,
        }
        with self.lock:
            self.last_interrupt = interrupt

    def active_interrupt(self) -> Optional[Dict[str, object]]:
        if not self.enabled:
            return None
        with self.lock:
            if not self.last_interrupt:
                return None
            age = time.time() - float(self.last_interrupt.get("time") or 0.0)
            if not self.latch_until_replan and self.max_age_sec > 0.0 and age > self.max_age_sec:
                return None
            payload = dict(self.last_interrupt)
            payload["age_sec"] = age
            return payload

    def clear(self) -> None:
        with self.lock:
            self.last_interrupt = None


def compact_detection(det: Dict[str, object]) -> Dict[str, object]:
    return {
        "label": det.get("label") or det.get("class_name") or det.get("name") or "",
        "caption": det.get("caption") or "",
        "confidence": safe_float(det.get("confidence"), 0.0),
        "bbox": det.get("bbox") or det.get("box") or det.get("bbox_2d"),
        "source": det.get("source") or det.get("backend") or "",
    }


def detection_matches_target(det: Dict[str, object], target: str) -> bool:
    target_tokens = normalized_tokens(target)
    if not target_tokens:
        return False
    fields = [
        det.get("label"),
        det.get("class_name"),
        det.get("name"),
        det.get("category"),
        det.get("caption"),
    ]
    classes = det.get("class_candidates") or det.get("classes")
    if isinstance(classes, list):
        fields.extend(classes)
    text = " ".join(str(item or "") for item in fields).lower()
    aliases = target_aliases(target_tokens)
    return any(alias and alias in text for alias in aliases)


def normalized_tokens(text: str) -> List[str]:
    raw = str(text or "").strip().lower()
    if not raw:
        return []
    replacements = {
        "冰箱": "refrigerator fridge",
        "水果": "fruit apple banana orange",
        "打印机": "printer",
        "灭火器": "fire extinguisher extinguisher",
        "显示器": "monitor screen display",
        "椅子": "chair",
        "桌子": "table desk",
        "门": "door",
        "电脑": "computer laptop",
        "文件": "document paper file",
    }
    expansions = [raw, replacements.get(raw, "")]
    for key, value in replacements.items():
        if key in raw:
            expansions.extend([key, value])
    expanded = " ".join(expansions)
    for ch in ",.;:，。；：/\\|()[]{}-_":
        expanded = expanded.replace(ch, " ")
    return [part for part in expanded.split() if part]


def target_aliases(tokens: List[str]) -> List[str]:
    aliases = set(tokens)
    if "refrigerator" in aliases or "fridge" in aliases:
        aliases.update({"refrigerator", "fridge", "freezer"})
    if "fruit" in aliases:
        aliases.update({"fruit", "apple", "banana", "orange"})
    if "printer" in aliases:
        aliases.update({"printer"})
    if "extinguisher" in aliases:
        aliases.update({"fire extinguisher", "extinguisher"})
    return sorted(aliases, key=len, reverse=True)


def matching_world_semantic_object(world, target: str):
    if world is None:
        return None
    aliases = target_aliases(normalized_tokens(target))
    if not aliases:
        return None
    matches = []
    for obj in getattr(world, "semantic_objects", {}).values():
        if str(getattr(obj, "status", "active")) == "rejected":
            continue
        primary_text = " ".join(
            str(item or "") for item in [getattr(obj, "label", ""), getattr(obj, "caption", "")]
        ).lower()
        secondary_text = " ".join(str(item or "") for item in list(getattr(obj, "class_names", []) or [])).lower()
        primary_match = any(alias and alias in primary_text for alias in aliases)
        secondary_match = any(alias and alias in secondary_text for alias in aliases)
        if primary_match or secondary_match:
            matches.append((obj, primary_match))
    if not matches:
        return None
    matches.sort(
        key=lambda item: (
            1 if item[1] else 0,
            1 if str(getattr(item[0], "status", "")) == "verified" else 0,
            float(getattr(item[0], "confidence", 0.0) or 0.0),
            int(getattr(item[0], "num_observations", 0) or 0),
        ),
        reverse=True,
    )
    return matches[0][0]


def semantic_goal_completion_interrupt(world, target: str) -> Optional[Dict[str, object]]:
    matched_object = matching_world_semantic_object(world, target)
    if matched_object is None:
        return None
    label = str(getattr(matched_object, "label", "") or getattr(matched_object, "caption", "") or target)
    return {
        "type": "TARGET_SEMANTIC_MEMORY_CONFIRMED",
        "target": target,
        "detection": {
            "label": label,
            "caption": str(getattr(matched_object, "caption", "") or ""),
            "confidence": float(getattr(matched_object, "confidence", 0.0) or 0.0),
            "bbox": None,
            "source": "semantic_memory",
        },
        "confidence": float(getattr(matched_object, "confidence", 0.0) or 0.0),
        "bbox": None,
        "bbox_source": "semantic_memory",
        "backend": "semantic_memory",
        "stamp": time.time(),
        "time": time.time(),
        "reason": "世界模型已经确认目标“%s”存在，立即结束探索并切换到巡检模式" % target,
    }


def target_interrupt_payload(interrupt: Dict[str, object], world) -> dict:
    det = interrupt.get("detection") if isinstance(interrupt.get("detection"), dict) else {}
    target = interrupt.get("target") or det.get("label") or "target"
    matched_object = matching_world_semantic_object(world, str(target))
    if matched_object is not None:
        object_label = det.get("label") or matched_object.label or target
        object_id = matched_object.id
        position = [float(matched_object.position[0]), float(matched_object.position[1])]
        confirmation_reason = (
            "在线检测框已经命中目标“%s”，且世界模型中累计语义对象 %s(%s) 已存在，"
            "因此确认搜索任务完成并切换到自动巡检"
        ) % (target, object_id, object_label)
        decision = {
            "target_type": "object",
            "target_id": object_id,
            "score": max(
                safe_float(interrupt.get("confidence"), 0.0),
                safe_float(getattr(matched_object, "confidence", 0.0), 0.0),
            ),
            "reason": confirmation_reason,
            "goal": {
                "frame_id": "world",
                "x": position[0],
                "y": position[1],
                "yaw": world.pose.yaw if world is not None else 0.0,
            },
            "reasoner": {
                "reasoner": "target_bbox_interrupt_world_model_confirmation",
                "used_fallback": False,
                "selected_candidate": {
                    "type": "object",
                    "id": object_id,
                    "label": object_label,
                    "position": position,
                    "confidence": float(getattr(matched_object, "confidence", 0.0)),
                    "bbox": interrupt.get("bbox"),
                    "reason": confirmation_reason,
                },
                "parsed_response": {
                    "target_type": "object",
                    "target_id": object_id,
                    "reason": confirmation_reason,
                    "semantic_reason": "世界模型中已经保留了匹配该目标的累计语义对象，不再是单帧视觉偶发命中",
                    "map_reason": "目标位于已建图区域内，继续探索未知frontier的收益已经低于转入巡检",
                    "memory_reason": "累计观测次数=%d，位置=(%.2f, %.2f)"
                    % (
                        int(getattr(matched_object, "num_observations", 0) or 0),
                        position[0],
                        position[1],
                    ),
                },
            },
        }
        verification = {
            "found": True,
            "verified": True,
            "target": target,
            "object_id": object_id,
            "label": object_label,
            "confidence": float(getattr(matched_object, "confidence", 0.0)),
            "position": position,
            "reason": confirmation_reason,
        }
        completion = {
            "status": "completed",
            "world_model_verified": True,
            "completion_reason": confirmation_reason,
            "target": target,
            "object_id": object_id,
            "time": time.time(),
        }
        return {
            "mode": "autonomous_search",
            "stage": "SUCCESS",
            "done": True,
            "execution": "target_confirmed_from_semantic_memory",
            "reason": confirmation_reason,
            "awaiting_decision": False,
            "interrupt": interrupt,
            "decision": decision,
            "verification": verification,
            "world_summary": world.summary() if world is not None else "",
            "task_execution": {
                "behavior_tree_id": "btgen_runtime_tree",
                "active_node": "CompleteTask",
                "completed_nodes": ["DetectTarget", "ConfirmTarget", "CompleteTask"],
                "node_trace_tail": [
                    {
                        "time": time.time(),
                        "node": "CompleteTask",
                        "status": "SUCCESS",
                        "reason": confirmation_reason,
                        "world_feedback": {
                            "target_detected": True,
                            "world_model_verified": True,
                            "semantic_object_id": object_id,
                        },
                    }
                ],
                "blackboard": {
                    "interrupt": interrupt,
                    "current_target": target,
                    "verification": verification,
                    "task_completed": {
                        "status": "success",
                        "reason": confirmation_reason,
                        "target": target,
                        "object_id": object_id,
                    },
                },
                "task_completion": completion,
            },
        }
    decision = {
        "target_type": "object",
        "target_id": "bbox_detected_%s" % str(target).replace(" ", "_"),
        "score": interrupt.get("confidence"),
        "reason": "在线检测框已经命中目标“%s”，直接判定搜索任务完成并切换到自动巡检" % target,
        "reasoner": {
            "reasoner": "target_bbox_interrupt_direct_complete",
            "used_fallback": False,
            "selected_candidate": {
                "type": "object",
                "id": "bbox_detected_%s" % str(target).replace(" ", "_"),
                "label": det.get("label") or target,
                "confidence": interrupt.get("confidence"),
                "bbox": interrupt.get("bbox"),
                "reason": "当前帧 bbox 已经满足目标命中条件，直接触发巡检切换",
            },
            "parsed_response": {
                "target_type": "object",
                "target_id": "bbox_detected_%s" % str(target).replace(" ", "_"),
                "reason": "在线检测框已经命中目标“%s”，直接判定搜索任务完成并切换到自动巡检" % target,
                "semantic_reason": "RGB在线检测框置信度 %.2f，已达到中断阈值" % safe_float(interrupt.get("confidence"), 0.0),
                "map_reason": "当前位置附近已经出现目标视觉证据，继续frontier探索的收益低于直接转入巡检",
                "memory_reason": "即使历史语义对象尚未稳定保留，也允许由当前强视觉证据直接触发任务完成",
            },
        },
    }
    completion_reason = "在线检测框已经命中目标“%s”，直接结束搜索并切换到自动巡检" % target
    return {
        "mode": "autonomous_search",
        "stage": "SUCCESS",
        "done": True,
        "execution": "target_confirmed_from_live_bbox",
        "reason": completion_reason,
        "awaiting_decision": False,
        "interrupt": interrupt,
        "decision": decision,
        "verification": {
            "found": True,
            "verified": True,
            "target": target,
            "object_id": "bbox_detected_%s" % str(target).replace(" ", "_"),
            "label": det.get("label") or target,
            "confidence": safe_float(interrupt.get("confidence"), 0.0),
            "position": [],
            "reason": completion_reason,
        },
        "world_summary": world.summary() if world is not None else "",
        "task_execution": {
            "behavior_tree_id": "btgen_runtime_tree",
            "active_node": "CompleteTask",
            "completed_nodes": ["DetectTarget", "CompleteTask"],
            "node_trace_tail": [
                {
                    "time": time.time(),
                    "node": "CompleteTask",
                    "status": "SUCCESS",
                    "reason": completion_reason,
                    "world_feedback": {"target_detected": True, "world_model_verified": True},
                }
            ],
            "blackboard": {
                "interrupt": interrupt,
                "current_target": target,
                "task_completed": {
                    "status": "success",
                    "reason": completion_reason,
                    "target": target,
                    "object_id": "bbox_detected_%s" % str(target).replace(" ", "_"),
                },
            },
            "task_completion": {
                "status": "completed",
                "world_model_verified": True,
                "completion_reason": completion_reason,
            },
        },
    }


def build_task_execution_config(cfg: dict) -> TaskExecutionConfig:
    task_cfg = cfg.get("task_execution", {})
    return TaskExecutionConfig(
        max_navigation_failures=int(
            rospy.get_param(
                "~task_max_navigation_failures",
                task_cfg.get("max_navigation_failures", 6),
            )
        ),
        max_verification_failures=int(
            rospy.get_param(
                "~task_max_verification_failures",
                task_cfg.get("max_verification_failures", 4),
            )
        ),
        max_total_ticks=int(
            rospy.get_param(
                "~task_max_total_ticks",
                task_cfg.get("max_total_ticks", 0),
            )
        ),
        max_runtime_sec=float(
            rospy.get_param(
                "~task_max_runtime_sec",
                task_cfg.get("max_runtime_sec", 0.0),
            )
        ),
    )


def build_btgen_planner_config(cfg: dict) -> BTGenPlannerConfig:
    planner_cfg = cfg.get("btgen_planner", {})
    return BTGenPlannerConfig(
        import_path=str(
            rospy.get_param(
                "~btgen_import_path",
                planner_cfg.get("import_path", str(WORKTREE_ROOT / "src" / "WMNavigation" / "ambiguous_bt_planner")),
            )
        ),
        generator=str(rospy.get_param("~btgen_generator", planner_cfg.get("generator", "auto"))),
        max_tokens=int(rospy.get_param("~btgen_max_tokens", planner_cfg.get("max_tokens", 1800))),
        temperature=float(rospy.get_param("~btgen_temperature", planner_cfg.get("temperature", 0.0))),
        include_runtime_context=parse_bool(
            rospy.get_param("~btgen_include_runtime_context", planner_cfg.get("include_runtime_context", True))
        ),
        allow_local_fallback=parse_bool(
            rospy.get_param("~btgen_allow_local_fallback", planner_cfg.get("allow_local_fallback", True))
        ),
    )


def build_primitive_executor_config(cfg: dict, execute: bool, wait_for_result: bool) -> PrimitiveExecutorConfig:
    primitive_cfg = cfg.get("primitive_executor", {})
    return PrimitiveExecutorConfig(
        execute=execute,
        wait_for_result=wait_for_result,
        virtual_skill_mode=str(
            rospy.get_param("~virtual_skill_mode", primitive_cfg.get("virtual_skill_mode", "virtual_success"))
        ),
        navigation_timeout_sec=float(
            rospy.get_param("~primitive_navigation_timeout_sec", primitive_cfg.get("navigation_timeout_sec", 120.0))
        ),
        max_frontiers=int(rospy.get_param("~primitive_max_frontiers", primitive_cfg.get("max_frontiers", 8))),
        allow_replan=parse_bool(rospy.get_param("~btgen_allow_replan", primitive_cfg.get("allow_replan", True))),
        max_replans=int(rospy.get_param("~btgen_max_replans", primitive_cfg.get("max_replans", 2))),
    )


def compact_failure_context(result: dict) -> dict:
    task_execution = result.get("task_execution") or {}
    return {
        "stage": result.get("stage"),
        "reason": result.get("reason"),
        "active_node": task_execution.get("active_node"),
        "node_trace_tail": task_execution.get("node_trace_tail", [])[-8:],
        "blackboard": task_execution.get("blackboard", {}),
        "world_summary": result.get("world_summary", "")[:3000],
    }


def apply_runtime_overrides(cfg: dict) -> None:
    reasoner_type = rospy.get_param("~reasoner_type", "")
    verification_type = rospy.get_param("~verification_type", "")
    llm_env_file = rospy.get_param("~llm_env_file", "")
    vlm_env_file = rospy.get_param("~vlm_env_file", "")
    llm_model = rospy.get_param("~llm_model", "")
    vlm_model = rospy.get_param("~vlm_model", "")
    api_base = rospy.get_param("~api_base", "")

    reasoner_cfg = cfg.setdefault("reasoner", {})
    verification_cfg = cfg.setdefault("verification", {})
    if reasoner_type:
        reasoner_cfg["type"] = reasoner_type
    if verification_type:
        verification_cfg["type"] = verification_type
    if llm_env_file:
        reasoner_cfg.setdefault("llm", {})["env_file"] = llm_env_file
        verification_cfg.setdefault("llm_text", {})["env_file"] = llm_env_file
    if vlm_env_file:
        reasoner_cfg.setdefault("vlm", {})["env_file"] = vlm_env_file
        verification_cfg.setdefault("vlm", {})["env_file"] = vlm_env_file
    if llm_model:
        reasoner_cfg.setdefault("llm", {})["model"] = llm_model
        verification_cfg.setdefault("llm_text", {})["model"] = llm_model
    if vlm_model:
        reasoner_cfg.setdefault("vlm", {})["model"] = vlm_model
        verification_cfg.setdefault("vlm", {})["model"] = vlm_model
    if api_base:
        reasoner_cfg.setdefault("llm", {})["base_url"] = api_base
        reasoner_cfg.setdefault("vlm", {})["base_url"] = api_base
        verification_cfg.setdefault("llm_text", {})["base_url"] = api_base
        verification_cfg.setdefault("vlm", {})["base_url"] = api_base


def build_conceptgraph_scorer(cfg: dict, force_enable: bool = False):
    cg_cfg = cfg.get("conceptgraph_reasoning", {})
    enabled = force_enable or parse_bool(cg_cfg.get("enabled", False))
    if not enabled:
        return None
    return ConceptGraphFeatureScorer(
        enabled=True,
        cache_dir=Path(cg_cfg.get("cache_dir", "/tmp/semantic_lio_conceptgraph_reasoning")),
        encoder_script=Path(cg_cfg.get("encoder_script", str(ROOT / "tools" / "conceptgraph_encode_text.py"))),
        mamba_root_prefix=Path(cg_cfg.get("mamba_root_prefix", str(EXTERNAL_DEPS_ROOT / "micromamba-root"))),
        conceptgraph_env=str(cg_cfg.get("env", "conceptgraph")),
        device=str(cg_cfg.get("device", "cuda")),
        hf_endpoint=str(cg_cfg.get("hf_endpoint", "https://hf-mirror.com")),
        checkpoint_path=str(cg_cfg.get("checkpoint_path", "")),
        timeout_sec=float(cg_cfg.get("timeout_sec", 120.0)),
        class_weight=float(cg_cfg.get("class_weight", 0.35)),
        clip_weight=float(cg_cfg.get("clip_weight", 0.65)),
        require_features=parse_bool(cg_cfg.get("require_features", True)),
        native_only=parse_bool(cg_cfg.get("native_only", True)),
        expected_feature_dim=int(cg_cfg.get("expected_feature_dim", 1024)),
        allowed_feature_models=tuple(cg_cfg.get("allowed_feature_models", ["conceptgraph_native_openclip"])),
        frontier_radius_m=float(cg_cfg.get("frontier_radius_m", 3.5)),
        frontier_distance_decay_m=float(cg_cfg.get("frontier_distance_decay_m", 2.0)),
        clip_service_url=str(cg_cfg.get("clip_service_url", "http://127.0.0.1:8765")),
        prefer_clip_service=parse_bool(cg_cfg.get("prefer_clip_service", True)),
    )


def build_reasoner(cfg: dict, image_provider=None, conceptgraph_scorer=None):
    reasoner_cfg = cfg.get("reasoner", {})
    reasoner_type = str(reasoner_cfg.get("type", "rule")).lower()
    fallback = RuleBasedReasoner()
    if reasoner_type in {
        "conceptgraph",
        "conceptgraph_native",
        "conceptgraph_native_vlm",
        "conceptgraph_native_visual",
        "native_conceptgraph",
        "conceptgraph_neural",
    }:
        scenegraph_cfg = reasoner_cfg.get("scenegraph_planner", {})
        scenegraph_planner = None
        if parse_bool(scenegraph_cfg.get("enabled", True)):
            scenegraph_planner = ConceptGraphSceneGraphPlanner(
                client=make_chat_client(scenegraph_cfg.get("llm", reasoner_cfg.get("llm", {}))),
                max_objects=int(scenegraph_cfg.get("max_objects", 30)),
                max_tokens=int(scenegraph_cfg.get("max_tokens", reasoner_cfg.get("max_tokens", 512))),
                temperature=float(scenegraph_cfg.get("temperature", reasoner_cfg.get("temperature", 0.0))),
            )
        native_reasoner = ConceptGraphNativeReasoner(conceptgraph_scorer, scenegraph_planner=scenegraph_planner)
        if reasoner_type in {"conceptgraph_native_vlm", "conceptgraph_native_visual"}:
            visual_client = make_chat_client(reasoner_cfg.get("vlm", reasoner_cfg.get("llm", {})))
            visual_reasoner = VisualCandidateReasoner(
                client=visual_client,
                image_provider=image_provider or (lambda: []),
                fallback=fallback,
                max_objects=int(reasoner_cfg.get("max_objects", 5)),
                max_frontiers=int(reasoner_cfg.get("max_frontiers", 8)),
                max_tokens=int(reasoner_cfg.get("max_tokens", 512)),
                temperature=float(reasoner_cfg.get("temperature", 0.0)),
                max_image_side=int(reasoner_cfg.get("max_image_side", 640)),
            )
            return ConceptGraphNativeVisualReasoner(native_reasoner, visual_reasoner)
        return native_reasoner
    if reasoner_type in {"vlm", "visual", "vlm_frontier", "visual_frontier"}:
        client = make_chat_client(reasoner_cfg.get("vlm", reasoner_cfg.get("llm", {})))
        return VisualCandidateReasoner(
            client=client,
            image_provider=image_provider or (lambda: []),
            fallback=fallback,
            max_objects=int(reasoner_cfg.get("max_objects", 5)),
            max_frontiers=int(reasoner_cfg.get("max_frontiers", 8)),
            max_tokens=int(reasoner_cfg.get("max_tokens", 512)),
            temperature=float(reasoner_cfg.get("temperature", 0.0)),
            max_image_side=int(reasoner_cfg.get("max_image_side", 640)),
        )
    if reasoner_type != "llm":
        return fallback
    client = make_chat_client(reasoner_cfg.get("llm", {}))
    return LLMCandidateReasoner(
        client=client,
        fallback=fallback,
        max_objects=int(reasoner_cfg.get("max_objects", 5)),
        max_frontiers=int(reasoner_cfg.get("max_frontiers", 8)),
        max_tokens=int(reasoner_cfg.get("max_tokens", 512)),
        temperature=float(reasoner_cfg.get("temperature", 0.0)),
    )


def build_verifier(cfg: dict):
    verifier_cfg = cfg.get("verification", {})
    verifier_type = str(verifier_cfg.get("type", "vlm")).lower()
    if verifier_type == "llm_text":
        client = make_chat_client(verifier_cfg.get("llm_text", verifier_cfg.get("vlm", {})))
        return TextLLMTargetVerifier(
            client=client,
            min_confidence=float(verifier_cfg.get("min_confidence", 0.65)),
        )
    if verifier_type != "vlm":
        return NoopTargetVerifier(default_found=parse_bool(verifier_cfg.get("default_found", False)))
    client = make_chat_client(verifier_cfg.get("vlm", {}))
    return VLMTargetVerifier(
        client=client,
        min_confidence=float(verifier_cfg.get("min_confidence", 0.65)),
        max_image_side=int(verifier_cfg.get("max_image_side", 640)),
    )


def make_chat_client(cfg: dict) -> OpenAICompatibleChatClient:
    return OpenAICompatibleChatClient(
        api_key=cfg.get("api_key"),
        base_url=cfg.get("base_url"),
        model=cfg.get("model"),
        timeout_sec=float(cfg.get("timeout_sec", 30.0)),
        api_key_env=str(cfg.get("api_key_env", "OPENAI_API_KEY")),
        base_url_envs=tuple(cfg.get("base_url_envs", ["OPENAI_API_BASE", "OPENAI_BASE_URL"])),
        model_env=str(cfg.get("model_env", "OPENAI_CHAT_MODEL")),
        env_file=cfg.get("env_file"),
    )


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def search_markers(result: dict) -> MarkerArray:
    markers = clear_search_markers()
    decision = result.get("decision") or {}
    goal = decision.get("goal") or {}
    if not goal:
        return markers

    frame_id = str(goal.get("frame_id") or "world")
    stamp = rospy.Time.now()
    target_type = str(decision.get("target_type") or "unknown")
    target_id = str(decision.get("target_id") or goal.get("name") or "target")
    stage = str(result.get("stage") or "")
    x = float(goal.get("x", 0.0))
    y = float(goal.get("y", 0.0))
    yaw = float(goal.get("yaw", 0.0))
    color = marker_color(target_type, stage)
    reasoner = decision.get("reasoner") if isinstance(decision.get("reasoner"), dict) else {}
    candidate_frontiers = all_frontier_candidates_for_markers(result, reasoner)
    selected_candidate = reasoner.get("selected_candidate") if isinstance(reasoner.get("selected_candidate"), dict) else {}
    selected_frontier_id = ""
    if target_type == "frontier":
        selected_frontier_id = target_id
    if not selected_frontier_id and str(selected_candidate.get("id") or "").startswith("frontier_"):
        selected_frontier_id = str(selected_candidate.get("id"))

    for idx, candidate in enumerate(candidate_frontiers):
        if not isinstance(candidate, dict):
            continue
        position = candidate.get("position") if isinstance(candidate.get("position"), list) else []
        if len(position) < 2:
            continue
        try:
            fx = float(position[0])
            fy = float(position[1])
        except (TypeError, ValueError):
            continue
        candidate_id = str(candidate.get("id") or "frontier")
        selected = candidate_id == selected_frontier_id
        marker = base_marker(frame_id, stamp, marker_id=100 + idx, marker_type=Marker.CUBE if selected else Marker.SPHERE)
        marker.ns = "search_frontier_selected" if selected else "search_frontier_candidates"
        marker.pose.position.x = fx
        marker.pose.position.y = fy
        marker.pose.position.z = 0.10
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.14 if selected else 0.045
        marker.scale.y = 0.14 if selected else 0.045
        marker.scale.z = 0.06 if selected else 0.06
        if selected:
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.2, 1.0, 0.35, 0.95
        else:
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 0.82, 0.12, 0.70
        markers.markers.append(marker)

        if not selected:
            continue
        label = base_marker(frame_id, stamp, marker_id=200 + idx, marker_type=Marker.TEXT_VIEW_FACING)
        label.ns = "search_frontier_labels"
        label.pose.position.x = fx
        label.pose.position.y = fy
        label.pose.position.z = 0.46
        label.pose.orientation.w = 1.0
        label.scale.z = 0.13
        label.color.r = 0.2 if selected else 1.0
        label.color.g = 1.0 if selected else 0.88
        label.color.b = 0.35 if selected else 0.35
        label.color.a = 1.0
        label.text = candidate_id.replace("frontier_", "F")
        markers.markers.append(label)

    if target_type != "frontier":
        sphere = base_marker(frame_id, stamp, marker_id=1, marker_type=Marker.SPHERE)
        sphere.ns = "search_selected_goal"
        sphere.pose.position.x = x
        sphere.pose.position.y = y
        sphere.pose.position.z = 0.25
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = 0.30
        sphere.scale.y = 0.30
        sphere.scale.z = 0.30
        sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = color
        markers.markers.append(sphere)

        text = base_marker(frame_id, stamp, marker_id=3, marker_type=Marker.TEXT_VIEW_FACING)
        text.ns = "search_selected_goal_label"
        text.pose.position.x = x
        text.pose.position.y = y
        text.pose.position.z = 0.70
        text.pose.orientation.w = 1.0
        text.scale.z = 0.20
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = "%s:%s\n%s" % (target_type, target_id, stage)
        markers.markers.append(text)
    return markers


def search_markers_for_result(result: dict) -> MarkerArray:
    stage = str(result.get("stage") or "").strip().upper()
    auto_patrol = result.get("auto_patrol") if isinstance(result.get("auto_patrol"), dict) else {}
    completion = task_completion_from_result(result)
    completion_status = str(completion.get("status") or "").strip().lower()
    if stage in {"WAIT_FOR_INSTRUCTION", "SUCCESS"}:
        return clear_search_markers()
    if completion_status == "completed":
        return clear_search_markers()
    if auto_patrol.get("running") or str(auto_patrol.get("stage") or "").strip().lower() in {"running", "already_running"}:
        return clear_search_markers()
    return search_markers(result)


def all_frontier_candidates_for_markers(result: dict, reasoner: dict) -> List[dict]:
    rows = reasoner.get("candidate_frontiers") if isinstance(reasoner.get("candidate_frontiers"), list) else []
    if rows:
        return [item for item in rows if isinstance(item, dict)]
    task_execution = result.get("task_execution") if isinstance(result.get("task_execution"), dict) else {}
    blackboard = task_execution.get("blackboard") if isinstance(task_execution.get("blackboard"), dict) else {}
    selected = blackboard.get("selected_frontier") if isinstance(blackboard.get("selected_frontier"), dict) else {}
    if selected:
        return [selected]
    return []


def error_markers(message: str) -> MarkerArray:
    markers = clear_search_markers()
    stamp = rospy.Time.now()
    text = base_marker("world", stamp, marker_id=10, marker_type=Marker.TEXT_VIEW_FACING)
    text.pose.position.x = 0.0
    text.pose.position.y = 0.0
    text.pose.position.z = 1.2
    text.pose.orientation.w = 1.0
    text.scale.z = 0.32
    text.color.r = 1.0
    text.color.g = 0.15
    text.color.b = 0.15
    text.color.a = 1.0
    text.text = "autonomous_search ERROR\n%s" % message[:80]
    markers.markers.append(text)
    return markers


def clear_search_markers() -> MarkerArray:
    markers = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    clear.ns = "semantic_lio_fusion_search"
    markers.markers.append(clear)
    return markers


def base_marker(frame_id: str, stamp: rospy.Time, marker_id: int, marker_type: int) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.header.stamp = stamp
    marker.ns = "semantic_lio_fusion_search"
    marker.id = marker_id
    marker.type = marker_type
    marker.action = Marker.ADD
    marker.lifetime = rospy.Duration(8.0)
    return marker


def marker_color(target_type: str, stage: str) -> tuple:
    if "FAIL" in stage or "ERROR" in stage:
        return 1.0, 0.1, 0.1, 0.9
    if target_type == "object":
        return 0.1, 0.9, 0.35, 0.9
    if target_type == "frontier":
        return 1.0, 0.65, 0.1, 0.9
    return 0.2, 0.55, 1.0, 0.9


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


if __name__ == "__main__":
    main()
