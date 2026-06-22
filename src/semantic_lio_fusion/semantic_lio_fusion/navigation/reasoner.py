from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from semantic_lio_fusion.navigation.llm_client import OpenAICompatibleChatClient, parse_json_response
from semantic_lio_fusion.navigation.conceptgraph_reasoning import (
    ConceptGraphFeatureScorer,
    conceptgraph_status_payload,
)
from semantic_lio_fusion.navigation.semantic_map import ObjectCandidate
from semantic_lio_fusion.navigation.target_verifier import encode_image_data_url
from semantic_lio_fusion.navigation.world_model import Frontier, WorldModel


@dataclass(frozen=True)
class ReasonerChoice:
    target_type: str
    target_id: str
    reason: str
    metadata: Dict[str, object] = field(default_factory=dict)


class RuleBasedReasoner:
    """Deterministic high-level selector for object/frontier candidates."""

    def choose(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
    ) -> ReasonerChoice:
        if object_candidates:
            candidate = object_candidates[0]
            selected = selected_candidate_payload("object", candidate.id, world, object_candidates, frontiers)
            return ReasonerChoice(
                target_type="object",
                target_id=candidate.id,
                reason="目标语义候选已出现，优先靠近验证: %s, score=%.3f"
                % (candidate.label, candidate.score),
                metadata={
                    "reasoner": "rule",
                    "used_fallback": False,
                    "selected_candidate": selected,
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                },
            )
        if frontiers:
            frontier = frontiers[0]
            selected = selected_candidate_payload("frontier", frontier.id, world, object_candidates, frontiers)
            return ReasonerChoice(
                target_type="frontier",
                target_id=frontier.id,
                reason="尚未发现可靠目标候选，选择综合得分最高的未知边界: %s"
                % selected.get("score_reason", "缺少评分解释"),
                metadata={
                    "reasoner": "rule",
                    "used_fallback": False,
                    "selected_candidate": selected,
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                },
            )
        return ReasonerChoice(
            target_type="stop",
            target_id="none",
            reason="没有目标候选，也没有可探索 frontier",
            metadata={"reasoner": "rule", "used_fallback": False, "candidate_frontiers": []},
        )


class ConceptGraphSceneGraphPlanner:
    """Runs the ConceptGraph scene-graph planner prompt over native objects."""

    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        max_objects: int = 30,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.max_objects = int(max_objects)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)

    def query(self, goal: str, world: WorldModel) -> Dict[str, object]:
        scene = conceptgraph_scene_description(world, self.max_objects)
        payload = {
            "enabled": True,
            "model": client_model_name(self.client),
            "object_count": len(scene),
            "scene_description": scene,
        }
        if not scene:
            payload.update({"ok": False, "error": "ConceptGraph对象图为空，无法执行原生场景图planner查询"})
            return payload
        if not self.client.available:
            payload.update({"ok": False, "error": "LLM API key is not configured"})
            return payload
        prompt = conceptgraph_planner_prompt()
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(scene, ensure_ascii=False)},
            {"role": "assistant", "content": "I'm ready"},
            {
                "role": "user",
                "content": (
                    "请基于上面的ConceptGraph 3D对象图，寻找或推断与目标“%s”最相关的对象。"
                    "只输出JSON，字段沿用原始ConceptGraph planner格式，并且 explanation 使用简体中文。"
                )
                % goal,
            },
        ]
        try:
            content, _ = self.client.chat(messages, max_tokens=self.max_tokens, temperature=self.temperature)
            parsed = parse_json_response(content)
            payload.update(
                {
                    "ok": True,
                    "raw_response": compact_model_text(content),
                    "parsed_response": parsed,
                    "final_relevant_objects": parsed.get("final_relevant_objects", []),
                    "explanation": parsed.get("explanation", ""),
                }
            )
        except Exception as exc:
            payload.update({"ok": False, "error": str(exc)})
        return payload


class ConceptGraphNativeReasoner:
    """Selector that treats ConceptGraph neural object-map scores as primary."""

    def __init__(
        self,
        scorer: Optional[ConceptGraphFeatureScorer] = None,
        scenegraph_planner: Optional[ConceptGraphSceneGraphPlanner] = None,
    ) -> None:
        self.scorer = scorer
        self.scenegraph_planner = scenegraph_planner

    def choose(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
    ) -> ReasonerChoice:
        scenegraph_reasoning = (
            self.scenegraph_planner.query(goal, world) if self.scenegraph_planner is not None else {"enabled": False}
        )
        conceptgraph_status = conceptgraph_status_payload(self.scorer)
        if self.scorer is None or not conceptgraph_status.get("enabled", False):
            raise RuntimeError("原生ConceptGraph神经语义评分未启用，拒绝退回轻量规则决策")
        scenegraph_waiting_for_objects = scenegraph_is_waiting_for_native_objects(scenegraph_reasoning)
        if scenegraph_reasoning.get("enabled") and not scenegraph_reasoning.get("ok") and not scenegraph_waiting_for_objects:
            raise RuntimeError(
                "原生ConceptGraph场景图planner未完成，拒绝退回轻量规则决策: %s"
                % str(scenegraph_reasoning.get("error", "unknown error"))
            )
        metadata_base = {
            "reasoner": "conceptgraph_native",
            "used_fallback": False,
            "conceptgraph": conceptgraph_status,
            "conceptgraph_scenegraph_planner": scenegraph_reasoning,
            "native_scenegraph_waiting_for_objects": scenegraph_waiting_for_objects,
            "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
            "object_candidates": [
                {
                    "id": item.id,
                    "label": item.label,
                    "position": list(item.object_position),
                    "confidence": item.confidence,
                    "score": item.score,
                    "semantic_score_reason": item.reason,
                }
                for item in list(object_candidates)[:5]
            ],
        }
        if object_candidates:
            candidate = object_candidates[0]
            selected = selected_candidate_payload("object", candidate.id, world, object_candidates, frontiers)
            metadata = dict(metadata_base)
            metadata["selected_candidate"] = selected
            planner_explanation = scenegraph_explanation_for_candidate(scenegraph_reasoning, candidate.id)
            return ReasonerChoice(
                target_type="object",
                target_id=candidate.id,
                reason=(
                    "原生ConceptGraph对象图已经给出目标候选 %s；%s%s"
                    % (candidate.id, candidate.reason, planner_explanation)
                ),
                metadata=metadata,
            )
        if frontiers:
            frontier = frontiers[0]
            selected = selected_candidate_payload("frontier", frontier.id, world, object_candidates, frontiers)
            metadata = dict(metadata_base)
            metadata["selected_candidate"] = selected
            return ReasonerChoice(
                target_type="frontier",
                target_id=frontier.id,
                reason=(
                    "尚未在原生ConceptGraph对象图中确认目标物体，选择语义对象图证据和信息增益综合最高的探索边界 %s；%s；%s%s"
                    % (
                        frontier.id,
                        frontier_semantic_score_reason(frontier, world),
                        frontier_score_reason(frontier, world),
                        scenegraph_frontier_explanation(scenegraph_reasoning),
                    )
                ),
                metadata=metadata,
            )
        return ReasonerChoice(
            target_type="stop",
            target_id="none",
            reason="没有目标候选，也没有可探索 frontier",
            metadata=metadata_base,
        )


class ConceptGraphNativeVisualReasoner:
    """Uses native ConceptGraph object reasoning first, then VLM over safe frontier candidates.

    The VLM never invents coordinates. It only chooses among frontiers/objects
    already produced by the LIO occupancy grid and ConceptGraph semantic map.
    """

    def __init__(
        self,
        native_reasoner: ConceptGraphNativeReasoner,
        visual_reasoner: VisualCandidateReasoner,
    ) -> None:
        self.native_reasoner = native_reasoner
        self.visual_reasoner = visual_reasoner

    def choose(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
    ) -> ReasonerChoice:
        conceptgraph_status = conceptgraph_status_payload(self.native_reasoner.scorer)
        if self.native_reasoner.scorer is None or not conceptgraph_status.get("enabled", False):
            raise RuntimeError("原生ConceptGraph神经语义评分未启用，拒绝退回轻量规则决策")
        native_object_count = len(world.semantic_objects)
        if frontiers and not object_candidates and native_object_count < 6:
            visual_choice = self.visual_reasoner.choose(
                goal,
                world,
                object_candidates,
                frontiers,
            )
            metadata = dict(visual_choice.metadata)
            metadata.update(
                {
                    "reasoner": "conceptgraph_native_vlm",
                    "primary": "vlm_frontier_until_native_objects",
                    "used_fallback": bool(metadata.get("used_fallback", False)),
                    "conceptgraph": conceptgraph_status,
                    "conceptgraph_scenegraph_planner": {
                        "enabled": self.native_reasoner.scenegraph_planner is not None,
                        "skipped": True,
                        "reason": "native object count below warmup threshold",
                        "object_count": native_object_count,
                    },
                    "native_scenegraph_waiting_for_objects": True,
                    "candidate_frontiers": metadata.get("candidate_frontiers")
                    or candidate_frontiers_payload(frontiers, world),
                    "scenegraph_note": "；原生ConceptGraph对象图还在积累，暂不阻塞frontier选择",
                }
            )
            return ReasonerChoice(
                target_type=visual_choice.target_type,
                target_id=visual_choice.target_id,
                reason=(
                    "原生ConceptGraph对象图还在积累，当前有效语义对象只有%d个；%s；暂不阻塞frontier选择"
                    % (native_object_count, visual_choice.reason)
                ),
                metadata=metadata,
            )
        scenegraph_reasoning = (
            self.native_reasoner.scenegraph_planner.query(goal, world)
            if self.native_reasoner.scenegraph_planner is not None
            else {"enabled": False}
        )
        scenegraph_waiting_for_objects = scenegraph_is_waiting_for_native_objects(scenegraph_reasoning)
        if object_candidates:
            candidate = object_candidates[0]
            selected = selected_candidate_payload("object", candidate.id, world, object_candidates, frontiers)
            planner_explanation = scenegraph_explanation_for_candidate(scenegraph_reasoning, candidate.id)
            return ReasonerChoice(
                target_type="object",
                target_id=candidate.id,
                reason=(
                    "原生ConceptGraph对象图已经给出目标候选 %s；%s%s"
                    % (candidate.id, candidate.reason, planner_explanation)
                ),
                metadata={
                    "reasoner": "conceptgraph_native_vlm",
                    "primary": "conceptgraph_native_object",
                    "used_fallback": False,
                    "conceptgraph": conceptgraph_status,
                    "conceptgraph_scenegraph_planner": scenegraph_reasoning,
                    "native_scenegraph_waiting_for_objects": scenegraph_waiting_for_objects,
                    "selected_candidate": selected,
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                    "object_candidates": [
                        {
                            "id": item.id,
                            "label": item.label,
                            "position": list(item.object_position),
                            "confidence": item.confidence,
                            "score": item.score,
                            "semantic_score_reason": item.reason,
                        }
                        for item in list(object_candidates)[:5]
                    ],
                },
            )

        scene = scenegraph_reasoning.get("scene_description")
        native_object_count = (
            len(scene)
            if isinstance(scene, list)
            else int(scenegraph_reasoning.get("object_count", len(world.semantic_objects)) or 0)
        )
        if frontiers and not object_candidates and native_object_count < 6:
            visual_choice = self.visual_reasoner.fallback_choice(
                goal,
                world,
                object_candidates,
                frontiers,
                "ConceptGraph对象图还在在线积累，当前有效语义对象只有%d个，先发布栅格frontier评分结果继续探索"
                % native_object_count,
            )
        else:
            visual_choice = self.visual_reasoner.choose(goal, world, object_candidates, frontiers)
        metadata = dict(visual_choice.metadata)
        if metadata.get("used_fallback"):
            raise RuntimeError(
                "视觉语言模型frontier决策不可用，拒绝退回轻量规则决策: %s"
                % str(metadata.get("error") or visual_choice.reason)
            )
        scenegraph_note = scenegraph_frontier_explanation(scenegraph_reasoning)
        if scenegraph_reasoning.get("enabled") and not scenegraph_reasoning.get("ok") and not scenegraph_waiting_for_objects:
            scenegraph_note = (
                "；原生ConceptGraph场景图planner本轮未返回可解析结果，frontier选择继续由视觉语言模型和栅格评分完成: %s"
                % str(scenegraph_reasoning.get("error", "unknown error"))
            )
        metadata.update(
            {
                "reasoner": "conceptgraph_native_vlm",
                "primary": "vlm_frontier_until_native_objects",
                "used_fallback": bool(metadata.get("used_fallback", False)),
                "conceptgraph": conceptgraph_status,
                "conceptgraph_scenegraph_planner": scenegraph_reasoning,
                "native_scenegraph_waiting_for_objects": scenegraph_waiting_for_objects,
                "candidate_frontiers": metadata.get("candidate_frontiers")
                or candidate_frontiers_payload(frontiers, world),
                "scenegraph_note": scenegraph_note,
            }
        )
        return ReasonerChoice(
            target_type=visual_choice.target_type,
            target_id=visual_choice.target_id,
            reason=(
                "原生ConceptGraph对象图尚未确认目标，使用视觉语言模型在LIO安全frontier候选中选择；%s%s"
                % (visual_choice.reason, scenegraph_note)
            ),
            metadata=metadata,
        )


class LLMCandidateReasoner:
    """Optional high-level selector that can only choose from safe candidates."""

    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        fallback: Optional[RuleBasedReasoner] = None,
        max_objects: int = 5,
        max_frontiers: int = 8,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        self.client = client
        self.fallback = fallback or RuleBasedReasoner()
        self.max_objects = int(max_objects)
        self.max_frontiers = int(max_frontiers)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)

    def choose(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
    ) -> ReasonerChoice:
        fallback_choice = self.fallback.choose(goal, world, object_candidates, frontiers)
        if not self.client.available:
            return with_reason_prefix(
                fallback_choice,
                "LLM未配置，使用规则选择",
                metadata={
                    "reasoner": "llm",
                    "model": client_model_name(self.client),
                    "used_fallback": True,
                    "error": "api key is not configured",
                },
            )
        valid_ids = {
            "object": {item.id for item in object_candidates},
            "frontier": {item.id for item in frontiers},
        }
        if not valid_ids["object"] and not valid_ids["frontier"]:
            return fallback_choice

        request = self._request_payload(goal, world, object_candidates, frontiers)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是服务机器人未知环境搜索的高层决策器。"
                    "只能从给定 object_candidates 或 frontier_candidates 中选择一个候选ID。"
                    "禁止输出速度、任意新坐标或底盘控制指令。"
                    "必须说明为什么所选候选的语义价值高：引用候选中的语义评分说明或邻近语义证据，"
                    "不能只写“语义分数高”。"
                    "所有自然语言内容必须是简体中文，除了候选ID本身外不要夹英文。"
                    "原因里不要复述输入字段名，信息增益、路径代价、风险、语义收益都用中文表达。"
                    "只输出一行JSON对象，推荐格式为 "
                    "{\"目标类型\":\"目标物体或探索边界\",\"候选编号\":\"候选ID\","
                    "\"原因\":\"总原因\",\"语义依据\":\"为什么语义价值高\","
                    "\"地图依据\":\"地图/信息增益依据\",\"避重依据\":\"避免重复探索依据\"}。"
                ),
            },
            {
                "role": "user",
                "content": json.dumps(request, ensure_ascii=False),
            },
        ]
        try:
            content, _ = self.client.chat(messages, max_tokens=self.max_tokens, temperature=self.temperature)
            raw_data = parse_json_response(content)
            data = normalize_reasoner_response(raw_data)
            selected = selected_candidate_payload(data.get("target_type"), data.get("target_id"), world, object_candidates, frontiers)
            choice = self._choice_from_response(
                data,
                valid_ids,
                metadata={
                    "reasoner": "llm",
                    "model": client_model_name(self.client),
                    "used_fallback": False,
                    "request_payload": request,
                    "raw_response": compact_model_text(content),
                    "parsed_response": data,
                    "raw_parsed_response": raw_data,
                    "selected_candidate": selected,
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                },
            )
            return choice
        except Exception as exc:
            return with_reason_prefix(
                fallback_choice,
                "LLM选择失败，使用规则选择: %s" % exc,
                metadata={
                    "reasoner": "llm",
                    "model": client_model_name(self.client),
                    "used_fallback": True,
                    "error": str(exc),
                    "selected_candidate": selected_candidate_payload(
                        fallback_choice.target_type, fallback_choice.target_id, world, object_candidates, frontiers
                    ),
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                },
            )

    def _request_payload(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
    ) -> dict:
        return {
            "goal": goal,
            "robot_pose": {
                "x": world.pose.x,
                "y": world.pose.y,
                "yaw": world.pose.yaw,
            },
            "map_stats": world.map_stats(),
            "selection_rules": [
                "优先选择与用户目标语义最匹配的目标物体候选",
                "没有目标物体候选时选择信息增益高且风险低的探索边界候选",
                "候选编号必须从候选列表复制，不能创造新编号",
            ],
            "object_candidates": [
                {
                    "id": item.id,
                    "label": item.label,
                    "position": list(item.object_position),
                    "confidence": item.confidence,
                    "score": item.score,
                    "reason": item.reason,
                }
                for item in list(object_candidates)[: self.max_objects]
            ],
            "frontier_candidates": [
                {
                    "id": item.id,
                    "position": list(item.centroid_world),
                    "information_gain": item.information_gain,
                    "travel_cost": item.travel_cost,
                    "risk_score": item.risk_score,
                    "semantic_score": item.semantic_score,
                    "score": item.score,
                    "nearby_objects": item.nearby_objects,
                    "nearby_semantic_evidence": frontier_semantic_evidence(item, world),
                    "semantic_score_reason": frontier_semantic_score_reason(item, world),
                    "score_reason": frontier_score_reason(item, world),
                }
                for item in list(frontiers)[: self.max_frontiers]
            ],
            "search_history": {
                "visited_goal_count": len(world.history.visited_goals),
                "failed_goal_count": len(world.history.failed_goals),
                "rejected_objects": list(world.history.rejected_objects)[-10:],
            },
            "required_output": {
                "目标类型": "只能写目标物体或探索边界",
                "候选编号": "必须原样复制输入里的候选ID",
                "原因": "简体中文总结，必须点名候选ID，并说明主要语义/地图原因",
                "语义依据": "说明为什么语义价值高；引用邻近语义证据中的类别、置信度、距离；没有证据时明确说明",
                "地图依据": "说明信息增益、路径代价、风险对该候选的影响",
                "避重依据": "说明为什么不是重复探索，或解释已尝试/已访问/失败惩罚",
            },
        }

    def _choice_from_response(self, data: dict, valid_ids: dict, metadata: Optional[Dict[str, object]] = None) -> ReasonerChoice:
        data = normalize_reasoner_response(data)
        target_type = str(data.get("target_type", "")).strip().lower()
        target_id = str(data.get("target_id", "")).strip()
        reason = str(data.get("reason", "语言模型选择候选目标")).strip()
        if target_type not in {"object", "frontier"}:
            raise ValueError("invalid target_type: %s" % target_type)
        if target_id not in valid_ids[target_type]:
            raise ValueError("target_id is not in candidate set: %s" % target_id)
        return ReasonerChoice(target_type=target_type, target_id=target_id, reason=reason, metadata=dict(metadata or {}))


class VisualCandidateReasoner:
    """VLM semantic selector over safe frontier/object candidates.

    This reasoner does not generate coordinates.  It receives the current RGB
    view plus candidates already produced by the map/frontier layers, and may
    only return one existing candidate id.
    """

    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        image_provider: Callable[[], List[np.ndarray]],
        fallback: Optional[RuleBasedReasoner] = None,
        max_objects: int = 5,
        max_frontiers: int = 8,
        max_tokens: int = 512,
        temperature: float = 0.0,
        max_image_side: int = 640,
    ) -> None:
        self.client = client
        self.image_provider = image_provider
        self.fallback = fallback or RuleBasedReasoner()
        self.max_objects = int(max_objects)
        self.max_frontiers = int(max_frontiers)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.max_image_side = int(max_image_side)

    def fallback_choice(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
        reason: str,
    ) -> ReasonerChoice:
        fallback_choice = self.fallback.choose(goal, world, object_candidates, frontiers)
        return with_reason_prefix(
            fallback_choice,
            reason,
            metadata={
                "reasoner": "vlm_frontier",
                "model": client_model_name(self.client),
                "used_fallback": True,
                "error": reason,
                "selected_candidate": selected_candidate_payload(
                    fallback_choice.target_type,
                    fallback_choice.target_id,
                    world,
                    object_candidates,
                    frontiers,
                ),
                "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                "request_payload": visual_request_payload(
                    goal,
                    world,
                    object_candidates,
                    frontiers,
                    self.max_objects,
                    self.max_frontiers,
                ),
            },
        )

    def choose(
        self,
        goal: str,
        world: WorldModel,
        object_candidates: Sequence[ObjectCandidate],
        frontiers: Sequence[Frontier],
    ) -> ReasonerChoice:
        fallback_choice = self.fallback.choose(goal, world, object_candidates, frontiers)
        if not self.client.available:
            return with_reason_prefix(
                fallback_choice,
                "VLM未配置，使用规则选择",
                metadata={
                    "reasoner": "vlm_frontier",
                    "model": client_model_name(self.client),
                    "used_fallback": True,
                    "error": "api key is not configured",
                },
            )
        valid_ids = {
            "object": {item.id for item in object_candidates},
            "frontier": {item.id for item in frontiers},
        }
        if not valid_ids["object"] and not valid_ids["frontier"]:
            return fallback_choice
        images = self.image_provider()
        if not images:
            return with_reason_prefix(
                fallback_choice,
                "没有可用RGB图像，使用规则选择",
                metadata={
                    "reasoner": "vlm_frontier",
                    "model": client_model_name(self.client),
                    "used_fallback": True,
                    "error": "no RGB image available",
                },
            )

        request = visual_request_payload(goal, world, object_candidates, frontiers, self.max_objects, self.max_frontiers)
        image_url = encode_image_data_url(images[-1], max_side=self.max_image_side)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是服务机器人完全未知环境探索的视觉语义决策器。"
                    "你只能从给定 object_candidates 或 frontier_candidates 中选择一个候选ID。"
                    "frontier_candidates 已经过栅格地图和安全距离过滤，代表可探索未知边界。"
                    "优先选择最可能通向用户目标或高价值区域的候选，同时避免已尝试/已失败/已知区域。"
                    "禁止输出速度、坐标、角度或新候选。"
                    "必须说明为什么所选候选的语义价值高：引用候选中的语义评分说明或邻近语义证据，"
                    "不能只写“语义分数高”。"
                    "所有自然语言内容必须是简体中文，除了候选ID本身外不要夹英文。"
                    "原因里不要复述输入字段名，信息增益、路径代价、风险、语义收益都用中文表达。"
                    "只输出一行JSON对象，推荐格式为 "
                    "{\"目标类型\":\"目标物体或探索边界\",\"候选编号\":\"候选ID\","
                    "\"原因\":\"总原因\",\"语义依据\":\"为什么语义价值高\","
                    "\"地图依据\":\"地图/信息增益依据\",\"避重依据\":\"避免重复探索依据\"}。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(request, ensure_ascii=False),
                    },
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]
        try:
            content, _ = self.client.chat(messages, max_tokens=self.max_tokens, temperature=self.temperature)
            raw_data = parse_json_response(content)
            data = normalize_reasoner_response(raw_data)
            selected = selected_candidate_payload(data.get("target_type"), data.get("target_id"), world, object_candidates, frontiers)
            return choice_from_response(
                data,
                valid_ids,
                "VLM选择候选",
                metadata={
                    "reasoner": "vlm_frontier",
                    "model": client_model_name(self.client),
                    "used_fallback": False,
                    "request_payload": request,
                    "raw_response": compact_model_text(content),
                    "parsed_response": data,
                    "raw_parsed_response": raw_data,
                    "selected_candidate": selected,
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                    "image_count": len(images),
                },
            )
        except Exception as exc:
            return with_reason_prefix(
                fallback_choice,
                "VLM选择失败，使用规则选择: %s" % exc,
                metadata={
                    "reasoner": "vlm_frontier",
                    "model": client_model_name(self.client),
                    "used_fallback": True,
                    "error": str(exc),
                    "selected_candidate": selected_candidate_payload(
                        fallback_choice.target_type, fallback_choice.target_id, world, object_candidates, frontiers
                    ),
                    "candidate_frontiers": candidate_frontiers_payload(frontiers, world),
                },
            )


def visual_request_payload(
    goal: str,
    world: WorldModel,
    object_candidates: Sequence[ObjectCandidate],
    frontiers: Sequence[Frontier],
    max_objects: int,
    max_frontiers: int,
) -> dict:
    return {
        "goal": goal,
        "robot_pose": {
            "x": world.pose.x,
            "y": world.pose.y,
            "yaw": world.pose.yaw,
        },
        "map_stats": world.map_stats(),
        "known_environment_memory": {
            "attempted_goal_count": len(world.history.attempted_goals),
            "visited_goal_count": len(world.history.visited_goals),
            "failed_goal_count": len(world.history.failed_goals),
            "rejected_objects": list(world.history.rejected_objects)[-10:],
            "rule": "避免选择已尝试、已访问或已失败惩罚很高的探索边界；除非没有其他选择",
        },
        "selection_rules": [
            "如果目标物体候选明确匹配目标，优先选择该目标物体",
            "否则根据当前RGB视野、目标语义和候选方位选择最有探索价值的探索边界",
            "避免选择已尝试、已失败或信息增益很低的探索边界",
            "解释语义收益时必须引用邻近语义证据中的物体类别、置信度和距离；如果为空，明确说没有邻近语义证据",
            "候选编号必须从候选列表复制，不能创造新编号",
        ],
        "object_candidates": [
            {
                "id": item.id,
                "label": item.label,
                "position": list(item.object_position),
                "confidence": item.confidence,
                "score": item.score,
                "reason": item.reason,
            }
            for item in list(object_candidates)[: int(max_objects)]
        ],
        "frontier_candidates": [
            frontier_payload(item, world)
            for item in list(frontiers)[: int(max_frontiers)]
        ],
        "required_output": {
            "目标类型": "只能写目标物体或探索边界",
            "候选编号": "必须原样复制输入里的候选ID",
            "原因": "简体中文总结，必须点名候选ID，并说明主要语义/地图原因",
            "语义依据": "说明为什么语义价值高；引用邻近语义证据中的类别、置信度、距离；没有证据时明确说明",
            "地图依据": "说明信息增益、路径代价、风险对该候选的影响",
            "避重依据": "说明为什么不是重复探索，或解释已尝试/已访问/失败惩罚",
        },
    }


def frontier_payload(frontier: Frontier, world: WorldModel) -> dict:
    dx = float(frontier.centroid_world[0] - world.pose.x)
    dy = float(frontier.centroid_world[1] - world.pose.y)
    bearing = normalize_angle(math.atan2(dy, dx) - world.pose.yaw)
    return {
        "id": frontier.id,
        "position": list(frontier.centroid_world),
        "direction_hint": direction_hint(bearing),
        "bearing_deg": round(math.degrees(bearing), 1),
        "information_gain": frontier.information_gain,
        "travel_cost": frontier.travel_cost,
        "attempt_penalty": frontier.attempt_penalty,
        "revisit_penalty": frontier.revisit_penalty,
        "failed_penalty": frontier.failed_penalty,
        "risk_score": frontier.risk_score,
        "semantic_score": frontier.semantic_score,
        "score": frontier.score,
        "nearby_objects": frontier.nearby_objects,
        "nearby_semantic_evidence": frontier_semantic_evidence(frontier, world),
        "semantic_score_reason": frontier_semantic_score_reason(frontier, world),
        "score_reason": frontier_score_reason(frontier, world),
    }


def candidate_frontiers_payload(frontiers: Sequence[Frontier], world: WorldModel, limit: int = 8) -> List[dict]:
    return [frontier_payload(item, world) for item in list(frontiers)[: int(limit)]]


def conceptgraph_scene_description(world: WorldModel, limit: int = 30) -> List[dict]:
    rows = []
    for idx, obj in enumerate(list(world.semantic_objects.values())[: int(limit)]):
        if obj.status not in {"active", "verified"}:
            continue
        tag = obj.label or (obj.class_names[0] if obj.class_names else "object")
        rows.append(
            {
                "id": obj.id,
                "bbox_extent": [round(float(v), 3) for v in obj.bbox_extent],
                "bbox_center": [round(float(v), 3) for v in obj.bbox_center],
                "object_tag": tag,
                "caption": obj.caption or tag,
                "class_candidates": list(obj.class_names[:6]),
                "num_observations": int(obj.num_observations),
                "feature_model": obj.feature_model,
            }
        )
    return rows


def conceptgraph_planner_prompt() -> str:
    return (
        "The input to the model is a 3D scene described in a JSON format. "
        "Each entry in the JSON describes one object in the scene, with the following five fields: "
        "1. \"id\": a unique object id "
        "2. \"bbox_extent\": extents of the 3D bounding box for the object "
        "3. \"bbox_center\": centroid of the 3D bounding box for the object "
        "4. \"object_tag\": a brief tag categorizing the object "
        "5. \"caption\": a brief caption for the object. "
        "For each user question, respond with a JSON dictionary with fields "
        "\"inferred_query\", \"relevant_objects\", \"query_achievable\", "
        "\"final_relevant_objects\", and \"explanation\"."
    )


def scenegraph_explanation_for_candidate(scenegraph_reasoning: Dict[str, object], candidate_id: str) -> str:
    if not scenegraph_reasoning.get("enabled"):
        return ""
    if not scenegraph_reasoning.get("ok"):
        error = str(scenegraph_reasoning.get("error", "") or "未得到原生场景图planner返回")
        return "；原生ConceptGraph场景图planner未完成: %s" % error
    relevant = [str(item) for item in _as_list(scenegraph_reasoning.get("final_relevant_objects"))]
    explanation = str(scenegraph_reasoning.get("explanation", "") or "")
    if candidate_id in relevant:
        return "；原生ConceptGraph场景图planner也将该对象列为相关对象: %s" % explanation
    if relevant:
        return "；原生ConceptGraph场景图planner返回相关对象 %s，当前执行候选仍需满足OpenCLIP特征门禁" % ", ".join(relevant[:5])
    return "；原生ConceptGraph场景图planner没有给出可执行目标对象"


def scenegraph_frontier_explanation(scenegraph_reasoning: Dict[str, object]) -> str:
    if not scenegraph_reasoning.get("enabled"):
        return ""
    if scenegraph_is_waiting_for_native_objects(scenegraph_reasoning):
        return "；原生ConceptGraph对象图还没有生成对象，当前只用LIO栅格frontier推进探索，等待下一轮原生对象图更新"
    if not scenegraph_reasoning.get("ok"):
        error = str(scenegraph_reasoning.get("error", "") or "未得到原生场景图planner返回")
        return "；原生ConceptGraph场景图planner未完成: %s" % error
    relevant = [str(item) for item in _as_list(scenegraph_reasoning.get("final_relevant_objects"))]
    explanation = str(scenegraph_reasoning.get("explanation", "") or "")
    if relevant:
        return "；原生ConceptGraph场景图planner认为可能相关对象为 %s，说明: %s" % (
            ", ".join(relevant[:5]),
            explanation,
        )
    return "；原生ConceptGraph场景图planner没有确认目标对象，因此继续探索"


def scenegraph_is_waiting_for_native_objects(scenegraph_reasoning: Dict[str, object]) -> bool:
    if not scenegraph_reasoning.get("enabled"):
        return False
    if int(scenegraph_reasoning.get("object_count") or 0) == 0:
        return True
    error = str(scenegraph_reasoning.get("error", "") or "")
    return "对象图为空" in error or "object graph" in error.lower() and "empty" in error.lower()


def _as_list(value: object) -> List[object]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if value in (None, ""):
        return []
    return [value]


def frontier_semantic_evidence(frontier: Frontier, world: WorldModel) -> List[dict]:
    if frontier.semantic_evidence:
        return list(frontier.semantic_evidence)
    evidence = []
    center = np.asarray(frontier.centroid_world, dtype=float)
    for object_id in frontier.nearby_objects:
        obj = world.semantic_objects.get(object_id)
        if obj is None:
            evidence.append({"id": object_id, "label": "unknown", "confidence": 0.0, "distance_m": None})
            continue
        distance = float(np.linalg.norm(center - np.asarray(obj.position, dtype=float)))
        evidence.append(
            {
                "id": obj.id,
                "label": obj.label,
                "confidence": round(float(obj.confidence), 3),
                "distance_m": round(distance, 2),
                "status": obj.status,
            }
        )
    evidence.sort(key=lambda item: (safe_sort_float(item.get("distance_m")), -safe_sort_float(item.get("confidence"))))
    return evidence


def frontier_semantic_score_reason(frontier: Frontier, world: WorldModel) -> str:
    if frontier.semantic_reason:
        return frontier.semantic_reason
    evidence = frontier_semantic_evidence(frontier, world)
    if not evidence:
        return "附近没有已建图语义实体，semantic_score=%.2f；语义分不高，主要依赖信息增益/安全性。 " % frontier.semantic_score
    parts = []
    for item in evidence[:4]:
        parts.append(
            "%s(%s, conf=%.2f, dist=%sm)"
            % (
                item.get("label", "unknown"),
                item.get("id", "-"),
                safe_sort_float(item.get("confidence")),
                item.get("distance_m", "-"),
            )
        )
    return "semantic_score=%.2f，来自附近语义实体: %s；分数为这些实体置信度的累加。 " % (
        frontier.semantic_score,
        ", ".join(parts),
    )


def frontier_score_reason(frontier: Frontier, world: WorldModel) -> str:
    memory = []
    if frontier.attempt_penalty:
        memory.append("已尝试惩罚=%.1f" % frontier.attempt_penalty)
    if frontier.revisit_penalty:
        memory.append("已访问惩罚=%.1f" % frontier.revisit_penalty)
    if frontier.failed_penalty:
        memory.append("失败惩罚=%.1f" % frontier.failed_penalty)
    if not memory:
        memory.append("无明显重复探索惩罚")
    semantic_reason = frontier_semantic_score_reason(frontier, world)
    return (
        "score=%.2f；信息增益=%.1f，路径代价=%.2f，风险=%.2f，语义收益=%.2f；%s"
        % (
            frontier.score,
            frontier.information_gain,
            frontier.travel_cost,
            frontier.risk_score,
            frontier.semantic_score,
            "，".join(memory),
        )
    ) + "；" + semantic_reason


def safe_sort_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1e9


def selected_candidate_payload(
    target_type: object,
    target_id: object,
    world: WorldModel,
    object_candidates: Sequence[ObjectCandidate],
    frontiers: Sequence[Frontier],
) -> dict:
    target_type = normalize_target_type(target_type)
    target_id = str(target_id or "").strip()
    if target_type == "frontier":
        for item in frontiers:
            if item.id == target_id:
                return frontier_payload(item, world)
    if target_type == "object":
        for item in object_candidates:
            if item.id != target_id:
                continue
            dx = float(item.object_position[0] - world.pose.x)
            dy = float(item.object_position[1] - world.pose.y)
            bearing = normalize_angle(math.atan2(dy, dx) - world.pose.yaw)
            return {
                "id": item.id,
                "label": item.label,
                "position": list(item.object_position),
                "direction_hint": direction_hint(bearing),
                "bearing_deg": round(math.degrees(bearing), 1),
                "confidence": item.confidence,
                "score": item.score,
                "reason": item.reason,
                "semantic_score_reason": item.reason,
            }
    return {}


def direction_hint(relative_bearing_rad: float) -> str:
    deg = math.degrees(relative_bearing_rad)
    if -25.0 <= deg <= 25.0:
        return "front"
    if 25.0 < deg <= 75.0:
        return "front_left"
    if -75.0 <= deg < -25.0:
        return "front_right"
    if deg > 75.0:
        return "left_or_behind"
    return "right_or_behind"


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def choice_from_response(
    data: dict,
    valid_ids: dict,
    default_reason: str,
    metadata: Optional[Dict[str, object]] = None,
) -> ReasonerChoice:
    data = normalize_reasoner_response(data)
    target_type = str(data.get("target_type", "")).strip().lower()
    target_id = str(data.get("target_id", "")).strip()
    reason = str(data.get("reason", default_reason)).strip()
    if target_type not in {"object", "frontier"}:
        raise ValueError("invalid target_type: %s" % target_type)
    if target_id not in valid_ids[target_type]:
        raise ValueError("target_id is not in candidate set: %s" % target_id)
    return ReasonerChoice(target_type=target_type, target_id=target_id, reason=reason, metadata=dict(metadata or {}))


def normalize_reasoner_response(data: dict) -> dict:
    """Accept Chinese or legacy English response fields, then expose stable keys."""
    if not isinstance(data, dict):
        return {}
    normalized = dict(data)
    aliases = {
        "target_type": ["target_type", "目标类型", "目标类别", "类型"],
        "target_id": ["target_id", "候选编号", "候选ID", "目标编号", "目标ID", "编号"],
        "reason": ["reason", "原因", "总原因", "选择原因"],
        "semantic_reason": ["semantic_reason", "语义依据", "语义原因", "语义价值依据"],
        "map_reason": ["map_reason", "地图依据", "地图原因", "信息增益依据"],
        "memory_reason": ["memory_reason", "避重依据", "避免重复探索依据", "记忆依据"],
    }
    for canonical, keys in aliases.items():
        for key in keys:
            if key in data and data.get(key) not in (None, ""):
                normalized[canonical] = data.get(key)
                break
    normalized["target_type"] = normalize_target_type(normalized.get("target_type"))
    for key in ("target_id", "reason", "semantic_reason", "map_reason", "memory_reason"):
        if key in normalized:
            normalized[key] = str(normalized.get(key) or "").strip()
    return normalized


def normalize_target_type(value: object) -> str:
    text = str(value or "").strip().lower()
    if "frontier" in text or ("探索" in text and ("边界" in text or "前沿" in text)) or "未知边界" in text:
        return "frontier"
    if "object" in text or "物体" in text or "对象" in text:
        return "object"
    aliases = {
        "object": "object",
        "target": "object",
        "目标物体": "object",
        "目标对象": "object",
        "物体": "object",
        "对象": "object",
        "目标": "object",
        "frontier": "frontier",
        "frontier_candidate": "frontier",
        "探索边界": "frontier",
        "未知边界": "frontier",
        "边界": "frontier",
        "前沿": "frontier",
        "探索前沿": "frontier",
    }
    return aliases.get(text, text)


def with_reason_prefix(
    choice: ReasonerChoice,
    prefix: str,
    metadata: Optional[Dict[str, object]] = None,
) -> ReasonerChoice:
    merged = dict(choice.metadata)
    merged.update(metadata or {})
    return ReasonerChoice(
        target_type=choice.target_type,
        target_id=choice.target_id,
        reason="%s；%s" % (prefix, choice.reason),
        metadata=merged,
    )


def compact_model_text(text: str, max_chars: int = 800) -> str:
    clean = " ".join((text or "").strip().split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3] + "..."


def client_model_name(client: object) -> str:
    return str(getattr(client, "model", "") or "unknown")
