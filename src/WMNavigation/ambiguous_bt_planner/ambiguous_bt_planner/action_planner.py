from __future__ import annotations

from typing import List

from ambiguous_bt_planner.models import ActionStep, Intent


class ActionSequencePlanner:
    """Turns normalized intent into executable high-level skills."""

    def build(self, intent: Intent) -> List[ActionStep]:
        if intent.task_type == "firefighting":
            return self._firefighting_sequence(intent)
        if intent.task_type == "generic_task":
            return self._generic_task_sequence(intent)
        if intent.task_type == "clarify_required" or intent.ambiguity_level == "high":
            return self._clarification_sequence(intent)
        if intent.task_type == "patrol_area":
            return self._patrol_sequence(intent)
        if intent.task_type == "search_target":
            return self._search_sequence(intent)
        if intent.task_type == "navigate_to_place":
            return self._navigation_sequence(intent)
        return self._inspection_sequence(intent)

    def _inspection_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "load_world_model", "加载世界模型、机器人位姿、已知语义对象"),
            self._step("02", "resolve_candidates", "根据目标类别检索候选对象", category=intent.target_category),
            self._step("03", "rank_candidates", "按照距离、区域偏好和置信度排序候选", ordering=intent.ordering),
            self._step("04", "select_target", "选择当前最优候选目标", fallback="select_next_candidate"),
            self._step("05", "compute_viewpoint", "生成目标外侧安全观察点", standoff_m=1.0),
            self._step("06", "navigate_to_goal", "导航到观察点", fallback="retry_or_select_next_candidate"),
            self._step("07", "inspect_target", "到达后进行视觉或语义确认", fallback="select_next_candidate"),
            self._step("08", "report_result", "汇报目标、位置和检查结果"),
        ]

    def _navigation_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "load_world_model", "加载世界模型、机器人位姿、已知语义对象"),
            self._step("02", "resolve_candidates", "根据目标类别检索候选地点", category=intent.target_category),
            self._step("03", "rank_candidates", "选择最合适的目标地点", ordering=intent.ordering),
            self._step("04", "compute_navigation_goal", "生成可达导航点", standoff_m=0.8),
            self._step("05", "navigate_to_goal", "导航到目标附近", fallback="retry_or_select_next_candidate"),
            self._step("06", "verify_arrival", "确认到达目标附近"),
            self._step("07", "report_result", "汇报到达结果"),
        ]

    def _search_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "load_world_model", "加载世界模型和搜索历史"),
            self._step("02", "query_seen_candidates", "优先查询已观测到的语义候选", category=intent.target_category),
            self._step("03", "extract_frontiers", "如果没有候选，提取未知区域 frontier"),
            self._step("04", "score_search_goals", "综合目标概率、距离、探索收益和失败历史打分"),
            self._step("05", "select_search_goal", "选择对象候选或 frontier 作为下一步目标"),
            self._step("06", "navigate_to_goal", "导航到搜索目标", fallback="mark_failed_and_replan"),
            self._step("07", "verify_target", "用视觉/语义模块确认是否找到目标", fallback="mark_rejected_and_continue"),
            self._step("08", "report_result", "找到目标则汇报，否则继续搜索"),
        ]

    def _patrol_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "load_world_model", "加载世界模型、占据栅格和语义地图"),
            self._step("02", "resolve_patrol_scope", "解析需要巡检的区域范围", area=intent.area_scope),
            self._step("03", "build_visit_route", "为区域内候选点生成访问路线"),
            self._step("04", "visit_next_goal", "选择路线中的下一个目标点"),
            self._step("05", "navigate_to_goal", "导航到巡检点", fallback="skip_goal_and_continue"),
            self._step("06", "inspect_area", "观察并记录该点附近语义信息"),
            self._step("07", "repeat_until_done", "重复直到路线完成或任务超时"),
            self._step("08", "report_summary", "输出巡检摘要和异常点"),
        ]

    def _clarification_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "analyze_missing_slots", "识别缺失槽位", missing_slots=list(intent.missing_slots)),
            self._step("02", "propose_default", "若允许自动补全，选择当前位置附近或前方区域作为默认目标"),
            self._step("03", "ask_clarification", "向用户询问目标类别或区域范围"),
            self._step("04", "wait_user_response", "收到补充信息后重新规划"),
        ]

    def _firefighting_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "load_world_model", "加载世界模型、机器人位姿、语义对象和安全状态"),
            self._step("02", "raise_fire_alert", "进入消防任务模式并记录/广播火警事件"),
            self._step("03", "query_extinguisher", "寻找最近可用灭火器", category="fire_extinguisher"),
            self._step("04", "navigate_to_extinguisher", "导航到灭火器位置", fallback="ask_human_or_report_failure"),
            self._step("05", "pick_extinguisher", "抓取或携带灭火器", fallback="ask_human_or_report_failure"),
            self._step("06", "search_fire_source", "寻找火点；若已知火点则直接选择，否则进行局部搜索", category="fire"),
            self._step("07", "navigate_to_safe_fire_standoff", "移动到火点安全距离外的灭火位置", standoff_m=2.0),
            self._step("08", "assess_fire_safety", "确认火势在机器人可处理范围内", fallback="evacuate_and_alert"),
            self._step("09", "discharge_extinguisher", "对准火点执行灭火动作", fallback="retry_or_evacuate"),
            self._step("10", "verify_fire_extinguished", "检查火焰/烟雾/温度，确认是否灭火成功", fallback="retry_or_alert"),
            self._step("11", "return_extinguisher", "将灭火器放回原处或指定安全点"),
            self._step("12", "report_result", "汇报灭火结果、火点位置和剩余风险"),
        ]

    def _generic_task_sequence(self, intent: Intent) -> List[ActionStep]:
        return [
            self._step("01", "load_world_model", "加载世界模型、机器人状态、语义地图和任务历史"),
            self._step("02", "decompose_task", "将模糊指令拆成目标、资源、执行动作、验证标准和收尾动作"),
            self._step("03", "infer_required_resources", "推断任务可能需要的工具、物品或前置条件"),
            self._step("04", "resolve_resource_candidates", "在语义地图中查找所需资源；没有资源则进入澄清或人工协助"),
            self._step("05", "prepare_resources", "导航到资源位置并获取/准备资源", fallback="ask_clarification_or_skip_resource"),
            self._step("06", "resolve_task_target", "查找任务目标或执行区域；未知时使用搜索/frontier/用户澄清"),
            self._step("07", "navigate_to_task_target", "导航到任务目标附近的安全执行点", fallback="replan_or_ask_human"),
            self._step("08", "assess_task_safety", "判断当前任务是否允许机器人执行", fallback="escalate_to_human"),
            self._step("09", "execute_task_skill", "调用与任务语义匹配的高层技能执行任务", fallback="retry_or_escalate"),
            self._step("10", "verify_task_done", "根据视觉/语义/状态反馈验证任务完成", fallback="retry_or_replan"),
            self._step("11", "cleanup_task", "归还工具、恢复现场或记录不可恢复状态"),
            self._step("12", "report_result", "汇报任务完成情况、使用资源、失败分支和残余风险"),
        ]

    @staticmethod
    def _step(step_id: str, action_type: str, description: str, fallback: str = None, **params) -> ActionStep:
        return ActionStep(
            step_id=step_id,
            action_type=action_type,
            description=description,
            params=params,
            fallback=fallback,
        )
