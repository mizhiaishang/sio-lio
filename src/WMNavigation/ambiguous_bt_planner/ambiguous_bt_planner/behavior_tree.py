from __future__ import annotations

from html import escape
from typing import Dict, Iterable, List

from ambiguous_bt_planner.models import ActionStep, BehaviorTreeNode, Intent


class BehaviorTreeBuilder:
    """Builds a decision tree with retry, fallback, and clarification branches."""

    def build(self, intent: Intent, actions: List[ActionStep]) -> BehaviorTreeNode:
        if intent.task_type == "clarify_required" or intent.ambiguity_level == "high":
            return self._clarification_tree(actions)
        if intent.task_type == "patrol_area":
            return self._patrol_tree(actions)
        if intent.task_type == "search_target":
            return self._search_tree(actions)
        return self._target_tree(actions, inspect=intent.inspection_required)

    def to_xml(self, root: BehaviorTreeNode) -> str:
        lines = ['<root BTCPP_format="4">', '  <BehaviorTree ID="%s">' % escape(root.name)]
        lines.extend(self._node_to_xml(root, indent=4))
        lines.append("  </BehaviorTree>")
        lines.append("</root>")
        return "\n".join(lines)

    def _target_tree(self, actions: List[ActionStep], inspect: bool) -> BehaviorTreeNode:
        execute_children = [
            self._condition("WorldModelReady"),
            self._action("ResolveCandidates"),
            self._condition("HasCandidate"),
            self._action("RankCandidates"),
            self._action("SelectTarget"),
            self._action("ComputeGoal"),
            self._retry(self._action("NavigateToGoal"), attempts=2),
            self._condition("ArrivedAtGoal"),
        ]
        if inspect:
            execute_children.append(
                BehaviorTreeNode(
                    "Fallback",
                    "InspectOrTryNext",
                    children=[
                        BehaviorTreeNode(
                            "Sequence",
                            "InspectTargetSequence",
                            children=[
                                self._action("InspectTarget"),
                                self._condition("TargetConfirmed"),
                            ],
                        ),
                        self._action("SelectNextCandidate"),
                    ],
                )
            )
        execute_children.append(self._action("ReportResult"))

        return BehaviorTreeNode(
            "Fallback",
            "HandleAmbiguousTargetTask",
            params=self._summary_params(actions),
            children=[
                BehaviorTreeNode("Sequence", "ExecuteBestCandidate", children=execute_children),
                BehaviorTreeNode(
                    "Sequence",
                    "TryAlternativeCandidate",
                    children=[
                        self._condition("HasRemainingCandidate"),
                        self._action("SelectNextCandidate"),
                        self._action("ComputeGoal"),
                        self._retry(self._action("NavigateToGoal"), attempts=1),
                        self._action("ReportPartialResult"),
                    ],
                ),
                self._action("AskClarification"),
                self._action("ReportFailure"),
            ],
        )

    def _search_tree(self, actions: List[ActionStep]) -> BehaviorTreeNode:
        return BehaviorTreeNode(
            "Fallback",
            "SearchUnknownEnvironment",
            params=self._summary_params(actions),
            children=[
                BehaviorTreeNode(
                    "Sequence",
                    "VerifyKnownCandidateFirst",
                    children=[
                        self._condition("WorldModelReady"),
                        self._action("QuerySeenCandidates"),
                        self._condition("HasCandidate"),
                        self._action("SelectTarget"),
                        self._retry(self._action("NavigateToGoal"), attempts=2),
                        self._action("VerifyTarget"),
                        self._condition("TargetConfirmed"),
                        self._action("ReportResult"),
                    ],
                ),
                BehaviorTreeNode(
                    "Sequence",
                    "ExploreFrontierThenVerify",
                    children=[
                        self._action("ExtractFrontiers"),
                        self._condition("HasFrontier"),
                        self._action("ScoreSearchGoals"),
                        self._action("SelectSearchGoal"),
                        self._retry(self._action("NavigateToGoal"), attempts=2),
                        self._action("UpdateWorldModel"),
                        self._action("VerifyTarget"),
                    ],
                ),
                self._action("AskClarification"),
                self._action("ReportFailure"),
            ],
        )

    def _patrol_tree(self, actions: List[ActionStep]) -> BehaviorTreeNode:
        return BehaviorTreeNode(
            "Sequence",
            "PatrolAreaTask",
            params=self._summary_params(actions),
            children=[
                self._condition("WorldModelReady"),
                self._action("ResolvePatrolScope"),
                self._action("BuildVisitRoute"),
                BehaviorTreeNode(
                    "Repeat",
                    "VisitRouteUntilDone",
                    params={"until": "route_done"},
                    children=[
                        BehaviorTreeNode(
                            "Fallback",
                            "VisitOrSkipGoal",
                            children=[
                                BehaviorTreeNode(
                                    "Sequence",
                                    "VisitAndInspect",
                                    children=[
                                        self._action("VisitNextGoal"),
                                        self._retry(self._action("NavigateToGoal"), attempts=1),
                                        self._action("InspectArea"),
                                        self._action("RecordInspectionResult"),
                                    ],
                                ),
                                self._action("SkipGoalAndContinue"),
                            ],
                        )
                    ],
                ),
                self._action("ReportSummary"),
            ],
        )

    def _clarification_tree(self, actions: List[ActionStep]) -> BehaviorTreeNode:
        return BehaviorTreeNode(
            "Fallback",
            "ClarifyAmbiguousInstruction",
            params=self._summary_params(actions),
            children=[
                BehaviorTreeNode(
                    "Sequence",
                    "UseSafeDefault",
                    children=[
                        self._condition("DefaultCompletionAllowed"),
                        self._action("ProposeDefault"),
                        self._action("ReplanWithDefault"),
                    ],
                ),
                BehaviorTreeNode(
                    "Sequence",
                    "AskUser",
                    children=[
                        self._action("AskClarification"),
                        self._action("WaitUserResponse"),
                        self._action("ReplanWithUserResponse"),
                    ],
                ),
                self._action("ReportFailure"),
            ],
        )

    def _node_to_xml(self, node: BehaviorTreeNode, indent: int) -> List[str]:
        space = " " * indent
        tag = self._xml_tag(node)
        attrs = self._xml_attrs(node.params)
        if not node.children:
            return [f"{space}<{tag}{attrs}/>"]
        lines = [f"{space}<{tag}{attrs}>"]
        for child in node.children:
            lines.extend(self._node_to_xml(child, indent + 2))
        lines.append(f"{space}</{tag}>")
        return lines

    @staticmethod
    def _xml_tag(node: BehaviorTreeNode) -> str:
        if node.node_type in {"Sequence", "Fallback", "RetryUntilSuccessful", "Repeat"}:
            return node.node_type
        return node.name

    @staticmethod
    def _xml_attrs(params: Dict[str, object]) -> str:
        if not params:
            return ""
        parts = []
        for key, value in params.items():
            parts.append('%s="%s"' % (escape(str(key)), escape(str(value))))
        return " " + " ".join(parts)

    @staticmethod
    def _summary_params(actions: Iterable[ActionStep]) -> Dict[str, object]:
        return {"steps": len(list(actions))}

    @staticmethod
    def _condition(name: str) -> BehaviorTreeNode:
        return BehaviorTreeNode("Condition", name)

    @staticmethod
    def _action(name: str) -> BehaviorTreeNode:
        return BehaviorTreeNode("Action", name)

    @staticmethod
    def _retry(child: BehaviorTreeNode, attempts: int) -> BehaviorTreeNode:
        return BehaviorTreeNode(
            "RetryUntilSuccessful",
            "RetryUntilSuccessful",
            params={"num_attempts": attempts},
            children=[child],
        )
