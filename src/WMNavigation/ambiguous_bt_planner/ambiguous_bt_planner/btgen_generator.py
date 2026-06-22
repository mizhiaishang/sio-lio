from __future__ import annotations

from html import escape

from ambiguous_bt_planner.models import Intent


class BTGenStyleGenerator:
    """Deterministic BTGen-style XML composer using a legal primitive catalog.

    This is the local generator. It mirrors BTGenBot's output contract: produce
    BehaviorTree.CPP XML from a task description and primitive set. A future LLM
    adapter can replace this class while keeping the validator and CLI unchanged.
    """

    def generate(self, intent: Intent) -> str:
        if intent.task_type == "firefighting":
            return self._firefighting_tree(intent)
        if intent.task_type == "generic_task":
            return self._generic_task_tree(intent)
        if intent.task_type == "search_target":
            return self._search_tree(intent)
        if intent.task_type == "patrol_area":
            return self._patrol_tree(intent)
        if intent.task_type == "clarify_required" or intent.ambiguity_level == "high":
            return self._clarify_tree(intent)
        return self._target_tree(intent)

    def _target_tree(self, intent: Intent) -> str:
        category = escape(intent.target_category)
        policy = escape(intent.ordering)
        inspect = ""
        if intent.inspection_required:
            inspect = f"""
        <InspectTarget target="{category}"/>
        <TargetVerified/>"""
        return f"""<root BTCPP_format="4">
  <BehaviorTree>
    <Fallback>
      <Sequence>
        <WorldModelReady/>
        <ParseInstruction text="{escape(intent.raw_instruction)}"/>
        <QuerySemanticCandidates category="{category}"/>
        <HasSemanticCandidate/>
        <RankCandidates policy="{policy}"/>
        <SelectCandidate/>
        <ComputeViewGoal standoff_m="1.0"/>
        <GoalReachable/>
        <RetryUntilSuccessful num_attempts="2">
          <MoveTo goal="selected_view_goal"/>
        </RetryUntilSuccessful>
        <ArrivedAtGoal/>{inspect}
        <ReportResult/>
      </Sequence>
      <Sequence>
        <SelectNextCandidate/>
        <ComputeViewGoal standoff_m="1.0"/>
        <RetryUntilSuccessful num_attempts="1">
          <MoveTo goal="selected_view_goal"/>
        </RetryUntilSuccessful>
        <ReportResult/>
      </Sequence>
      <AskClarification missing="target_or_candidate"/>
      <ReportFailure/>
    </Fallback>
  </BehaviorTree>
</root>"""

    def _search_tree(self, intent: Intent) -> str:
        category = escape(intent.target_category)
        if category == "unknown":
            category = "target"
        return f"""<root BTCPP_format="4">
  <BehaviorTree>
    <Fallback>
      <Sequence>
        <WorldModelReady/>
        <ParseInstruction text="{escape(intent.raw_instruction)}"/>
        <QuerySemanticCandidates category="{category}"/>
        <HasSemanticCandidate/>
        <RankCandidates policy="confidence_then_distance"/>
        <SelectCandidate/>
        <ComputeViewGoal standoff_m="1.0"/>
        <RetryUntilSuccessful num_attempts="2">
          <MoveTo goal="selected_view_goal"/>
        </RetryUntilSuccessful>
        <ArrivedAtGoal/>
        <InspectTarget target="{category}"/>
        <TargetVerified/>
        <ReportResult/>
      </Sequence>
      <Sequence>
        <WorldModelReady/>
        <ExtractFrontiers/>
        <HasFrontier/>
        <ScoreFrontiers/>
        <SelectFrontier/>
        <RetryUntilSuccessful num_attempts="2">
          <MoveTo goal="selected_frontier"/>
        </RetryUntilSuccessful>
        <UpdateWorldModel/>
      </Sequence>
      <AskClarification missing="target_category_or_search_area"/>
      <ReportFailure/>
    </Fallback>
  </BehaviorTree>
</root>"""

    def _patrol_tree(self, intent: Intent) -> str:
        area = escape(intent.area_scope)
        return f"""<root BTCPP_format="4">
  <BehaviorTree>
    <Sequence>
      <WorldModelReady/>
      <ParseInstruction text="{escape(intent.raw_instruction)}"/>
      <Fallback>
        <Sequence>
          <ExtractFrontiers/>
          <HasFrontier/>
          <ScoreFrontiers/>
          <SelectFrontier/>
          <RetryUntilSuccessful num_attempts="1">
            <MoveTo goal="selected_frontier"/>
          </RetryUntilSuccessful>
          <UpdateWorldModel/>
        </Sequence>
        <ReportFailure/>
      </Fallback>
      <ReportResult/>
    </Sequence>
  </BehaviorTree>
</root>"""

    def _clarify_tree(self, intent: Intent) -> str:
        missing = escape(",".join(intent.missing_slots) or "target_category")
        return f"""<root BTCPP_format="4">
  <BehaviorTree>
    <Fallback>
      <Sequence>
        <ParseInstruction text="{escape(intent.raw_instruction)}"/>
        <AskClarification missing="{missing}"/>
      </Sequence>
      <ReportFailure/>
    </Fallback>
  </BehaviorTree>
</root>"""

    def _firefighting_tree(self, intent: Intent) -> str:
        return f"""<root BTCPP_format="4">
  <BehaviorTree>
    <Fallback>
      <Sequence>
        <WorldModelReady/>
        <ParseInstruction text="{escape(intent.raw_instruction)}"/>
        <RaiseFireAlert/>

        <Fallback>
          <Sequence>
            <QuerySemanticCandidates category="fire_extinguisher"/>
            <HasExtinguisherCandidate/>
            <RankCandidates policy="nearest_reachable"/>
            <SelectCandidate/>
            <ComputeViewGoal standoff_m="0.6"/>
            <GoalReachable/>
            <RetryUntilSuccessful num_attempts="2">
              <MoveTo goal="selected_view_goal"/>
            </RetryUntilSuccessful>
            <PickExtinguisher/>
            <ExtinguisherSecured/>
          </Sequence>
          <Sequence>
            <AskClarification missing="fire_extinguisher_location"/>
            <ReportFailure/>
          </Sequence>
        </Fallback>

        <Fallback>
          <Sequence>
            <QuerySemanticCandidates category="fire"/>
            <HasSemanticCandidate/>
            <RankCandidates policy="risk_then_distance"/>
            <SelectCandidate/>
          </Sequence>
          <Sequence>
            <SearchFireSource area="nearby"/>
            <HasSemanticCandidate/>
            <SelectCandidate/>
          </Sequence>
        </Fallback>

        <ComputeViewGoal standoff_m="2.0"/>
        <GoalReachable/>
        <RetryUntilSuccessful num_attempts="2">
          <MoveTo goal="selected_view_goal"/>
        </RetryUntilSuccessful>
        <ArrivedAtGoal/>
        <AssessFireSafety/>
        <FireRiskAcceptable/>

        <RetryUntilSuccessful num_attempts="2">
          <Sequence>
            <DischargeExtinguisher/>
            <InspectTarget target="fire"/>
            <FireExtinguished/>
          </Sequence>
        </RetryUntilSuccessful>

        <ReturnExtinguisher/>
        <ReportResult/>
      </Sequence>

      <Sequence>
        <EvacuateAndAlert/>
        <ReportFailure/>
      </Sequence>
    </Fallback>
  </BehaviorTree>
</root>"""

    def _generic_task_tree(self, intent: Intent) -> str:
        category = escape(intent.target_category if intent.target_category != "unknown" else "task_target")
        skill = escape(self._generic_skill(intent))
        return f"""<root BTCPP_format="4">
  <BehaviorTree>
    <Fallback>
      <Sequence>
        <WorldModelReady/>
        <ParseInstruction text="{escape(intent.raw_instruction)}"/>
        <DecomposeTask task="{escape(intent.raw_instruction)}"/>

        <Fallback>
          <Sequence>
            <InferRequiredResources/>
            <ResolveResourceCandidates/>
            <HasRequiredResource/>
            <PrepareResources/>
          </Sequence>
          <AskClarification missing="required_resource_or_permission"/>
        </Fallback>

        <Fallback>
          <Sequence>
            <ResolveTaskTarget/>
            <QuerySemanticCandidates category="{category}"/>
            <HasSemanticCandidate/>
            <RankCandidates policy="{escape(intent.ordering)}"/>
            <SelectCandidate/>
          </Sequence>
          <Sequence>
            <ExtractFrontiers/>
            <HasFrontier/>
            <ScoreFrontiers/>
            <SelectFrontier/>
            <RetryUntilSuccessful num_attempts="1">
              <MoveTo goal="selected_frontier"/>
            </RetryUntilSuccessful>
            <UpdateWorldModel/>
            <ResolveTaskTarget/>
          </Sequence>
        </Fallback>

        <ComputeViewGoal standoff_m="1.0"/>
        <GoalReachable/>
        <RetryUntilSuccessful num_attempts="2">
          <MoveTo goal="selected_view_goal"/>
        </RetryUntilSuccessful>
        <ArrivedAtGoal/>
        <AssessTaskSafety/>
        <TaskExecutable/>

        <RetryUntilSuccessful num_attempts="2">
          <Sequence>
            <ExecuteTaskSkill skill="{skill}"/>
            <VerifyTaskDone/>
            <TaskDone/>
          </Sequence>
        </RetryUntilSuccessful>

        <CleanupTask/>
        <ReportResult/>
      </Sequence>

      <Sequence>
        <EscalateToHuman/>
        <ReportFailure/>
      </Sequence>
    </Fallback>
  </BehaviorTree>
</root>"""

    @staticmethod
    def _generic_skill(intent: Intent) -> str:
        text = intent.raw_instruction
        if any(word in text for word in ("清理", "垃圾", "污渍", "整理")):
            return "clean_or_tidy"
        if any(word in text for word in ("漏水", "积水")):
            return "contain_water_leak"
        if any(word in text for word in ("准备", "会议")):
            return "prepare_space"
        if any(word in text for word in ("修", "维修")):
            return "inspect_and_repair"
        return "general_assist"
