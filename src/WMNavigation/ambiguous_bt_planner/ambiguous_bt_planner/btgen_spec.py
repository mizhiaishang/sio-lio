from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from ambiguous_bt_planner.models import Intent
from ambiguous_bt_planner.primitives import PrimitiveCatalog


@dataclass(frozen=True)
class BTGenerationSpec:
    task_description: str
    intent: Intent
    primitive_catalog: PrimitiveCatalog
    one_shot_task: str
    one_shot_tree: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_description": self.task_description,
            "intent": self.intent.to_dict(),
            "primitive_catalog": self.primitive_catalog.to_dict(),
            "one_shot_task": self.one_shot_task,
            "one_shot_tree": self.one_shot_tree,
            "generation_rules": generation_rules(),
        }

    def prompt(self) -> str:
        return "\n\n".join(
            [
                "You are a behavior tree generator for a mobile robot.",
                self.primitive_catalog.prompt_block(),
                "Rules:\n" + "\n".join("- " + rule for rule in generation_rules()),
                "One-shot task:\n" + self.one_shot_task,
                "One-shot behavior tree:\n" + self.one_shot_tree,
                "New task:\n" + self.task_description,
                "Return only a BehaviorTree.CPP XML tree.",
            ]
        )


def generation_rules():
    return [
        "Use only the primitives listed in the catalog.",
        "Return valid XML with <root BTCPP_format=\"4\"> and one <BehaviorTree>.",
        "Use Sequence when all children must succeed in order.",
        "Use Fallback when a child may fail and another strategy should be tried.",
        "Wrap navigation actions with RetryUntilSuccessful when a retry is useful.",
        "For unknown-environment search, try known semantic candidates first, then frontier exploration.",
        "For vague instructions, include AskClarification or a safe default branch.",
        "Do not generate velocity commands or low-level robot control nodes.",
    ]


def default_one_shot() -> Dict[str, str]:
    return {
        "task": "Search for a printer in an unknown environment. If a known printer candidate exists, go inspect it. Otherwise explore frontiers until a candidate appears.",
        "tree": """<root BTCPP_format=\"4\">
  <BehaviorTree>
    <Fallback>
      <Sequence>
        <WorldModelReady/>
        <QuerySemanticCandidates category=\"printer\"/>
        <HasSemanticCandidate/>
        <RankCandidates policy=\"confidence_then_distance\"/>
        <SelectCandidate/>
        <ComputeViewGoal standoff_m=\"1.0\"/>
        <RetryUntilSuccessful num_attempts=\"2\">
          <MoveTo goal=\"selected_view_goal\"/>
        </RetryUntilSuccessful>
        <ArrivedAtGoal/>
        <InspectTarget target=\"printer\"/>
        <TargetVerified/>
        <ReportResult/>
      </Sequence>
      <Sequence>
        <WorldModelReady/>
        <ExtractFrontiers/>
        <HasFrontier/>
        <ScoreFrontiers/>
        <SelectFrontier/>
        <RetryUntilSuccessful num_attempts=\"2\">
          <MoveTo goal=\"selected_frontier\"/>
        </RetryUntilSuccessful>
        <UpdateWorldModel/>
      </Sequence>
      <ReportFailure/>
    </Fallback>
  </BehaviorTree>
</root>""",
    }
