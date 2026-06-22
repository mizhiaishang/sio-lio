from __future__ import annotations

import argparse
import json
from pathlib import Path

from ambiguous_bt_planner.btgen_spec import BTGenerationSpec, default_one_shot
from ambiguous_bt_planner.planner import AmbiguousInstructionPlanner
from ambiguous_bt_planner.primitives import PrimitiveCatalog


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a fuzzy instruction into action sequence and behavior tree."
    )
    parser.add_argument("instruction", nargs="?", help="Fuzzy user instruction, e.g. 找个会议室看看")
    parser.add_argument("--instruction", dest="instruction_opt", help="Same as positional instruction")
    parser.add_argument("--format", choices=("json", "xml", "summary", "prompt"), default="json")
    parser.add_argument(
        "--generator",
        choices=("local", "llm", "auto"),
        default="local",
        help="local uses deterministic fallback, llm calls OpenAI-compatible endpoint, auto uses LLM when configured.",
    )
    parser.add_argument("--model", help="LLM model name. Defaults to BTGEN_MODEL or gpt-4o-mini.")
    parser.add_argument("--output", type=Path, help="Optional file path for result")
    args = parser.parse_args()

    instruction = args.instruction_opt or args.instruction
    if not instruction:
        raise SystemExit("Please provide an instruction.")

    result = AmbiguousInstructionPlanner().plan(instruction, generator=args.generator, model=args.model)
    if args.format == "xml":
        text = result.behavior_tree_xml
    elif args.format == "prompt":
        one_shot = default_one_shot()
        spec = BTGenerationSpec(
            task_description=instruction,
            intent=result.intent,
            primitive_catalog=PrimitiveCatalog(),
            one_shot_task=one_shot["task"],
            one_shot_tree=one_shot["tree"],
        )
        text = spec.prompt()
    elif args.format == "summary":
        text = _summary(result)
    else:
        text = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)

    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _summary(result) -> str:
    lines = [
        "Intent: %s / %s / ambiguity=%s / confidence=%.2f"
        % (
            result.intent.task_type,
            result.intent.target_category,
            result.intent.ambiguity_level,
            result.intent.confidence,
        ),
        "",
        "Action sequence:",
    ]
    for step in result.action_sequence:
        lines.append("- %s %s: %s" % (step.step_id, step.action_type, step.description))
    lines.extend(
        [
            "",
            "BTGen-style XML:",
            result.behavior_tree_xml,
            "",
            "Validation:",
            json.dumps(result.validation, ensure_ascii=False, indent=2),
            "",
            "Generation:",
            json.dumps(result.generation, ensure_ascii=False, indent=2),
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
