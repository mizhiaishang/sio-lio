from __future__ import annotations

import os
import re
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ambiguous_bt_planner.btgen_spec import BTGenerationSpec
from ambiguous_bt_planner.validator import BehaviorTreeValidator, ValidationResult


@dataclass(frozen=True)
class LLMGenerationResult:
    xml: str
    raw_response: str
    validation: ValidationResult
    attempts: int
    used_llm: bool
    fallback_reason: str = ""


class OpenAICompatibleBTGenerator:
    """BTGenBot-style LLM generator with validation and repair.

    Environment defaults match the parent WMNavigation project:
    GEMINI_BASE_URL, GEMINI_API_KEY, and BTGEN_MODEL.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url_env: str = "GLM_BASE_URL",
        api_key_env: str = "GLM_API_KEY",
        model_env: str = "GLM_MODEL",
        max_repair_attempts: int = 1,
    ) -> None:
        load_env_file()
        self.model = model or first_env(
            [model_env, "OPENAI_CHAT_MODEL", "INFINI_AI_CHAT_MODEL", "BTGEN_MODEL", "ZHIPUAI_MODEL"],
            "glm-5.1",
        )
        self.base_url = first_env(
            [
                base_url_env,
                "OPENAI_API_BASE",
                "OPENAI_BASE_URL",
                "INFINI_AI_BASE_URL",
                "ZHIPUAI_BASE_URL",
                "ZHIPU_BASE_URL",
                "BTGEN_BASE_URL",
                "GEMINI_BASE_URL",
            ],
            "",
        )
        self.api_key = first_env(
            [
                api_key_env,
                "OPENAI_API_KEY",
                "API_KEY",
                "INFINI_AI_API_KEY",
                "ZHIPUAI_API_KEY",
                "ZHIPU_API_KEY",
                "BTGEN_API_KEY",
                "GEMINI_API_KEY",
            ],
            "",
        )
        self.max_repair_attempts = max_repair_attempts
        self.validator = BehaviorTreeValidator()

    def available(self) -> bool:
        return bool(self.base_url and self.api_key and "YOUR_" not in self.base_url and "YOUR_" not in self.api_key)

    def generate(self, spec: BTGenerationSpec) -> LLMGenerationResult:
        if not self.available():
            return LLMGenerationResult(
                xml="",
                raw_response="",
                validation=ValidationResult(False, ["LLM endpoint is not configured"]),
                attempts=0,
                used_llm=False,
            fallback_reason="Set OPENAI_API_KEY or source env_vars.private.bash to enable LLM generation.",
            )

        prompt = spec.prompt()
        raw = self._chat(prompt)
        xml = extract_xml(raw)
        validation = self.validator.validate(xml) if xml else ValidationResult(False, ["BT XML not found"])

        attempts = 1
        while not validation.ok and attempts <= self.max_repair_attempts:
            repair_prompt = self._repair_prompt(spec, raw, validation)
            raw = self._chat(repair_prompt)
            xml = extract_xml(raw)
            validation = self.validator.validate(xml) if xml else ValidationResult(False, ["BT XML not found"])
            attempts += 1

        return LLMGenerationResult(
            xml=xml,
            raw_response=raw,
            validation=validation,
            attempts=attempts,
            used_llm=True,
        )

    def _chat(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You generate valid BehaviorTree.CPP XML. Return XML only.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 1600,
            "stream": False,
        }
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError("LLM HTTP %s: %s" % (exc.code, body[:500])) from exc
        choices = data.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {}) or {}
        return str(message.get("content") or message.get("reasoning_content") or "")

    @staticmethod
    def _repair_prompt(spec: BTGenerationSpec, raw_response: str, validation: ValidationResult) -> str:
        return "\n\n".join(
            [
                "The previous behavior tree was invalid. Repair it.",
                "Validation errors:\n" + "\n".join("- " + item for item in validation.errors),
                "Validation warnings:\n" + "\n".join("- " + item for item in validation.warnings),
                "Previous response:\n" + raw_response,
                "Original generation prompt:\n" + spec.prompt(),
                "Return only corrected BehaviorTree.CPP XML.",
            ]
        )


def extract_xml(text: str) -> str:
    match = re.search(r"<root\b.*?</root>", text or "", flags=re.DOTALL)
    if not match:
        return ""
    return match.group(0).strip()


def load_env_file() -> None:
    """Load simple KEY=VALUE pairs from nearby .env files without extra deps."""

    if os.environ.get("AMBIGUOUS_BT_SKIP_ENV_FILE") == "1":
        return
    worktree_root = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))
    candidates = [
        Path.cwd() / ".env",
        Path.cwd().parent / ".env",
        worktree_root / "src" / "WMNavigation" / ".env",
        worktree_root / "deps" / "conceptgraph" / "env_vars.private.bash",
        worktree_root / "deps" / "conceptgraph" / "env_vars.semantic_lio.bash",
    ]
    for path in candidates:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.replace("export ", "").strip()
            value = value.strip().strip('"').strip("'")
            if value.startswith("$"):
                value = os.environ.get(value[1:], value)
            os.environ.setdefault(key, value)


def first_env(keys, default: str) -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default
