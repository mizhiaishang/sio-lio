from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


class OpenAICompatibleChatClient:
    """Small OpenAI-compatible chat client used by optional search plugins.

    The core patrol/search stack must work without network access, so callers
    should treat this client as optional and keep deterministic fallbacks.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: float = 30.0,
        api_key_env: str = "OPENAI_API_KEY",
        base_url_envs: Iterable[str] = ("OPENAI_API_BASE", "OPENAI_BASE_URL"),
        model_env: str = "OPENAI_CHAT_MODEL",
        env_file: Optional[str] = None,
    ) -> None:
        if env_file:
            load_env_file(Path(env_file))
        self.api_key = api_key or os.environ.get(api_key_env, "") or first_env(("API_KEY", "INFINI_AI_API_KEY"))
        self.base_url = (
            base_url
            or first_env(base_url_envs)
            or first_env(("INFINI_AI_BASE_URL",))
            or "https://cloud.infini-ai.com/maas/v1"
        ).rstrip("/")
        self.model = model or os.environ.get(model_env, "") or os.environ.get("INFINI_AI_CHAT_MODEL", "") or "glm-5.1"
        self.timeout_sec = float(timeout_sec)

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def chat(
        self,
        messages: List[Dict[str, object]],
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Tuple[str, Dict[str, object]]:
        if not self.available:
            raise RuntimeError("OPENAI_API_KEY is not configured")
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError("LLM HTTP %s: %s" % (exc.code, body[:500])) from exc
        return extract_message_text(data), data


def extract_message_text(data: Dict[str, object]) -> str:
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if content:
        return str(content)
    reasoning_content = message.get("reasoning_content")
    if reasoning_content:
        return str(reasoning_content)
    return ""


def parse_json_response(text: str) -> Dict[str, object]:
    """Parse a JSON object from a model response."""

    text = (text or "").strip()
    text = strip_code_fence(text)
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        objects = scan_json_objects(text)
        if not objects:
            raise
        data = objects[-1]
    if not isinstance(data, dict):
        raise ValueError("LLM response must be a JSON object")
    return data


def strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def scan_json_objects(text: str) -> List[Dict[str, object]]:
    decoder = json.JSONDecoder()
    objects: List[Dict[str, object]] = []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    return objects


def load_env_file(path: Path) -> None:
    """Load simple shell-style env files without executing them."""

    _load_env_file(path, set())


def _load_env_file(path: Path, visited: Set[Path]) -> None:
    path = path.expanduser().resolve()
    if path in visited:
        return
    visited.add(path)
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("source "):
            sourced = strip_shell_quotes(expand_env_value(line[len("source ") :].strip()))
            source_path = Path(sourced)
            if not source_path.is_absolute():
                source_path = path.parent / source_path
            _load_env_file(source_path, visited)
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = expand_env_value(strip_shell_quotes(value.strip()))
        if key and key not in os.environ:
            os.environ[key] = value


def strip_shell_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def expand_env_value(value: str) -> str:
    value = expand_shell_default_vars(value)
    value = os.path.expandvars(value)
    value = os.path.expanduser(value)
    return value


def expand_shell_default_vars(value: str) -> str:
    """Expand the small ${VAR:-default} subset used by env files."""

    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)[:-]-(.*?)\}")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        current = os.environ.get(name, "")
        return current if current else default

    previous = None
    while previous != value:
        previous = value
        value = pattern.sub(replace, value)
    return value


def first_env(names: Iterable[str]) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return ""
