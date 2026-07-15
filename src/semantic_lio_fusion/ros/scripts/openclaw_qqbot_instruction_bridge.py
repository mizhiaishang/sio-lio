#!/usr/bin/env python3
"""Bridge OpenClaw QQBot task messages into ROS.

OpenClaw stores QQBot conversations as JSONL session files.  This bridge tails
those session files and publishes robot-task-like QQ messages to a ROS String
topic.  It deliberately stays outside the OpenClaw package so QQBot credentials
and channel internals do not need to be modified.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from semantic_lio_fusion import rclpy_compat as ros
from std_msgs.msg import String


WORKTREE_ROOT = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))
DEFAULT_OPENCLAW_SESSIONS = str(WORKTREE_ROOT / "openclaw" / ".openclaw" / "agents" / "main" / "sessions")
DEFAULT_STATE_PATH = "/tmp/openclaw_qqbot_instruction_bridge_seen.json"

DEFAULT_PREFIXES = (
    "机器人任务",
    "机器人指令",
    "机器人",
    "导航任务",
    "执行任务",
    "/robot",
    "/task",
    "/wmnav",
    "wmnav",
)

TASK_ACTION_WORDS = (
    "找",
    "寻找",
    "搜索",
    "拿",
    "取",
    "带",
    "送",
    "去",
    "导航",
    "巡检",
    "检查",
    "看看",
    "靠近",
    "带回",
)

REQUEST_HINTS = (
    "我想",
    "帮我",
    "请",
    "麻烦",
    "机器人",
)

PROJECT_WORDS = (
    "openclaw",
    "qqbot",
    "codex",
    "代码",
    "文档",
    "项目",
    "日志",
    "报错",
    "进程",
    "实现",
    "修改",
    "删除",
    "重启",
    "启动",
    "截屏",
    "5903",
    "5904",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-dir", default=DEFAULT_OPENCLAW_SESSIONS)
    parser.add_argument("--state-path", default=DEFAULT_STATE_PATH)
    parser.add_argument("--topic", default="/semantic_lio_fusion/qqbot_instruction")
    parser.add_argument("--poll-sec", type=float, default=1.0)
    parser.add_argument("--require-prefix", action="store_true")
    parser.add_argument("--no-natural", action="store_true", help="Disable heuristic natural-language task detection.")
    parser.add_argument("--publish-existing", action="store_true", help="Publish matching messages that already exist in session logs.")
    parser.add_argument("--once", action="store_true", help="Scan once and exit, useful for tests.")
    args = parser.parse_args(ros.myargv()[1:])

    ros.init_node("openclaw_qqbot_instruction_bridge", anonymous=False)
    args.require_prefix = bool(args.require_prefix or ros.get_param("~require_prefix", False))
    if ros.get_param("~no_natural", False):
        args.no_natural = True
    if ros.get_param("~publish_existing", False):
        args.publish_existing = True
    publisher = ros.Publisher(args.topic, String, queue_size=10, latch=True)
    sessions_dir = Path(args.sessions_dir).expanduser()
    state_path = Path(args.state_path).expanduser()
    seen = load_seen(state_path)
    ros.loginfo(
        "OpenClaw QQBot instruction bridge started: sessions=%s topic=%s require_prefix=%s",
        sessions_dir,
        args.topic,
        args.require_prefix,
    )
    if not seen and not args.publish_existing:
        primed = 0
        for _payload in scan_new_instructions(
            sessions_dir=sessions_dir,
            seen=seen,
            require_prefix=args.require_prefix,
            allow_natural=not args.no_natural,
        ):
            primed += 1
        if primed:
            save_seen(state_path, seen)
        ros.loginfo("OpenClaw QQBot bridge primed existing matching messages: %d", primed)

    while not ros.is_shutdown():
        published = 0
        for payload in scan_new_instructions(
            sessions_dir=sessions_dir,
            seen=seen,
            require_prefix=args.require_prefix,
            allow_natural=not args.no_natural,
        ):
            publisher.publish(String(data=json.dumps(payload, ensure_ascii=False)))
            published += 1
            ros.loginfo(
                "published QQBot instruction from %s: %s",
                payload.get("chat_id") or payload.get("session_file"),
                payload.get("instruction"),
            )
        if published:
            save_seen(state_path, seen)
        if args.once:
            break
        ros.sleep(max(0.1, float(args.poll_sec)))


def scan_new_instructions(
    sessions_dir: Path,
    seen: Dict[str, float],
    require_prefix: bool,
    allow_natural: bool,
) -> Iterable[Dict[str, object]]:
    if not sessions_dir.exists():
        return
    files = sorted(sessions_dir.glob("*.jsonl"), key=lambda item: item.stat().st_mtime)
    for path in files:
        for event in read_jsonl(path):
            key, payload = instruction_from_event(path, event, require_prefix=require_prefix, allow_natural=allow_natural)
            if not key or not payload:
                continue
            if key in seen:
                continue
            seen[key] = time.time()
            yield payload


def read_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except Exception:
                    continue
                if isinstance(data, dict):
                    yield data
    except OSError:
        return


def instruction_from_event(
    path: Path,
    event: Dict[str, object],
    require_prefix: bool,
    allow_natural: bool,
) -> Tuple[str, Optional[Dict[str, object]]]:
    if event.get("type") != "message":
        return "", None
    message = event.get("message")
    if not isinstance(message, dict) or message.get("role") != "user":
        return "", None
    text = visible_user_text(message)
    if not text:
        return "", None
    metadata = conversation_metadata(text)
    chat_id = str(metadata.get("chat_id") or "")
    if chat_id and not chat_id.startswith("qqbot:"):
        return "", None
    if not chat_id and "qqbot" not in str(event).lower():
        return "", None
    clean_text = strip_openclaw_metadata(text)
    instruction, trigger = extract_task_instruction(clean_text, require_prefix=require_prefix, allow_natural=allow_natural)
    if not instruction:
        return "", None
    message_id = str(metadata.get("message_id") or event.get("id") or "")
    key = "%s:%s:%s" % (path.name, message_id or event.get("timestamp") or "", instruction)
    payload = {
        "instruction": instruction,
        "source": "openclaw_qqbot",
        "trigger": trigger,
        "chat_id": chat_id,
        "message_id": message_id,
        "sender_id": metadata.get("sender_id") or metadata.get("sender") or "",
        "timestamp": metadata.get("timestamp") or message.get("timestamp") or event.get("timestamp") or "",
        "session_file": str(path),
        "raw_text": clean_text,
        "received_at": time.time(),
    }
    return key, payload


def visible_user_text(message: Dict[str, object]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def conversation_metadata(text: str) -> Dict[str, object]:
    marker = "Conversation info"
    idx = text.find(marker)
    if idx < 0:
        return {}
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text[idx:], re.DOTALL)
    if not fenced:
        return {}
    try:
        data = json.loads(fenced.group(1))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def strip_openclaw_metadata(text: str) -> str:
    if "Conversation info" not in text and "Sender (untrusted metadata)" not in text:
        return text.strip()
    last_fence = text.rfind("```")
    if last_fence < 0:
        return text.strip()
    return text[last_fence + 3 :].strip()


def extract_task_instruction(text: str, require_prefix: bool, allow_natural: bool) -> Tuple[str, str]:
    cleaned = normalize_spaces(text)
    if not cleaned:
        return "", ""
    for prefix in DEFAULT_PREFIXES:
        if cleaned.lower().startswith(prefix.lower()):
            rest = cleaned[len(prefix) :].lstrip(" ：:，,;-")
            return (rest.strip(), prefix) if rest.strip() else ("", "")
    if require_prefix or not allow_natural:
        return "", ""
    if looks_like_robot_task(cleaned):
        return cleaned, "natural_language_task"
    return "", ""


def looks_like_robot_task(text: str) -> bool:
    lower = text.lower()
    if len(text) > 96:
        return False
    if any(word in lower for word in PROJECT_WORDS):
        return False
    if not any(hint in text for hint in REQUEST_HINTS):
        return False
    return any(word in text for word in TASK_ACTION_WORDS)


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def load_seen(path: Path) -> Dict[str, float]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): float(value or 0.0) for key, value in data.items()}


def save_seen(path: Path, seen: Dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    recent = sorted(seen.items(), key=lambda item: item[1], reverse=True)[:2000]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(recent), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
