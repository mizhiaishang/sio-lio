from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional


class SearchRunLogger:
    """Append-only search event logger for online debugging and replay."""

    def __init__(self, output_dir: Optional[str] = None, enabled: bool = True) -> None:
        self.enabled = bool(enabled) and bool(output_dir)
        self.output_dir = Path(output_dir).expanduser() if output_dir else None
        if self.enabled and self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.events_path = self.output_dir / "search_events.jsonl"
            self.latest_path = self.output_dir / "latest_status.json"
        else:
            self.events_path = None
            self.latest_path = None

    def write(self, result: Dict[str, object]) -> None:
        if not self.enabled or self.events_path is None or self.latest_path is None:
            return
        payload = dict(result)
        payload.setdefault("wall_time", time.time())
        line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        self.latest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
