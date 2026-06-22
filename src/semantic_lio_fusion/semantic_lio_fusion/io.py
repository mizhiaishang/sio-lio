from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from semantic_lio_fusion.domain import SemanticKeyframe


def save_keyframes_json(keyframes: Iterable[SemanticKeyframe], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([item.to_dict() for item in keyframes], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
