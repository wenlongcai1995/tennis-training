from __future__ import annotations

import re
from typing import Any


def instruction_to_overrides(instruction: str | None) -> dict[str, Any]:
    if not instruction:
        return {}

    text = instruction.lower().strip()
    overrides: dict[str, Any] = {}
    segment_rules: dict[str, Any] = {}
    export: dict[str, Any] = {}

    patterns = [
        (r"(连续对拉超过|超过|至少|minimum|min)\s*(\d+(?:\.\d+)?)\s*秒", "min_rally_duration"),
        (r"(前后各保留|前后保留|buffer)\s*(\d+(?:\.\d+)?)\s*秒", "buffer_both"),
        (r"(前保留|pre)\s*(\d+(?:\.\d+)?)\s*秒", "pre_buffer_seconds"),
        (r"(后保留|post)\s*(\d+(?:\.\d+)?)\s*秒", "post_buffer_seconds"),
        (r"(合并间隔|merge gap)\s*(\d+(?:\.\d+)?)\s*秒", "merge_gap_seconds"),
        (r"(最短片段|min clip)\s*(\d+(?:\.\d+)?)\s*秒", "min_clip_seconds"),
    ]

    for pattern, key in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        value = float(match.group(2))
        if key == "buffer_both":
            segment_rules["pre_buffer_seconds"] = value
            segment_rules["post_buffer_seconds"] = value
        else:
            segment_rules[key] = value

    if any(word in text for word in ["别太突兀", "淡入淡出", "fade", "smooth"]):
        export["transition_mode"] = "fade"
    if any(word in text for word in ["直接切", "硬切", "hard cut"]):
        export["transition_mode"] = "hard_cut"

    if segment_rules:
        overrides["segment_rules"] = segment_rules
    if export:
        overrides["export"] = export
    return overrides
