from __future__ import annotations

import json
from pathlib import Path

from .schemas import AppConfig, Segment, WindowDecision


def merge_rally_segments(decisions: list[WindowDecision], duration: float, config: AppConfig) -> list[Segment]:
    rules = config.segment_rules

    raw_segments: list[Segment] = []
    current: Segment | None = None

    for item in decisions:
        if item.label == "rally":
            if current is None:
                current = Segment(start=item.start, end=item.end, source_labels=[item.label])
            else:
                if item.start - current.end <= rules.merge_gap_seconds:
                    current.end = item.end
                    current.source_labels.append(item.label)
                else:
                    raw_segments.append(current)
                    current = Segment(start=item.start, end=item.end, source_labels=[item.label])
        else:
            if current is not None and item.start - current.end <= rules.merge_gap_seconds and item.label == "transition":
                current.end = item.end
                current.source_labels.append(item.label)
            elif current is not None:
                raw_segments.append(current)
                current = None

    if current is not None:
        raw_segments.append(current)

    final_segments: list[Segment] = []
    for seg in raw_segments:
        if seg.duration < rules.min_rally_duration:
            continue
        start = max(0.0, seg.start - rules.pre_buffer_seconds)
        end = min(duration, seg.end + rules.post_buffer_seconds)
        buffered = Segment(start=start, end=end, source_labels=seg.source_labels)
        if buffered.duration >= rules.min_clip_seconds:
            final_segments.append(buffered)

    final_segments.sort(key=lambda s: s.start)
    compacted: list[Segment] = []
    for seg in final_segments:
        if not compacted:
            compacted.append(seg)
            continue
        prev = compacted[-1]
        if seg.start <= prev.end + 0.2:
            prev.end = max(prev.end, seg.end)
            prev.source_labels.extend(seg.source_labels)
        else:
            compacted.append(seg)
    return compacted


def write_segments_json(segments: list[Segment], path: Path) -> None:
    payload = [s.model_dump() for s in segments]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
