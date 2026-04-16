from __future__ import annotations

import csv
from pathlib import Path

from .schemas import AppConfig, FeatureRow, WindowDecision


def classify_windows(rows: list[FeatureRow], config: AppConfig) -> list[WindowDecision]:
    t = config.thresholds
    decisions: list[WindowDecision] = []

    for row in rows:
        reasons: list[str] = []
        score = 0.0

        if row.court_motion_score >= t.court_motion:
            score += 1.4
            reasons.append("court_motion")
        elif row.motion_score >= t.low_motion:
            score += 0.4
            reasons.append("some_motion")
        else:
            score -= 0.8
            reasons.append("low_motion")

        if row.active_cell_ratio >= t.active_cell_ratio:
            score += 1.0
            reasons.append("court_activity")
        else:
            score -= 0.6
            reasons.append("sparse_activity")

        if row.player_presence_ratio >= t.player_presence_ratio:
            score += 1.0
            reasons.append("player_motion")
        else:
            score -= 0.6
            reasons.append("no_player_motion")

        if row.direction_changes >= t.direction_changes:
            score += 0.8
            reasons.append("back_and_forth")

        if row.motion_score >= t.rally_motion:
            score += 0.4
            reasons.append("global_motion")

        if row.pulse_count >= t.rally_pulses:
            score += 0.2
            reasons.append("audio_pulses")

        if row.silence_ratio > 0.9:
            score -= 0.4
            reasons.append("mostly_silent")

        if row.speech_like_ratio > t.speech_like_ratio:
            score -= 0.1
            reasons.append("speech_like")

        if score >= 2.4:
            label = "rally"
        elif score <= 0.2:
            label = "idle"
        else:
            label = "transition"

        decisions.append(
            WindowDecision(
                start=row.start,
                end=row.end,
                label=label,
                score=score,
                reasons=reasons,
            )
        )
    return decisions


def write_windows_csv(decisions: list[WindowDecision], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "label", "score", "reasons"])
        for item in decisions:
            writer.writerow([
                f"{item.start:.3f}",
                f"{item.end:.3f}",
                item.label,
                f"{item.score:.6f}",
                ";".join(item.reasons),
            ])
