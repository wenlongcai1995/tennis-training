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

        if row.motion_score >= t.rally_motion:
            score += 1.2
            reasons.append("high_motion")
        elif row.motion_score >= t.low_motion:
            score += 0.5
            reasons.append("moderate_motion")
        else:
            score -= 0.8
            reasons.append("low_motion")

        if row.pulse_count >= t.rally_pulses:
            score += 1.0
            reasons.append("audio_pulses")
        elif row.pulse_count == 1:
            score += 0.2
            reasons.append("weak_pulse")
        else:
            score -= 0.4
            reasons.append("no_pulse")

        if row.silence_ratio > 0.75:
            score -= 1.0
            reasons.append("mostly_silent")
        elif row.silence_ratio < 0.2:
            score += 0.3
            reasons.append("active_audio")

        if row.speech_like_ratio > t.speech_like_ratio:
            score -= 0.3
            reasons.append("speech_like")

        if score >= 1.2:
            label = "rally"
        elif score <= -0.6:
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
