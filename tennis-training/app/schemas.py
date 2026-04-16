from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


WindowLabel = Literal["rally", "transition", "idle"]


class ProxyConfig(BaseModel):
    width: int = 960
    video_crf: int = 30
    audio_sample_rate: int = 16000
    audio_channels: int = 1


class ThresholdConfig(BaseModel):
    silence_rms: float = 0.012
    pulse_peak: float = 0.22
    low_motion: float = 0.8
    rally_motion: float = 1.5
    rally_pulses: int = 2
    speech_like_ratio: float = 0.9
    court_motion: float = 1.1
    active_cell_ratio: float = 0.12
    player_presence_ratio: float = 0.18
    direction_changes: float = 1.0


class SegmentRules(BaseModel):
    min_rally_duration: float = 5.0
    merge_gap_seconds: float = 1.5
    max_transition_windows: int = 2
    pre_buffer_seconds: float = 1.0
    post_buffer_seconds: float = 1.0
    min_clip_seconds: float = 4.0
    keep_longest_only: bool = True


class ExportConfig(BaseModel):
    output_fps: int = 30
    transition_mode: Literal["hard_cut", "fade"] = "fade"
    fade_seconds: float = 0.15
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"


class AppConfig(BaseModel):
    window_seconds: float = 2.0
    hop_seconds: float = 1.0
    proxy: ProxyConfig = Field(default_factory=ProxyConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    segment_rules: SegmentRules = Field(default_factory=SegmentRules)
    export: ExportConfig = Field(default_factory=ExportConfig)


class VideoMetadata(BaseModel):
    path: Path
    duration: float
    fps: float
    width: int
    height: int
    audio_sample_rate: int | None = None


class Artifacts(BaseModel):
    workdir: Path
    metadata_path: Path
    proxy_video_path: Path
    audio_path: Path


class FeatureRow(BaseModel):
    start: float
    end: float
    rms: float
    silence_ratio: float
    pulse_count: int
    motion_score: float
    speech_like_ratio: float
    court_motion_score: float
    active_cell_ratio: float
    player_presence_ratio: float
    direction_changes: float


class WindowDecision(BaseModel):
    start: float
    end: float
    label: WindowLabel
    score: float
    reasons: list[str]


class Segment(BaseModel):
    start: float
    end: float
    source_labels: list[WindowLabel] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)
