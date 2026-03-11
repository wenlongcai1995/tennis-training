from __future__ import annotations

from .schemas import AppConfig


def clip_filter_args(clip_duration: float, config: AppConfig) -> tuple[str | None, str | None]:
    if config.export.transition_mode != "fade":
        return None, None

    fade = min(config.export.fade_seconds, max(0.0, clip_duration / 4.0))
    if fade <= 0.0 or clip_duration <= fade * 2:
        return None, None

    video_filter = f"fade=t=in:st=0:d={fade},fade=t=out:st={clip_duration - fade}:d={fade}"
    audio_filter = f"afade=t=in:st=0:d={fade},afade=t=out:st={clip_duration - fade}:d={fade}"
    return video_filter, audio_filter
