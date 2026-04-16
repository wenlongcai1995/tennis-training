from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .ingest import run_cmd
from .schemas import AppConfig, Segment
from .transitions import clip_filter_args


def export_clips(input_video: Path, segments: list[Segment], workdir: Path, config: AppConfig) -> list[Path]:
    clips_dir = workdir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_paths: list[Path] = []
    for idx, seg in enumerate(segments, start=1):
        clip_path = clips_dir / f"clip_{idx:03d}.mp4"
        duration = max(0.0, seg.end - seg.start)
        vf, af = clip_filter_args(duration, config)

        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{seg.start:.3f}",
            "-i",
            str(input_video),
            "-t",
            f"{duration:.3f}",
            "-r",
            str(config.export.output_fps),
            "-c:v",
            config.export.video_codec,
            "-c:a",
            config.export.audio_codec,
            "-b:a",
            config.export.audio_bitrate,
            "-movflags",
            "+faststart",
        ]
        if vf:
            cmd.extend(["-vf", vf])
        if af:
            cmd.extend(["-af", af])
        cmd.append(str(clip_path))

        run_cmd(cmd)
        clip_paths.append(clip_path)

    (workdir / "export_manifest.json").write_text(
        json.dumps([str(p) for p in clip_paths], indent=2), encoding="utf-8"
    )
    return clip_paths


def concat_clips(clip_paths: list[Path], output_path: Path) -> None:
    if not clip_paths:
        raise ValueError("No clips to concatenate.")

    list_file = output_path.parent / "concat.txt"

    def ffmpeg_concat_escape(path: Path) -> str:
        # ffmpeg concat demuxer: single quotes inside path need escaping as '\'' 
        return str(path.resolve()).replace("'", "'\\''")

    lines = [f"file '{ffmpeg_concat_escape(path)}'" for path in clip_paths]
    list_file.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, text=True, capture_output=True)
    if result.returncode != 0:
        # Fall back to re-encode if stream copy fails.
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(output_path),
            ]
        )
