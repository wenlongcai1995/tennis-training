from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .schemas import Artifacts, AppConfig, VideoMetadata


class FFmpegError(RuntimeError):
    pass


def ensure_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise FFmpegError(f"Required tool '{name}' not found in PATH.")


def run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode != 0:
        raise FFmpegError(
            f"Command failed: {' '.join(args)}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return result


def probe_video(video_path: Path) -> VideoMetadata:
    ensure_tool("ffprobe")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,width,height,avg_frame_rate,sample_rate",
        "-of",
        "json",
        str(video_path),
    ]
    raw = run_cmd(cmd).stdout
    data = json.loads(raw)
    duration = float(data["format"]["duration"])

    video_stream = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio_stream = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)

    avg_frame_rate = video_stream.get("avg_frame_rate", "0/1")
    num, den = avg_frame_rate.split("/")
    fps = float(num) / float(den) if float(den) else 0.0

    return VideoMetadata(
        path=video_path,
        duration=duration,
        fps=fps,
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        audio_sample_rate=int(audio_stream["sample_rate"]) if audio_stream and audio_stream.get("sample_rate") else None,
    )


def write_metadata(metadata: VideoMetadata, path: Path) -> None:
    path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")


def build_proxy(video_path: Path, workdir: Path, config: AppConfig) -> Artifacts:
    ensure_tool("ffmpeg")
    workdir.mkdir(parents=True, exist_ok=True)

    metadata = probe_video(video_path)
    metadata_path = workdir / "metadata.json"
    write_metadata(metadata, metadata_path)

    proxy_video_path = workdir / "proxy.mp4"
    audio_path = workdir / "audio.wav"

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"scale='min({config.proxy.width},iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(config.proxy.video_crf),
            "-an",
            str(proxy_video_path),
        ]
    )

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            str(config.proxy.audio_channels),
            "-ar",
            str(config.proxy.audio_sample_rate),
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
    )

    return Artifacts(
        workdir=workdir,
        metadata_path=metadata_path,
        proxy_video_path=proxy_video_path,
        audio_path=audio_path,
    )
