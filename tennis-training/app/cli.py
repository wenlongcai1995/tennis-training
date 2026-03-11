from __future__ import annotations

from pathlib import Path

import typer

from .config import load_config
from .detect_rally import classify_windows, write_windows_csv
from .export import concat_clips, export_clips
from .features import extract_features, write_features_csv
from .ingest import build_proxy, probe_video
from .merge_segments import merge_rally_segments, write_segments_json
from .planner import instruction_to_overrides

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def run(
    input_video: Path = typer.Argument(..., exists=True, readable=True, help="Path to the source tennis video."),
    config: Path = typer.Option(Path("configs/tennis.yaml"), exists=True, readable=True, help="YAML config path."),
    workdir: Path = typer.Option(Path("outputs/latest"), help="Working directory for generated artifacts."),
    instruction: str | None = typer.Option(None, help="Plain-language intent converted into config overrides."),
    export: bool = typer.Option(True, "--export/--no-export", help="Whether to export clips and highlight video."),
) -> None:
    overrides = instruction_to_overrides(instruction)
    app_config = load_config(config, overrides=overrides)

    typer.echo(f"Building proxy assets in {workdir}...")
    artifacts = build_proxy(input_video, workdir, app_config)
    metadata = probe_video(input_video)

    typer.echo("Extracting features...")
    rows = extract_features(artifacts.audio_path, artifacts.proxy_video_path, metadata, app_config)
    write_features_csv(rows, workdir / "features.csv")

    typer.echo("Classifying windows...")
    decisions = classify_windows(rows, app_config)
    write_windows_csv(decisions, workdir / "windows.csv")

    typer.echo("Merging segments...")
    segments = merge_rally_segments(decisions, metadata.duration, app_config)
    write_segments_json(segments, workdir / "segments.json")
    typer.echo(f"Detected {len(segments)} candidate segments.")

    if not export:
        typer.echo("Skipping export. Pipeline finished.")
        raise typer.Exit(code=0)

    if not segments:
        typer.echo("No segments detected. Try relaxing thresholds in configs/tennis.yaml.")
        raise typer.Exit(code=1)

    typer.echo("Exporting clips...")
    clip_paths = export_clips(input_video, segments, workdir, app_config)

    highlight_path = workdir / "highlight.mp4"
    typer.echo("Concatenating final highlight...")
    concat_clips(clip_paths, highlight_path)
    typer.echo(f"Done. Highlight written to: {highlight_path}")


if __name__ == "__main__":
    app()
