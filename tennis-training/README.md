# tennis-training

A minimal local-first MVP for automatically trimming tennis training videos.

## Goal

Input a long tennis practice video and keep likely rally segments while dropping idle time,
ball pickup, long pauses, and transitions.

This first version is intentionally simple:

- generates a proxy video and mono WAV audio
- extracts lightweight audio + motion features in fixed windows
- classifies each window as `rally`, `transition`, or `idle`
- merges nearby rally windows into natural segments
- exports clips and a final merged highlight video

## Repository layout

```text
app/
  cli.py
  config.py
  schemas.py
  planner.py
  ingest.py
  features.py
  detect_rally.py
  merge_segments.py
  transitions.py
  export.py
configs/
  tennis.yaml
outputs/
```

## Requirements

- Python 3.10+
- `ffmpeg` and `ffprobe` available in PATH

Check:

```bash
ffmpeg -version
ffprobe -version
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```bash
python -m app.cli run /path/to/input.mp4
```

Custom output folder:

```bash
python -m app.cli run /path/to/input.mp4 --workdir outputs/session_01
```

Override config:

```bash
python -m app.cli run /path/to/input.mp4 --config configs/tennis.yaml
```

Pass a plain-language intent that gets converted into config overrides:

```bash
python -m app.cli run /path/to/input.mp4 \
  --instruction "只保留连续对拉超过5秒的片段，前后各保留1秒，切换别太突兀"
```

Dry run without export:

```bash
python -m app.cli run /path/to/input.mp4 --no-export
```

## Output

The pipeline writes:

- `metadata.json`
- `proxy.mp4`
- `audio.wav`
- `features.csv`
- `windows.csv`
- `segments.json`
- exported clips under `clips/`
- merged final video `highlight.mp4`

## Notes

This is a rule-based baseline, not a full AI editor. It works best when:

- the court camera is mostly fixed
- rallies create repeated motion and ball-hit audio pulses
- idle periods contain visibly lower motion or longer silence

## Recommended next steps

- replace rule thresholds with a trained binary classifier
- add court / player detection
- add shot-boundary or scoreboard logic if needed
- add a web UI
