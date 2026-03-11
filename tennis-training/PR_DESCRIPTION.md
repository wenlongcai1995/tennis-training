## Summary

Add a minimal local-first MVP for trimming tennis training videos.

## What changed

- scaffolded the repository with a runnable Python CLI
- added ingest pipeline for metadata, proxy video, and mono WAV extraction
- added lightweight audio + motion feature extraction
- added rule-based rally / transition / idle classification
- added segment merge and buffer logic
- added clip export + final highlight concatenation
- added YAML configuration and plain-language instruction overrides
- documented setup and usage in README

## Why

This gives the project a realistic first version focused on a narrow and useful problem:
keep rally segments, drop idle time, and export a tighter review video for tennis training.

## How to test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.cli run /path/to/input.mp4 --no-export
python -m app.cli run /path/to/input.mp4
```

## Follow-ups

- calibrate thresholds with a few labeled videos
- replace rule thresholds with a trained classifier
- add player / court detection
- add a small web UI
