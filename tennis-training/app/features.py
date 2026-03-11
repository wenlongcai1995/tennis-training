from __future__ import annotations

import csv
import wave
from pathlib import Path

import cv2
import numpy as np

from .schemas import AppConfig, FeatureRow, VideoMetadata


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        n_frames = wav_file.getnframes()
        raw = wav_file.readframes(n_frames)

    if sample_width != 2:
        raise ValueError("Only 16-bit PCM WAV is supported.")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sample_rate


def _audio_features_for_window(samples: np.ndarray, silence_rms: float, pulse_peak: float) -> tuple[float, float, int, float]:
    if samples.size == 0:
        return 0.0, 1.0, 0, 0.0

    rms = float(np.sqrt(np.mean(np.square(samples)) + 1e-12))

    frame_size = max(1, min(samples.size, 512))
    trimmed = samples[: (samples.size // frame_size) * frame_size]
    if trimmed.size == 0:
        silence_ratio = 1.0 if rms < silence_rms else 0.0
    else:
        frames = trimmed.reshape(-1, frame_size)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
        silence_ratio = float(np.mean(frame_rms < silence_rms))

    peaks = np.where(np.abs(samples) > pulse_peak)[0]
    if peaks.size == 0:
        pulse_count = 0
    else:
        refractory = max(1, int(0.08 * len(samples) / max(1, samples.size)))
        pulse_count = 1
        last = peaks[0]
        for idx in peaks[1:]:
            if idx - last > refractory:
                pulse_count += 1
                last = idx

    zcr = float(np.mean(samples[:-1] * samples[1:] < 0)) if samples.size > 1 else 0.0
    speech_like_ratio = min(1.0, max(0.0, zcr * 8.0))
    return rms, silence_ratio, pulse_count, speech_like_ratio


def _video_motion_scores(proxy_video_path: Path, window_seconds: float, hop_seconds: float) -> list[tuple[float, float, float]]:
    cap = cv2.VideoCapture(str(proxy_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {proxy_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0

    frame_times: list[float] = []
    frame_scores: list[float] = []
    prev_gray = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        timestamp = current_frame / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if prev_gray is None:
            score = 0.0
        else:
            diff = cv2.absdiff(gray, prev_gray)
            score = float(np.mean(diff))
        frame_times.append(timestamp)
        frame_scores.append(score)
        prev_gray = gray

    cap.release()

    rows: list[tuple[float, float, float]] = []
    start = 0.0
    while start < duration:
        end = start + window_seconds
        window_vals = [s for t, s in zip(frame_times, frame_scores) if start <= t < end]
        motion = float(np.mean(window_vals)) if window_vals else 0.0
        rows.append((start, min(end, duration), motion))
        start += hop_seconds
    return rows


def extract_features(audio_path: Path, proxy_video_path: Path, metadata: VideoMetadata, config: AppConfig) -> list[FeatureRow]:
    audio, sample_rate = _read_wav_mono(audio_path)
    motion_windows = _video_motion_scores(proxy_video_path, config.window_seconds, config.hop_seconds)

    rows: list[FeatureRow] = []
    for start, end, motion_score in motion_windows:
        a0 = int(start * sample_rate)
        a1 = int(end * sample_rate)
        samples = audio[a0:a1]
        rms, silence_ratio, pulse_count, speech_like_ratio = _audio_features_for_window(
            samples,
            silence_rms=config.thresholds.silence_rms,
            pulse_peak=config.thresholds.pulse_peak,
        )
        rows.append(
            FeatureRow(
                start=start,
                end=end,
                rms=rms,
                silence_ratio=silence_ratio,
                pulse_count=pulse_count,
                motion_score=motion_score,
                speech_like_ratio=speech_like_ratio,
            )
        )
    return rows


def write_features_csv(rows: list[FeatureRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "rms", "silence_ratio", "pulse_count", "motion_score", "speech_like_ratio"])
        for row in rows:
            writer.writerow([
                f"{row.start:.3f}",
                f"{row.end:.3f}",
                f"{row.rms:.6f}",
                f"{row.silence_ratio:.6f}",
                row.pulse_count,
                f"{row.motion_score:.6f}",
                f"{row.speech_like_ratio:.6f}",
            ])
