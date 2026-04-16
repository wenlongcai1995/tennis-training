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


def _active_cell_ratio(mask: np.ndarray, rows: int = 6, cols: int = 8) -> float:
    cell_h = max(1, mask.shape[0] // rows)
    cell_w = max(1, mask.shape[1] // cols)
    active = 0
    total = rows * cols

    for r in range(rows):
        for c in range(cols):
            y0 = r * cell_h
            y1 = mask.shape[0] if r == rows - 1 else (r + 1) * cell_h
            x0 = c * cell_w
            x1 = mask.shape[1] if c == cols - 1 else (c + 1) * cell_w
            cell = mask[y0:y1, x0:x1]
            if cell.size and float(np.mean(cell > 0)) >= 0.04:
                active += 1
    return active / total


def _motion_blob_features(mask: np.ndarray) -> tuple[float, int, int]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_h, roi_w = mask.shape[:2]
    roi_area = max(1.0, float(roi_h * roi_w))

    weighted_x = 0.0
    total_area = 0.0
    valid_blobs = 0

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < roi_area * 0.0008 or area > roi_area * 0.08:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h <= 0 or w <= 0:
            continue
        aspect = w / h
        if aspect < 0.18 or aspect > 1.8:
            continue
        if y + h < roi_h * 0.18:
            continue

        valid_blobs += 1
        cx = x + (w / 2.0)
        weighted_x += cx * area
        total_area += area

    if total_area <= 0:
        return 0.0, 0, 0

    centroid_x = weighted_x / total_area
    side = -1 if centroid_x < (roi_w / 2.0) else 1
    return min(1.0, valid_blobs / 2.0), valid_blobs, side


def _video_motion_scores(
    proxy_video_path: Path, window_seconds: float, hop_seconds: float
) -> list[tuple[float, float, float, float, float, float, float, float]]:
    cap = cv2.VideoCapture(str(proxy_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {proxy_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    x0 = int(width * 0.12)
    x1 = int(width * 0.88)
    y0 = int(height * 0.18)
    y1 = int(height * 0.92)

    frame_times: list[float] = []
    global_scores: list[float] = []
    court_scores: list[float] = []
    active_ratios: list[float] = []
    active_cells: list[float] = []
    player_presence: list[float] = []
    motion_sides: list[int] = []
    prev_gray = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        timestamp = current_frame / fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        roi = gray[y0:y1, x0:x1]
        if prev_gray is None:
            global_score = 0.0
            court_score = 0.0
            active_ratio = 0.0
            active_cell = 0.0
            player_score = 0.0
            side = 0
        else:
            prev_roi = prev_gray[y0:y1, x0:x1]
            diff = cv2.absdiff(gray, prev_gray)
            roi_diff = cv2.absdiff(roi, prev_roi)
            global_score = float(np.mean(diff))
            court_score = float(np.mean(roi_diff))

            _, mask = cv2.threshold(roi_diff, 16, 255, cv2.THRESH_BINARY)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.dilate(mask, kernel, iterations=1)

            active_ratio = float(np.mean(mask > 0))
            active_cell = _active_cell_ratio(mask)
            player_score, _, side = _motion_blob_features(mask)

        frame_times.append(timestamp)
        global_scores.append(global_score)
        court_scores.append(court_score)
        active_ratios.append(active_ratio)
        active_cells.append(active_cell)
        player_presence.append(player_score)
        motion_sides.append(side)
        prev_gray = gray

    cap.release()

    rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    start = 0.0
    while start < duration:
        end = start + window_seconds
        indexes = [idx for idx, t in enumerate(frame_times) if start <= t < end]
        if indexes:
            motion = float(np.mean([global_scores[idx] for idx in indexes]))
            court_motion = float(np.mean([court_scores[idx] for idx in indexes]))
            active_ratio = float(np.mean([active_ratios[idx] for idx in indexes]))
            active_cell = float(np.mean([active_cells[idx] for idx in indexes]))
            player_ratio = float(np.mean([player_presence[idx] for idx in indexes]))

            direction_changes = 0
            prev_side = 0
            for idx in indexes:
                side = motion_sides[idx]
                if side == 0:
                    continue
                if prev_side != 0 and side != prev_side:
                    direction_changes += 1
                prev_side = side
        else:
            motion = 0.0
            court_motion = 0.0
            active_ratio = 0.0
            active_cell = 0.0
            player_ratio = 0.0
            direction_changes = 0

        rows.append(
            (
                start,
                min(end, duration),
                motion,
                court_motion,
                active_ratio,
                active_cell,
                player_ratio,
                max(0.0, float(direction_changes)),
            )
        )
        start += hop_seconds
    return rows


def extract_features(audio_path: Path, proxy_video_path: Path, metadata: VideoMetadata, config: AppConfig) -> list[FeatureRow]:
    audio, sample_rate = _read_wav_mono(audio_path)
    motion_windows = _video_motion_scores(proxy_video_path, config.window_seconds, config.hop_seconds)

    rows: list[FeatureRow] = []
    for (
        start,
        end,
        motion_score,
        court_motion_score,
        _active_ratio,
        active_cell_ratio,
        player_presence_ratio,
        direction_changes,
    ) in motion_windows:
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
                court_motion_score=court_motion_score,
                active_cell_ratio=active_cell_ratio,
                player_presence_ratio=player_presence_ratio,
                direction_changes=direction_changes,
            )
        )
    return rows


def write_features_csv(rows: list[FeatureRow], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "start",
                "end",
                "rms",
                "silence_ratio",
                "pulse_count",
                "motion_score",
                "speech_like_ratio",
                "court_motion_score",
                "active_cell_ratio",
                "player_presence_ratio",
                "direction_changes",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    f"{row.start:.3f}",
                    f"{row.end:.3f}",
                    f"{row.rms:.6f}",
                    f"{row.silence_ratio:.6f}",
                    row.pulse_count,
                    f"{row.motion_score:.6f}",
                    f"{row.speech_like_ratio:.6f}",
                    f"{row.court_motion_score:.6f}",
                    f"{row.active_cell_ratio:.6f}",
                    f"{row.player_presence_ratio:.6f}",
                    f"{row.direction_changes:.6f}",
                ]
            )
