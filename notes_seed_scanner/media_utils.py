from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from .models import VideoMetadata


def find_or_remux_match_video(
    folder: Path,
    match_id: str,
    allow_mkv_remux: bool = True,
) -> Optional[Path]:
    """
    Locate '*<match_id>.mp4' inside `folder`.
    If missing and `allow_mkv_remux` is True, check for '*<match_id>.mkv'
    and losslessly remux it to '.mp4' using ffmpeg (-c copy).
    """
    mp4_candidates = sorted(folder.glob(f"*{match_id}.mp4"))
    if mp4_candidates:
        return mp4_candidates[0]

    if allow_mkv_remux:
        mkv_candidates = sorted(folder.glob(f"*{match_id}.mkv"))
        if mkv_candidates:
            src_mkv = mkv_candidates[0]
            dst_mp4 = src_mkv.with_suffix(".mp4")
            remux_mkv_to_mp4(src_mkv, dst_mp4)
            return dst_mp4

    return None


def remux_mkv_to_mp4(src_mkv: Path, dst_mp4: Path) -> Path:
    """Losslessly remux an OBS .mkv recording into .mp4 without re-encoding."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_mkv),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)
    return dst_mp4


def get_video_metadata(video_path: Path) -> VideoMetadata:
    """Inspect resolution, exact FPS, duration, and frame count using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)

    stream = payload["streams"][0]
    width = int(stream["width"])
    height = int(stream["height"])

    # Parse rational frame rate like "60/1" or "60000/1001"
    num_str, den_str = stream["r_frame_rate"].split("/")
    fps = float(num_str) / float(den_str)

    # Duration can live on stream or format depending on container
    raw_duration = stream.get("duration") or payload.get(
        "format", {}).get("duration")
    duration_seconds = float(raw_duration) if raw_duration else 0.0

    raw_nb_frames = stream.get("nb_frames")
    if raw_nb_frames and str(raw_nb_frames).isdigit():
        total_frames = int(raw_nb_frames)
    else:
        total_frames = int(round(duration_seconds * fps))

    return VideoMetadata(
        file_path=video_path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration_seconds,
    )


def extract_audio_segment_pcm(
    video_path: Path,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int = 48000,
) -> np.ndarray:
    """
    Extract a mono float32 PCM waveform slice directly into memory via ffmpeg pipe.
    Avoids disk I/O and decodes only the requested sub-second window.
    """
    safe_start = max(0.0, start_seconds)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{safe_start:.6f}",
        "-t",
        f"{duration_seconds:.6f}",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    return audio
