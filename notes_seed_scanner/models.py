from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata extracted via ffprobe for a match recording."""
    file_path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float


@dataclass(frozen=True)
class NoteEntry:
    """A single parsed timestamp line from an Apple Notes checklist."""
    raw_line: str
    line_number: int
    approx_seconds: float
    timestamp_str: str
    label: str
    is_checked: bool = False


@dataclass
class MatchNotes:
    """All parsed entries grouped under a single recording header."""
    match_id: str  # e.g., "2026-11-23 13-44-21" or "13-10-37"
    section_tag: str = "60FPS 2K"
    match_label: str = ""
    entries: list[NoteEntry] = field(default_factory=list)
    skipped_checked: list[NoteEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class KillLock:
    """Exact frame-locked kill event produced by the Two-Step Frame Locker."""
    approx_seconds: float
    timestamp_str: str
    f_confirm: int          # First frame of Red Cross kill hitmarker
    f_shot: int             # Backtracked pre-fire frame preserving gunshot transient
    visual_confidence: float
    audio_confidence: float
    label: str
    detection_method: str = "red_cross+audio_transient"


@dataclass
class ClipCluster:
    """A continuous trimmed sub-clip spanning one or more clustered kills."""
    start_frame: int        # Clamped >= 0 (typically first f_shot - 150 frames)
    # Clamped <= total_frames (typically last f_confirm + 60 frames)
    end_frame: int
    kills: list[KillLock] = field(default_factory=list)

    @property
    def duration_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame)


@dataclass
class MatchExportResult:
    """Final audit record for a processed match recording."""
    match_id: str
    source_video: Path
    fcpxml_path: Optional[Path]
    manifest_path: Optional[Path]
    clusters: list[ClipCluster] = field(default_factory=list)
    unresolved_notes: list[NoteEntry] = field(default_factory=list)
