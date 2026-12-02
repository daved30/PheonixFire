from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from .models import ClipCluster, KillLock, MatchNotes, NoteEntry, VideoMetadata


class NotesParser(ABC):
    """Contract for parsing raw notes text into structured match groups."""

    @abstractmethod
    def parse(self, raw_text: str) -> list[MatchNotes]:
        """Parse raw text and return a list of MatchNotes keyed by HH-MM-SS."""
        raise NotImplementedError


class FrameLockDetector(ABC):
    """Contract for locking exact F_confirm and F_shot frames around a seed timestamp."""

    @abstractmethod
    def detect_kill(
        self,
        video_meta: VideoMetadata,
        note_entry: NoteEntry,
    ) -> Optional[KillLock]:
        """
        Inspect the window around note_entry.approx_seconds and return a KillLock,
        or None if no confident kill confirmation is found.
        """
        raise NotImplementedError


class FCPXMLExporter(ABC):
    """Contract for exporting clustered kills into DaVinci Resolve compatible timelines."""

    @abstractmethod
    def export(
        self,
        match_id: str,
        video_meta: VideoMetadata,
        clusters: list[ClipCluster],
        output_dir: Path,
        unresolved_notes: Optional[list[NoteEntry]] = None,
    ) -> tuple[Path, Path]:
        """
        Write the .fcpxml timeline and .json audit manifest.
        Returns (fcpxml_path, manifest_path).
        """
        raise NotImplementedError
