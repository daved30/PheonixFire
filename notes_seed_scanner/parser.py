from __future__ import annotations

import re
from typing import Optional

from .interfaces import NotesParser
from .models import MatchNotes, NoteEntry

# Matches resolution/FPS section dividers like "60FPS 2K" or "30FPS 4K"
SECTION_BANNER_PATTERN = re.compile(
    r"^\s*(?:#+\s*)?(?P<banner>\d{2,3}\s*FPS\s+\d+K)\s*$",
    re.IGNORECASE,
)

# Matches recording headers with optional prefix/suffix notes:
# e.g. "2026-11-23 13-44-21", "AWP Unlocked - 10-46-40", "10-59-44 - Deagle best - Optional Whole Match"
RECORDING_HEADER_PATTERN = re.compile(
    r"^(?:(?P<prefix>.+?)\s*[-–—:]\s*)?"
    r"(?P<match_id>(?:\d{4}-\d{2}-\d{2}\s+)?\d{2}-\d{2}-\d{2})"
    r"(?:\s*[-–—:]\s*(?P<suffix>.+))?$"
)

# Matches checklist timestamp items: "- [ ] 01:49 - Deag double kill"
CHECKLIST_TIMESTAMP_PATTERN = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\[(?P<check>[xX\s])\]\s*)?"
    r"(?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?)"
    r"(?:\s*[-–—:]\s*|\s+)?(?P<label>.*)?$"
)

# Matches checklist lines without a timestamp: "- [ ] Probable Hacker - Show starting few moments"
NON_TIMESTAMP_ITEM_PATTERN = re.compile(
    r"^\s*(?:[-*•]\s*)?\[(?P<check>[xX\s])\]\s*(?P<content>.+)$"
)


def _normalize_dashes(text: str) -> str:
    """Replace macOS smart en-dashes/em-dashes inside date/time patterns with standard hyphens."""
    return re.sub(r"(?<=\d)[–—](?=\d)", "-", text)


def _timestamp_to_seconds(ts: str) -> float:
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours * 3600 + minutes * 60 + seconds)
    raise ValueError(f"Unsupported timestamp format: {ts}")


class AppleNotesChecklistParser(NotesParser):
    """
    Parses Apple Notes checklists segregated by resolution/FPS banners (e.g., '60FPS 2K' vs '30FPS 4K')
    and recording headers ('YYYY-MM-DD HH-MM-SS' or 'HH-MM-SS' with optional prefix/suffix descriptions).
    """

    def __init__(self, target_section: str = "60FPS 2K") -> None:
        self.target_section = self._normalize_banner(target_section)

    @staticmethod
    def _normalize_banner(banner: str) -> str:
        return re.sub(r"\s+", " ", banner.strip()).upper()

    def parse(self, raw_text: str) -> list[MatchNotes]:
        matches: list[MatchNotes] = []
        current_section: Optional[str] = None
        current_match: Optional[MatchNotes] = None

        for line_num, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            # 1. Check for resolution/FPS section banner ("60FPS 2K", "30FPS 4K")
            banner_match = SECTION_BANNER_PATTERN.match(stripped)
            if banner_match:
                current_section = self._normalize_banner(
                    banner_match.group("banner"))
                current_match = None
                continue

            # Normalize smart dashes between digits (e.g. "10–59-44" -> "10-59-44")
            normalized_line = _normalize_dashes(stripped)

            # 2. Check for recording header (must NOT start with a checkbox or bullet)
            if not normalized_line.startswith(("-", "*", "•", "[")):
                header_match = RECORDING_HEADER_PATTERN.match(normalized_line)
                if header_match:
                    # Enforce section segregation (skip 30FPS 4K, etc.)
                    if current_section is not None and current_section != self.target_section:
                        current_match = None
                        continue

                    match_id = re.sub(
                        r"\s+", " ", header_match.group("match_id").strip())
                    prefix = (header_match.group("prefix") or "").strip()
                    suffix = (header_match.group("suffix") or "").strip()
                    combined_label = " | ".join(
                        p for p in (prefix, suffix) if p)

                    current_match = MatchNotes(
                        match_id=match_id,
                        section_tag=current_section or self.target_section,
                        match_label=combined_label,
                    )
                    matches.append(current_match)
                    continue

            # Ignore lines if we're in a non-target section (e.g. 30FPS 4K) or before any header
            if current_match is None:
                continue

            # 3. Check for timestamped checklist item
            ts_match = CHECKLIST_TIMESTAMP_PATTERN.match(normalized_line)
            if ts_match:
                check_char = ts_match.group("check")
                is_checked = bool(check_char and check_char.lower() == "x")
                ts_str = ts_match.group("timestamp")
                raw_label = (ts_match.group("label") or "").strip()
                label = raw_label if raw_label else f"Kill @ {ts_str}"

                try:
                    approx_sec = _timestamp_to_seconds(ts_str)
                except ValueError as exc:
                    current_match.warnings.append(f"Line {line_num}: {exc}")
                    continue

                entry = NoteEntry(
                    raw_line=raw_line,
                    line_number=line_num,
                    approx_seconds=approx_sec,
                    timestamp_str=ts_str,
                    label=label,
                    is_checked=is_checked,
                )

                if is_checked:
                    current_match.skipped_checked.append(entry)
                else:
                    current_match.entries.append(entry)
                continue

            # 4. Flag non-timestamp checklist lines gracefully
            non_ts_match = NON_TIMESTAMP_ITEM_PATTERN.match(normalized_line)
            if non_ts_match:
                content = non_ts_match.group("content").strip()
                current_match.warnings.append(
                    f"Line {line_num} (skipped non-timestamp item): '{content}'"
                )
            else:
                current_match.warnings.append(
                    f"Line {line_num} (unrecognized format): '{stripped}'"
                )

        return matches
