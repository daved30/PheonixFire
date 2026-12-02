from __future__ import annotations

import re
from typing import Optional

from .interfaces import NotesParser
from .models import MatchNotes, NoteEntry

# Matches standalone recording suffix headers like "13-10-37" or "14-27-21"
HEADER_PATTERN = re.compile(r"^\s*(?:#+\s*)?(\d{2}-\d{2}-\d{2})\s*$")

# Matches checklist lines with optional checkbox (- [ ], - [x], * [ ], •, etc.)
# Captures: (1) check state if present, (2) timestamp MM:SS or HH:MM:SS, (3) optional trailing note
CHECKLIST_TIMESTAMP_PATTERN = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\[(?P<check>[xX\s])\]\s*)?"
    r"(?P<timestamp>\d{1,2}:\d{2}(?::\d{2})?)"
    r"(?:\s*[-–—:]\s*|\s+)?(?P<label>.*)?$"
)

# Matches checklist lines that have a checkbox but NO valid timestamp (e.g. "Probable Hacker...")
NON_TIMESTAMP_ITEM_PATTERN = re.compile(
    r"^\s*(?:[-*•]\s*)?\[(?P<check>[xX\s])\]\s*(?P<content>.+)$"
)


def _timestamp_to_seconds(ts: str) -> float:
    """Convert 'MM:SS' or 'HH:MM:SS' string into total seconds."""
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
    Parses Apple Notes checklists grouped under HH-MM-SS match headers.

    Rules:
    - Lines matching HH-MM-SS start a new MatchNotes section.
    - Checked items (- [x]) are recorded in skipped_checked and excluded from processing.
    - Unchecked timestamp lines (- [ ] 01:49 - Deag double kill) become active NoteEntry items.
    - Non-timestamp lines inside a section are logged as warnings without crashing.
    """

    def parse(self, raw_text: str) -> list[MatchNotes]:
        matches: list[MatchNotes] = []
        current_match: Optional[MatchNotes] = None

        for line_num, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            # 1. Check for HH-MM-SS section header
            header_match = HEADER_PATTERN.match(stripped)
            if header_match:
                match_id = header_match.group(1)
                current_match = MatchNotes(match_id=match_id)
                matches.append(current_match)
                continue

            # Ignore top-level title lines appearing before the first HH-MM-SS header (e.g. "60FPS 2K")
            if current_match is None:
                continue

            # 2. Check for timestamped entry
            ts_match = CHECKLIST_TIMESTAMP_PATTERN.match(stripped)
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

            # 3. Check for non-timestamp checklist items (e.g., "- [ ] Probable Hacker...")
            non_ts_match = NON_TIMESTAMP_ITEM_PATTERN.match(stripped)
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