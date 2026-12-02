from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path
from typing import Optional


def pick_folder_macos(prompt: str = "Select your OBS MP4s folder") -> Optional[Path]:
    """
    Launch a native macOS Finder folder picker via osascript (primary).
    Falls back to tkinter.filedialog only if osascript fails unexpectedly.
    Returns None if the user cancels.
    """
    applescript = f'POSIX path of (choose folder with prompt "{prompt}")'
    try:
        proc = subprocess.run(
            ["osascript", "-e", applescript],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).expanduser().resolve()
        # Return code 1 with "User canceled" (-128) is a normal cancel
        if "User canceled" in proc.stderr or "-128" in proc.stderr:
            return None
    except FileNotFoundError:
        pass

    # Last-resort fallback: tkinter
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title=prompt)
        root.destroy()
        if selected:
            return Path(selected).expanduser().resolve()
    except Exception:
        pass

    return None


def read_clipboard_macos() -> str:
    """Read plain text from the macOS clipboard via pbpaste."""
    proc = subprocess.run(
        ["pbpaste"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _apple_notes_html_to_checklist(raw_html: str) -> str:
    """
    Convert Apple Notes HTML body into clean text lines with - [ ] / - [x] markers
    so AppleNotesChecklistParser can parse direct AppleScript reads identically
    to copy-pasted text.
    """
    text = raw_html
    # Convert checked checkboxes / completed list items
    text = re.sub(
        r'<input[^>]*type=["\']checkbox["\'][^>]*checked[^>]*>',
        "- [x] ",
        text,
        flags=re.IGNORECASE,
    )
    # Convert unchecked checkboxes
    text = re.sub(
        r'<input[^>]*type=["\']checkbox["\'][^>]*>',
        "- [ ] ",
        text,
        flags=re.IGNORECASE,
    )
    # Replace block breaks with newlines
    text = re.sub(
        r"<br\s*/?>|</div>|</p>|</li>|<h[1-6][^>]*>|</h[1-6]>", "\n", text, flags=re.IGNORECASE)
    # Strip remaining HTML tags
    text = re.sub(r"<[^>]+>", "", text)
    # Decode HTML entities (&amp;, &nbsp;, etc.)
    text = html.unescape(text).replace("\xa0", " ")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def read_apple_note_by_title(note_title: str = "60FPS 2K") -> Optional[str]:
    """
    Query Apple Notes via osascript for the first note matching `note_title`.
    Returns normalized checklist text, or None if not found / cancelled.
    """
    safe_title = note_title.replace('"', '\\"')
    applescript = f'''
    tell application "Notes"
        set matchingNotes to every note whose name is "{safe_title}"
        if (count of matchingNotes) > 0 then
            return body of item 1 of matchingNotes
        else
            return ""
        end if
    end tell
    '''
    proc = subprocess.run(
        ["osascript", "-e", applescript],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return _apple_notes_html_to_checklist(proc.stdout.strip())
