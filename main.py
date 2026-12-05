from __future__ import annotations

import argparse
from datetime import datetime
import json
import sys
import time
from pathlib import Path

from notes_seed_scanner.clusterer import KillClusterMerger
from notes_seed_scanner.detector import MW3TwoStepFrameLockDetector
from notes_seed_scanner.fcpxml_exporter import DaVinciFCPXMLExporter
from notes_seed_scanner.macos_bridge import (
    pick_folder_macos,
    read_apple_note_by_title,
    read_clipboard_macos,
)
from notes_seed_scanner.media_utils import find_or_remux_match_video, get_video_metadata
from notes_seed_scanner.parser import AppleNotesChecklistParser


def _format_elapsed(seconds: float) -> str:
    mins, secs = divmod(seconds, 60.0)
    if mins >= 1:
        return f"{int(mins)}m {secs:.2f}s"
    return f"{secs:.2f}s"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NotesSeedScanner - Project Phoenix Phase 1 (MW3 2K 60fps)"
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=None,
        help="Path to OBS MP4s folder (opens native Finder picker if omitted).",
    )
    parser.add_argument(
        "--note-title",
        type=str,
        default="60FPS 2K",
        help="Apple Notes title to read via osascript (default: '60FPS 2K').",
    )
    parser.add_argument(
        "--clipboard",
        action="store_true",
        help="Read checklist text directly from macOS clipboard instead of Apple Notes app.",
    )
    parser.add_argument(
        "--notes-file",
        type=Path,
        default=None,
        help="Optional path to a .txt/.md file containing the checklist.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/mw3_2k_60fps.json"),
        help="Path to detector configuration JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="Directory where .fcpxml and manifest files will be saved.",
    )
    return parser.parse_args()


def load_notes_text(args: argparse.Namespace) -> str:
    if args.notes_file:
        print(f"[1/4] Reading notes from file: {args.notes_file}")
        return args.notes_file.read_text(encoding="utf-8")

    if args.clipboard:
        print("[1/4] Reading notes from macOS clipboard...")
        return read_clipboard_macos()

    print(f"[1/4] Reading Apple Note '{args.note_title}' via osascript...")
    note_text = read_apple_note_by_title(args.note_title)
    if note_text:
        return note_text

    print(
        f"      Note '{args.note_title}' not found in Apple Notes; falling back to clipboard...")
    return read_clipboard_macos()


def main() -> int:
    run_start_wall = datetime.now()
    run_start_perf = time.perf_counter()
    print(
        f"=== NotesSeedScanner Started: {run_start_wall.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as cf:
        cfg = json.load(cf)

    target_section = cfg.get("target_section", "60FPS 2K")
    expected_w = int(cfg["target_resolution"]["width"])
    expected_h = int(cfg["target_resolution"]["height"])
    expected_fps = float(cfg["target_resolution"]["fps"])

    raw_notes = load_notes_text(args)
    if not raw_notes.strip():
        print("Error: Notes input is empty. Copy your checklist or check --note-title.")
        return 1

    parser = AppleNotesChecklistParser(target_section=target_section)
    match_groups = parser.parse(raw_notes)
    if not match_groups:
        print(f"Error: No recording headers found under '{target_section}'.")
        return 1

    folder = args.folder.expanduser().resolve() if args.folder else pick_folder_macos()
    if not folder or not folder.is_dir():
        print("Cancelled or invalid folder selected. Exiting.")
        return 1
    print(f"[2/4] Selected folder: {folder}")

    detector = MW3TwoStepFrameLockDetector(args.config)
    merger = KillClusterMerger(args.config)
    exporter = DaVinciFCPXMLExporter()

    total_matches = len(match_groups)
    print(
        f"[3/4] Found {total_matches} '{target_section}' match section(s) in notes.\n")

    for idx, match in enumerate(match_groups, start=1):
        match_start_perf = time.perf_counter()
        header_display = f"{match.match_id} ({match.match_label})" if match.match_label else match.match_id
        print(
            f"--- [{idx}/{total_matches}] Processing Match: {header_display} ---")
        for warning in match.warnings:
            print(f"  [Warning] {warning}")

        if not match.entries:
            print(
                f"  No unchecked kill timestamps to process (skipped {len(match.skipped_checked)} checked).\n")
            continue

        video_path = find_or_remux_match_video(
            folder, match.match_id, allow_mkv_remux=True)
        if not video_path:
            print(
                f"  [Skip] No matching '*{match.match_id}.mp4' (or .mkv) found in {folder}\n")
            continue

        video_meta = get_video_metadata(video_path)
        print(
            f"  Matched Video: {video_path.name} "
            f"({video_meta.width}x{video_meta.height} @ {video_meta.fps}fps, {video_meta.total_frames} frames)"
        )

        if (
            video_meta.width != expected_w
            or video_meta.height != expected_h
            or abs(video_meta.fps - expected_fps) > 0.5
        ):
            print(
                f"  [Guardrail Skip] Expected {expected_w}x{expected_h} @ {expected_fps}fps, "
                f"got {video_meta.width}x{video_meta.height} @ {video_meta.fps}fps.\n"
            )
            continue

        locked_kills = []
        unresolved = []

        for entry in match.entries:
            kill_lock = detector.detect_kill(video_meta, entry)
            if kill_lock:
                locked_kills.append(kill_lock)
                print(
                    f"  [LOCKED] {entry.timestamp_str} -> F_shot={kill_lock.f_shot}, "
                    f"F_confirm={kill_lock.f_confirm} (Δ={kill_lock.f_confirm - kill_lock.f_shot}f, "
                    f"V={kill_lock.visual_confidence:.2f}, A={kill_lock.audio_confidence:.2f}) | '{entry.label}'"
                )
            else:
                unresolved.append(entry)
                print(
                    f"  [MISS]   {entry.timestamp_str} -> {detector.last_miss_reason} | '{entry.label}'"
                )


        if not locked_kills:
            match_elapsed = time.perf_counter() - match_start_perf
            print(
                f"  No kills locked for {match.match_id} (elapsed: {_format_elapsed(match_elapsed)}).\n")
            continue

        clusters = merger.cluster_kills(locked_kills, video_meta)
        safe_file_id = match.match_id.replace(" ", "_")
        fcpxml_path, manifest_path = exporter.export(
            match_id=safe_file_id,
            video_meta=video_meta,
            clusters=clusters,
            output_dir=args.output,
            unresolved_notes=unresolved,
        )
        match_elapsed = time.perf_counter() - match_start_perf
        print(f"  [EXPORTED] {len(clusters)} sub-clip(s) -> {fcpxml_path}")
        print(f"  [MANIFEST] Audit log saved     -> {manifest_path}")
        print(
            f"  [TIMING]   Match completed in {_format_elapsed(match_elapsed)}\n")

    run_end_wall = datetime.now()
    total_elapsed = time.perf_counter() - run_start_perf
    print(f"[4/4] Done!")
    print(
        f"=== NotesSeedScanner Completed: {run_end_wall.strftime('%Y-%m-%d %H:%M:%S')} (Total Elapsed: {_format_elapsed(total_elapsed)}) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
