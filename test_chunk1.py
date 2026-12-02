from notes_seed_scanner.parser import AppleNotesChecklistParser

SAMPLE_NOTES = """
60FPS 2K
13-10-37
- [ ] Probable Hacker - Show starting few moments
- [ ] 00:50
- [ ] 01:01 - Dear panic double kill
- [ ] 01:20
- [ ] 01:32 - AWP kill
- [ ] 01:49 - Deag double kill
- [x] 02:37
"""

if __name__ == "__main__":
    parser = AppleNotesChecklistParser()
    results = parser.parse(SAMPLE_NOTES)

    for match in results:
        print(f"=== Match Header: {match.match_id} ===")
        print(f"Active Kills ({len(match.entries)}):")
        for e in match.entries:
            print(
                f"  [Line {e.line_number}] {e.timestamp_str} ({e.approx_seconds}s) -> '{e.label}'")
        print(f"Skipped Checked ({len(match.skipped_checked)}):")
        for s in match.skipped_checked:
            print(
                f"  [Line {s.line_number}] {s.timestamp_str} (already checked)")
        print(f"Warnings ({len(match.warnings)}):")
        for w in match.warnings:
            print(f"  ! {w}")
