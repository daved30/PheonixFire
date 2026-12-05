from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET

from .interfaces import FCPXMLExporter
from .models import ClipCluster, NoteEntry, VideoMetadata


def _frames_to_fcpxml_time(frames: int, fps_int: int = 60) -> str:
    """
    Convert an exact integer frame count into FCPXML rational time string.
    At 60fps, 1 frame = 100/6000s. Simplifies cleanly via Fraction.
    """
    if frames <= 0:
        return "0s"
    frac = Fraction(frames * 100, fps_int * 100)
    if frac.denominator == 1:
        return f"{frac.numerator}s"
    return f"{frac.numerator}/{frac.denominator}s"


class DaVinciFCPXMLExporter(FCPXMLExporter):
    """
    Exports clustered kill cuts into a standalone .fcpxml timeline
    for DaVinci Resolve Free (File > Import > Timeline...) and writes
    an audit manifest JSON file alongside it.
    """

    def export(
        self,
        match_id: str,
        video_meta: VideoMetadata,
        clusters: list[ClipCluster],
        output_dir: Path,
        unresolved_notes: Optional[list[NoteEntry]] = None,
    ) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        fcpxml_path = output_dir / f"{match_id}_kills.fcpxml"
        manifest_path = output_dir / f"{match_id}_manifest.json"

        fps_int = int(round(video_meta.fps))
        frame_duration_str = f"100/{fps_int * 100}s"
        total_source_dur_str = _frames_to_fcpxml_time(
            video_meta.total_frames, fps_int)

        # Root <fcpxml version="1.9">
        root = ET.Element("fcpxml", version="1.9")

        # <resources>
        resources = ET.SubElement(root, "resources")
        ET.SubElement(
            resources,
            "format",
            id="r1",
            name=f"FFVideoFormat{video_meta.height}p{fps_int}",
            frameDuration=frame_duration_str,
            width=str(video_meta.width),
            height=str(video_meta.height),
        )
        ET.SubElement(
            resources,
            "asset",
            id="r2",
            name=video_meta.file_path.stem,
            src=video_meta.file_path.resolve().as_uri(),
            start="0s",
            duration=total_source_dur_str,
            hasVideo="1",
            hasAudio="1",
            format="r1",
        )

        # <library> -> <event> -> <project> -> <sequence> -> <spine>
        library = ET.SubElement(root, "library")
        event = ET.SubElement(library, "event", name="NotesSeedScanner")
        project = ET.SubElement(event, "project", name=f"{match_id}_kills")

        total_timeline_frames = sum(c.duration_frames for c in clusters)
        sequence = ET.SubElement(
            project,
            "sequence",
            format="r1",
            duration=_frames_to_fcpxml_time(total_timeline_frames, fps_int),
            tcStart="0s",
            tcFormat="NDF",
        )
        spine = ET.SubElement(sequence, "spine")

        timeline_offset_frames = 0
        for idx, cluster in enumerate(clusters, start=1):
            clip_dur_frames = cluster.duration_frames
            asset_clip = ET.SubElement(
                spine,
                "asset-clip",
                name=f"{match_id}_cut_{idx:02d}",
                ref="r2",
                offset=_frames_to_fcpxml_time(timeline_offset_frames, fps_int),
                start=_frames_to_fcpxml_time(cluster.start_frame, fps_int),
                duration=_frames_to_fcpxml_time(clip_dur_frames, fps_int),
                tcFormat="NDF",
            )

            # Place marker directly on each kill's F_shot frame inside the source clip
            for kill in cluster.kills:
                marker_label = (
                    f"{kill.label} | Shot:{kill.f_shot} Confirm:{kill.f_confirm} "
                    f"(V:{kill.visual_confidence:.2f} A:{kill.audio_confidence:.2f})"
                )
                ET.SubElement(
                    asset_clip,
                    "marker",
                    start=_frames_to_fcpxml_time(kill.f_shot, fps_int),
                    duration=frame_duration_str,
                    value=marker_label,
                )

            timeline_offset_frames += clip_dur_frames

        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(fcpxml_path, encoding="utf-8", xml_declaration=True)

        # Audit JSON manifest
        manifest_payload = {
            "match_id": match_id,
            "source_video": str(video_meta.file_path),
            "resolution": f"{video_meta.width}x{video_meta.height}",
            "fps": video_meta.fps,
            "clusters": [
                {
                    "cluster_index": idx,
                    "start_frame": c.start_frame,
                    "end_frame": c.end_frame,
                    "duration_seconds": round(c.duration_frames / video_meta.fps, 3),
                    "kills": [
                        {
                            "timestamp": k.timestamp_str,
                            "approx_seconds": k.approx_seconds,
                            "f_shot": k.f_shot,
                            "f_confirm": k.f_confirm,
                            "backtrack_frames": k.f_confirm - k.f_shot,
                            "visual_confidence": k.visual_confidence,
                            "audio_confidence": k.audio_confidence,
                            "label": k.label,
                        }
                        for k in c.kills
                    ],
                }
                for idx, c in enumerate(clusters, start=1)
            ],
            "unresolved_notes": [
                {
                    "line_number": n.line_number,
                    "timestamp": n.timestamp_str,
                    "label": n.label,
                }
                for n in (unresolved_notes or [])
            ],
        }
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest_payload, mf, indent=2)

        return fcpxml_path, manifest_path
