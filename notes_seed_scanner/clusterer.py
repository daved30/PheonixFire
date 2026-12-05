from __future__ import annotations

import json
from pathlib import Path

from .models import ClipCluster, KillLock, VideoMetadata


class KillClusterMerger:
    """
    Merges KillLock events occurring within `merge_gap_seconds` (< 4.5s by default)
    into continuous sub-clips while preserving individual kill markers.
    """

    def __init__(self, config_path: Path) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        pad_cfg = cfg["clustering_and_padding"]
        self.merge_gap_seconds: float = float(pad_cfg["merge_gap_seconds"])
        self.pre_shot_padding: int = int(pad_cfg["pre_shot_padding_frames"])
        self.post_confirm_padding: int = int(
            pad_cfg["post_confirm_padding_frames"])

    def cluster_kills(
        self,
        kills: list[KillLock],
        video_meta: VideoMetadata,
    ) -> list[ClipCluster]:
        if not kills:
            return []

        sorted_kills = sorted(kills, key=lambda k: k.f_shot)
        max_gap_frames = int(round(self.merge_gap_seconds * video_meta.fps))

        grouped: list[list[KillLock]] = [[sorted_kills[0]]]
        for current_kill in sorted_kills[1:]:
            prev_kill = grouped[-1][-1]
            frame_gap = current_kill.f_shot - prev_kill.f_confirm
            if frame_gap <= max_gap_frames:
                grouped[-1].append(current_kill)
            else:
                grouped.append([current_kill])

        clusters: list[ClipCluster] = []
        for group in grouped:
            first_shot = group[0].f_shot
            last_confirm = max(k.f_confirm for k in group)

            start_frame = max(0, first_shot - self.pre_shot_padding)
            end_frame = min(video_meta.total_frames,
                            last_confirm + self.post_confirm_padding)

            clusters.append(
                ClipCluster(
                    start_frame=start_frame,
                    end_frame=end_frame,
                    kills=group,
                )
            )

        return clusters
