from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import Quartz
import Vision

from .interfaces import FrameLockDetector
from .media_utils import extract_audio_segment_pcm
from .models import KillLock, NoteEntry, VideoMetadata


def _ocr_killfeed_lines_macos(bgr_crop: np.ndarray) -> list[tuple[str, float]]:
    """
    Run macOS native Apple Vision OCR on a killfeed BGR crop (upscaled 2x for crispness).
    Returns list of (recognized_text, normalized_min_x).
    """
    upscaled = cv2.resize(bgr_crop, None, fx=2.0, fy=2.0,
                          interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    bytes_per_row = w * 3

    color_space = Quartz.CGColorSpaceCreateDeviceRGB()
    provider = Quartz.CGDataProviderCreateWithData(
        None, rgb.tobytes(), h * bytes_per_row, None)
    cg_image = Quartz.CGImageCreate(
        w,
        h,
        8,
        24,
        bytes_per_row,
        color_space,
        Quartz.kCGBitmapByteOrderDefault | Quartz.kCGImageAlphaNone,
        provider,
        None,
        False,
        Quartz.kCGRenderingIntentDefault,
    )

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(False)

    handler = Vision.VNImageRequestHandler.alloc(
    ).initWithCGImage_options_(cg_image, None)
    success, _ = handler.performRequests_error_([request], None)
    if not success:
        return []

    results: list[tuple[str, float]] = []
    for obs in request.results() or []:
        candidates = obs.topCandidates_(1)
        if not candidates:
            continue
        text = str(candidates[0].string()).strip()
        bbox = obs.boundingBox()
        min_x = float(bbox.origin.x)
        results.append((text, min_x))

    return results


class MW3TwoStepFrameLockDetector(FrameLockDetector):
    """
    Verified Kill Frame Locker with Miss Diagnostics for Call of Duty: MW3.
    Records `last_miss_reason` and saves an annotated debug image whenever a seed misses.
    """

    def __init__(self, config_path: Path, debug_dir: Optional[Path] = Path("output/debug_misses")) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.debug_dir = debug_dir
        self.last_miss_reason: str = ""

        self.window_before: float = float(
            self.cfg["search_window"]["before_seconds"])
        self.window_after: float = float(
            self.cfg["search_window"]["after_seconds"])

        self.base_width: int = int(self.cfg["target_resolution"]["width"])
        self.base_height: int = int(self.cfg["target_resolution"]["height"])

        roi_cfg = self.cfg["red_cross_roi"]
        self.center_x: int = int(roi_cfg["center_x"])
        self.center_y: int = int(roi_cfg["center_y"])
        self.box_w: int = int(roi_cfg["box_width"])
        self.box_h: int = int(roi_cfg["box_height"])
        self.dot_radius: int = int(roi_cfg["center_dot_mask_radius"])

        kf_cfg = self.cfg["killfeed_owner_roi"]
        self.kf_x1: int = int(kf_cfg["x1"])
        self.kf_y1: int = int(kf_cfg["y1"])
        self.kf_x2: int = int(kf_cfg["x2"])
        self.kf_y2: int = int(kf_cfg["y2"])
        self.kf_lookahead_frames: int = int(kf_cfg["lookahead_frames"])
        self.owner_tag: str = str(kf_cfg.get("owner_tag", "DaveD")).lower()

        hsv_cfg = self.cfg["hsv_thresholds"]
        self.lower_red_1 = np.array(hsv_cfg["lower_red_1"], dtype=np.uint8)
        self.upper_red_1 = np.array(hsv_cfg["upper_red_1"], dtype=np.uint8)
        self.lower_red_2 = np.array(hsv_cfg["lower_red_2"], dtype=np.uint8)
        self.upper_red_2 = np.array(hsv_cfg["upper_red_2"], dtype=np.uint8)
        self.min_red_pixels: int = int(hsv_cfg["min_red_pixels"])
        self.min_consecutive: int = int(hsv_cfg["min_consecutive_frames"])

        aud_cfg = self.cfg["audio_backtrack"]
        self.sample_rate: int = int(aud_cfg["sample_rate"])
        self.lookback_frames: int = int(aud_cfg["lookback_frames"])
        self.safety_buffer_frames: int = int(aud_cfg["safety_buffer_frames"])
        self.fallback_offset_frames: int = int(
            aud_cfg["default_fallback_offset_frames"])
        self.min_transient_ratio: float = float(aud_cfg["min_transient_ratio"])

    def _scale_box(
        self, video_meta: VideoMetadata, x1: int, y1: int, x2: int, y2: int
    ) -> tuple[int, int, int, int]:
        sx = video_meta.width / float(self.base_width)
        sy = video_meta.height / float(self.base_height)
        return (
            max(0, int(round(x1 * sx))),
            max(0, int(round(y1 * sy))),
            min(video_meta.width, int(round(x2 * sx))),
            min(video_meta.height, int(round(y2 * sy))),
        )

    def _compute_crosshair_roi(self, video_meta: VideoMetadata) -> tuple[int, int, int, int]:
        half_w = self.box_w // 2
        half_h = self.box_h // 2
        return self._scale_box(
            video_meta,
            self.center_x - half_w,
            self.center_y - half_h,
            self.center_x + half_w,
            self.center_y + half_h,
        )

    def _compute_killfeed_roi(self, video_meta: VideoMetadata) -> tuple[int, int, int, int]:
        return self._scale_box(video_meta, self.kf_x1, self.kf_y1, max(self.kf_x2, 360), self.kf_y2)

    def _analyze_red_cross(self, roi_bgr: np.ndarray) -> tuple[int, int, int]:
        """Returns (valid_red_pixels, raw_red_pixels, active_quadrants)."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.lower_red_1, self.upper_red_1)
        mask2 = cv2.inRange(hsv, self.lower_red_2, self.upper_red_2)
        mask = cv2.bitwise_or(mask1, mask2)

        h, w = mask.shape
        cy, cx = h // 2, w // 2
        if self.dot_radius > 0:
            cv2.circle(mask, (cx, cy), self.dot_radius, 0, thickness=-1)

        raw_red = int(cv2.countNonZero(mask))
        if raw_red > int(h * w * 0.35):
            return 0, raw_red, 0

        q_tl = cv2.countNonZero(mask[0:cy, 0:cx])
        q_tr = cv2.countNonZero(mask[0:cy, cx:w])
        q_bl = cv2.countNonZero(mask[cy:h, 0:cx])
        q_br = cv2.countNonZero(mask[cy:h, cx:w])

        active_quads = sum(1 for q in (q_tl, q_tr, q_bl, q_br) if q >= 2)
        if active_quads < 3 or raw_red < self.min_red_pixels:
            return 0, raw_red, active_quads

        return raw_red, raw_red, active_quads

    def _verify_owner_kill_via_ocr(self, kf_bgr: np.ndarray) -> tuple[bool, list[str]]:
        lines = _ocr_killfeed_lines_macos(kf_bgr)
        seen_texts: list[str] = []
        for text, min_x in lines:
            seen_texts.append(f"{text}@{min_x:.2f}")
            cleaned = text.lower().replace(" ", "")
            has_tag = (
                self.owner_tag in cleaned
                or "daved" in cleaned
                or "dave0" in cleaned
                or "claved" in cleaned
                or cleaned.startswith("dave")
            )
            if has_tag and min_x <= 0.28:
                return True, seen_texts
        return False, seen_texts

    def _save_miss_snapshot(
        self,
        video_meta: VideoMetadata,
        frame_idx: int,
        timestamp_str: str,
        reason: str,
        cx_box: tuple[int, int, int, int],
        kf_box: tuple[int, int, int, int],
    ) -> Optional[Path]:
        if not self.debug_dir:
            return None
        self.debug_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_meta.file_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None

        cx1, cy1, cx2, cy2 = cx_box
        kx1, ky1, kx2, ky2 = kf_box
        annotated = frame.copy()
        cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (0, 0, 255), 2)
        cv2.rectangle(annotated, (kx1, ky1), (kx2, ky2), (0, 255, 255), 2)

        # Paste 4x zoom of crosshair ROI in top-right for easy inspection
        zoom = cv2.resize(frame[cy1:cy2, cx1:cx2], None,
                          fx=4.0, fy=4.0, interpolation=cv2.INTER_NEAREST)
        zh, zw, _ = zoom.shape
        annotated[20: 20 + zh, annotated.shape[1] -
                  zw - 20: annotated.shape[1] - 20] = zoom

        cv2.putText(
            annotated,
            f"Frame {frame_idx} ({timestamp_str}) | {reason}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
        )
        safe_ts = timestamp_str.replace(":", "-")
        out_path = self.debug_dir / \
            f"{video_meta.file_path.stem}_{safe_ts}_f{frame_idx}.jpg"
        cv2.imwrite(str(out_path), annotated)
        return out_path

    def _count_gold_pixels(self, kf_bgr: np.ndarray) -> int:
        hsv = cv2.cvtColor(kf_bgr, cv2.COLOR_BGR2HSV)
        lower_gold = np.array(self.cfg["hsv_thresholds"].get(
            "lower_gold", [15, 90, 130]), dtype=np.uint8)
        upper_gold = np.array(self.cfg["hsv_thresholds"].get(
            "upper_gold", [38, 255, 255]), dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_gold, upper_gold)
        return int(cv2.countNonZero(mask))

    def find_visual_anchor(
        self,
        video_meta: VideoMetadata,
        approx_seconds: float,
        timestamp_str: str = "",
    ) -> Optional[tuple[int, float]]:
        self.last_miss_reason = ""
        fps = video_meta.fps
        start_frame = max(
            0, int(round((approx_seconds - self.window_before) * fps)))
        end_frame = min(
            video_meta.total_frames - 1,
            int(round((approx_seconds + self.window_after) * fps)),
        )
        if end_frame <= start_frame:
            self.last_miss_reason = "INVALID_WINDOW"
            return None

        cx_box = self._compute_crosshair_roi(video_meta)
        kf_box = self._compute_killfeed_roi(video_meta)
        cx1, cy1, cx2, cy2 = cx_box
        kx1, ky1, kx2, ky2 = kf_box

        cap = cv2.VideoCapture(str(video_meta.file_path))
        if not cap.isOpened():
            raise RuntimeError(
                f"OpenCV failed to open video: {video_meta.file_path}")

        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_indices: list[int] = []
            valid_red: list[int] = []
            gold_list: list[int] = []
            kf_crops: list[np.ndarray] = []

            for f_idx in range(start_frame, end_frame + 1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                v_red, _, _ = self._analyze_red_cross(frame[cy1:cy2, cx1:cx2])
                kf_crop = frame[ky1:ky2, kx1:kx2].copy()
                g_cnt = self._count_gold_pixels(kf_crop)

                frame_indices.append(f_idx)
                valid_red.append(v_red)
                gold_list.append(g_cnt)
                kf_crops.append(kf_crop)
        finally:
            cap.release()

        if not frame_indices:
            self.last_miss_reason = "NO_FRAMES_DECODED"
            return None

        # Step 1A: Find rising-edge gold spikes in the top killfeed row (every frame checked)
        min_gold = int(self.cfg["killfeed_owner_roi"].get(
            "min_gold_pixels", 12))
        all_ocr_seen: list[str] = []
        confirmed_kf_idx: Optional[int] = None

        i = 0
        while i < len(gold_list):
            if gold_list[i] >= min_gold:
                # Verify this is a fresh entry (low gold 3-5 frames earlier)
                prev_idx = max(0, i - 4)
                if gold_list[prev_idx] < min_gold:
                    # Probe consecutive frames right at onset with Apple Vision OCR
                    for probe_idx in range(i, min(len(kf_crops), i + 10)):
                        ok_ocr, seen = self._verify_owner_kill_via_ocr(
                            kf_crops[probe_idx])
                        if seen:
                            all_ocr_seen.extend(seen)
                        if ok_ocr:
                            confirmed_kf_idx = probe_idx
                            break
                    if confirmed_kf_idx is not None:
                        break
                # Skip past this contiguous gold block
                while i < len(gold_list) and gold_list[i] >= min_gold:
                    i += 1
            else:
                i += 1

        if confirmed_kf_idx is None:
            best_idx = int(np.argmax(gold_list))
            best_frame = frame_indices[best_idx]
            sample_ocr = list(dict.fromkeys(all_ocr_seen))[:5]
            reason = (
                f"NO_OWNER_KILLFEED (peak_gold={gold_list[best_idx]}px @ frame {best_frame}, "
                f"ocr_saw={sample_ocr})"
            )
            snap = self._save_miss_snapshot(
                video_meta, best_frame, timestamp_str, reason, cx_box, kf_box)
            self.last_miss_reason = f"{reason} | img={snap.name}" if snap else reason
            return None

        # Step 1B: Snap F_confirm to the Red Cross frame near F_kf ([F_kf - 4f, F_kf + 12f])
        win_lo = max(0, confirmed_kf_idx - 4)
        win_hi = min(len(valid_red), confirmed_kf_idx + 13)
        f_confirm = frame_indices[confirmed_kf_idx]
        has_red_cross = False

        for r_idx in range(win_lo, win_hi):
            if valid_red[r_idx] >= self.min_red_pixels:
                f_confirm = frame_indices[r_idx]
                has_red_cross = True
                break

        confidence = 0.95 if has_red_cross else 0.80
        return f_confirm, confidence


    def backtrack_audio_transient(
        self,
        video_meta: VideoMetadata,
        f_confirm: int,
    ) -> tuple[int, float]:
        fps = video_meta.fps
        start_frame = max(0, f_confirm - self.lookback_frames)
        num_frames = f_confirm - start_frame
        if num_frames < 4:
            return max(0, f_confirm - self.fallback_offset_frames), 0.25

        start_sec = start_frame / fps
        duration_sec = num_frames / fps

        pcm = extract_audio_segment_pcm(
            video_path=video_meta.file_path,
            start_seconds=start_sec,
            duration_seconds=duration_sec,
            sample_rate=self.sample_rate,
        )

        samples_per_frame = int(round(self.sample_rate / fps))
        usable_frames = min(num_frames, len(pcm) // samples_per_frame)
        if usable_frames < 4:
            return max(0, f_confirm - self.fallback_offset_frames), 0.25

        trimmed = pcm[: usable_frames * samples_per_frame]
        buckets = trimmed.reshape(usable_frames, samples_per_frame)

        sample_diff = np.abs(np.diff(buckets, axis=1, prepend=buckets[:, :1]))
        frame_transient = np.percentile(sample_diff, 98, axis=1)
        frame_peak = np.max(np.abs(buckets), axis=1)
        envelope = 0.55 * frame_transient + 0.45 * frame_peak

        upward_diff = np.maximum(0.0, np.diff(envelope, prepend=envelope[0]))

        search_limit = max(1, usable_frames - 1)
        best_local_idx = int(np.argmax(upward_diff[:search_limit]))
        max_jump = float(upward_diff[best_local_idx])
        median_baseline = float(np.median(envelope) + 1e-6)
        transient_ratio = max_jump / median_baseline

        if transient_ratio >= self.min_transient_ratio:
            raw_shot_frame = start_frame + best_local_idx
            f_shot = max(0, raw_shot_frame - self.safety_buffer_frames)
            confidence = min(
                1.0, 0.5 + 0.5 * (transient_ratio / (self.min_transient_ratio * 2.5)))
            return f_shot, round(confidence, 3)

        f_shot = max(0, f_confirm - self.fallback_offset_frames)
        return f_shot, 0.35

    def detect_kill(
        self,
        video_meta: VideoMetadata,
        note_entry: NoteEntry,
    ) -> Optional[KillLock]:
        visual_result = self.find_visual_anchor(
            video_meta, note_entry.approx_seconds, note_entry.timestamp_str
        )
        if visual_result is None:
            return None

        f_confirm, vis_conf = visual_result
        f_shot, aud_conf = self.backtrack_audio_transient(
            video_meta, f_confirm)

        return KillLock(
            approx_seconds=note_entry.approx_seconds,
            timestamp_str=note_entry.timestamp_str,
            f_confirm=f_confirm,
            f_shot=f_shot,
            visual_confidence=vis_conf,
            audio_confidence=aud_conf,
            label=note_entry.label,
        )
