# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Video quality measurement: crop, 2D FFT & round-trip SSIM resolution, true FPS, SI/TI, noise."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import re
import subprocess
import time
from typing import Any

import numpy as np

from vq.health import SourceHealth, analyze_source_health
from vq.probe import MediaInfo, select_sample_windows
from vq.progress import ProgressReporter
from vq.spatial import (
    STANDARD_HEIGHTS,
    _even,
    compute_ssim,
    compute_ssim_stats,
    estimate_fft_effective_resolution,
    evaluate_roundtrip_ssim,
    evaluate_roundtrip_ssim_detailed,
    pick_effective_resolution,
    resample_luma,
)

STANDARD_FPS = (5.0, 10.0, 12.0, 15.0, 20.0, 23.976, 24.0, 25.0, 29.97, 30.0, 48.0, 50.0, 59.94, 60.0, 120.0)

_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


@dataclass(frozen=True)
class CropBox:
    width: int
    height: int
    x: int
    y: int

    @property
    def ffmpeg_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisResult:
    source_width: int
    source_height: int
    active_width: int
    active_height: int
    crop: CropBox | None
    fft_width: int
    fft_height: int
    roundtrip_ssim: dict[int, float]
    roundtrip_p10_ssim: dict[int, float]
    effective_width: int
    effective_height: int
    nominal_fps: float
    measured_unique_fps: float
    effective_fps: float
    duplicate_ratio: float
    si: float
    ti: float
    spatial_complexity: float
    temporal_motion: float
    noise_level: float
    content_type: str
    samples_used: int
    health: SourceHealth | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["crop"] = self.crop.to_dict() if self.crop else None
        data["roundtrip_ssim"] = {str(k): round(v, 5) for k, v in self.roundtrip_ssim.items()}
        data["roundtrip_p10_ssim"] = {str(k): round(v, 5) for k, v in self.roundtrip_p10_ssim.items()}
        data["health"] = self.health.to_dict() if self.health else None
        return data


def snap_fps(measured_fps: float, nominal_fps: float) -> float:
    """Snap measured effective FPS to the nearest clean standard rate <= nominal_fps."""
    if nominal_fps <= 0.0:
        return 30.0
    if measured_fps >= nominal_fps * 0.90:
        return round(nominal_fps, 3)

    is_ntsc = abs(nominal_fps - round(nominal_fps)) > 0.01
    ntsc_rates = (5.0, 10.0, 12.0, 15.0, 20.0, 23.976, 25.0, 29.97, 48.0, 50.0, 59.94, 119.88)
    int_rates = (5.0, 10.0, 12.0, 15.0, 20.0, 24.0, 25.0, 30.0, 48.0, 50.0, 60.0, 120.0)
    rates = ntsc_rates if is_ntsc else int_rates

    target = measured_fps * 0.98
    candidates = [f for f in rates if f <= nominal_fps * 1.01]
    for rate in candidates:
        if rate >= target:
            return rate
    return round(nominal_fps, 3)


def analyze_frame_cadence(
    clips: list[list[np.ndarray]],
    nominal_fps: float,
    blk_max_thresh: float = 2.8,
    blk_p99_thresh: float = 1.5,
    mae_thresh: float = 0.40,
) -> tuple[float, float, float, float, float]:
    """Analyze consecutive frames using mpdecimate-style 8x8 block diffs.

    Returns (measured_unique_fps, effective_fps, duplicate_ratio, temporal_motion, ti).
    """
    total_pairs = 0
    total_dups = 0
    window_fps_estimates: list[float] = []
    active_motions: list[float] = []
    ti_values: list[float] = []

    for clip in clips:
        if len(clip) < 3:
            continue
        unique_indices = [0]
        clip_pairs = 0
        clip_dups = 0
        for idx in range(1, len(clip)):
            prev = clip[idx - 1].astype(np.float32)
            curr = clip[idx].astype(np.float32)
            signed_diff = curr - prev
            diff = np.abs(signed_diff)
            mae = float(np.mean(diff))

            h, w = diff.shape
            bh, bw = h // 8, w // 8
            if bh >= 1 and bw >= 1:
                blk = diff[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).mean(axis=(1, 3))
                blk_max = float(blk.max())
                blk_p99 = float(np.percentile(blk, 99))
            else:
                blk_max = float(diff.max())
                blk_p99 = float(np.percentile(diff, 99))

            clip_pairs += 1
            is_dup = (
                (blk_max < blk_max_thresh and blk_p99 < blk_p99_thresh and mae < mae_thresh)
                or (mae < 0.15 and blk_max < 3.5 and blk_p99 < 2.2)
            )
            if is_dup:
                clip_dups += 1
            else:
                unique_indices.append(idx)
                active_motions.append(mae)
                # ITU-T P.910 Temporal Information: std(frame[t] - frame[t-1])
                ti_values.append(float(np.std(signed_diff)))

        total_pairs += clip_pairs
        total_dups += clip_dups
        if len(unique_indices) >= 2 and clip_pairs > 0:
            unique_ratio = (len(unique_indices) - 1) / float(clip_pairs)
            gaps = np.diff(unique_indices)
            median_gap = float(np.median(gaps))
            fps_from_ratio = nominal_fps * unique_ratio
            fps_from_gap = nominal_fps / max(1.0, median_gap)
            window_fps_estimates.append(max(fps_from_ratio, min(nominal_fps, fps_from_gap)))

    if total_pairs == 0:
        return (round(nominal_fps, 3), round(nominal_fps, 3), 0.0, 0.0, 0.0)

    dup_ratio = total_dups / float(total_pairs)
    ti_score = float(np.percentile(ti_values, 95)) if ti_values else 0.0

    if not window_fps_estimates:
        # True completely static video (still image / slide)
        measured = min(nominal_fps, 5.0)
        eff = snap_fps(measured, nominal_fps)
        return (round(measured, 3), eff, round(dup_ratio, 4), 0.0, round(ti_score, 2))

    # Require genuine cadence duplication (>= 30% duplicate frames) before reducing FPS
    if dup_ratio < 0.30:
        measured = nominal_fps
        eff = round(nominal_fps, 3)
    else:
        measured = float(np.percentile(window_fps_estimates, 75))
        measured = min(nominal_fps, max(5.0, measured))
        eff = snap_fps(measured, nominal_fps)
        # Never drop below 12fps unless truly static (>= 95% duplicates)
        if dup_ratio < 0.95 and nominal_fps >= 12.0 and eff < 12.0:
            eff = 12.0

    motion_score = 0.0
    if active_motions:
        motion_score = float(np.clip(np.mean(active_motions) * 6.0, 0.0, 100.0))

    return (round(measured, 3), eff, round(dup_ratio, 4), round(motion_score, 2), round(ti_score, 2))


def measure_spatial_and_noise(frames: list[np.ndarray]) -> tuple[float, float, float]:
    """Compute ITU-T P.910 SI, normalized spatial complexity, and Immerkaer noise level."""
    if not frames:
        return (0.0, 0.0, 0.0)

    si_values: list[float] = []
    grad_scores: list[float] = []
    noise_scores: list[float] = []

    for frame in frames:
        img = frame.astype(np.float32)
        if img.shape[0] < 4 or img.shape[1] < 4:
            continue

        # Standard Sobel kernels (unnormalized for ITU-T P.910 SI)
        gx_raw = (
            -img[:-2, :-2] + img[:-2, 2:]
            - 2.0 * img[1:-1, :-2] + 2.0 * img[1:-1, 2:]
            - img[2:, :-2] + img[2:, 2:]
        )
        gy_raw = (
            -img[:-2, :-2] - 2.0 * img[:-2, 1:-1] - img[:-2, 2:]
            + img[2:, :-2] + 2.0 * img[2:, 1:-1] + img[2:, 2:]
        )
        mag_raw = np.sqrt(gx_raw * gx_raw + gy_raw * gy_raw)
        si_values.append(float(np.std(mag_raw)))
        grad_scores.append(float(np.mean(mag_raw)) / 8.0)

        # Immerkaer fast noise estimator
        lap = (
            img[:-2, :-2] - 2.0 * img[:-2, 1:-1] + img[:-2, 2:]
            - 2.0 * img[1:-1, :-2] + 4.0 * img[1:-1, 1:-1] - 2.0 * img[1:-1, 2:]
            + img[2:, :-2] - 2.0 * img[2:, 1:-1] + img[2:, 2:]
        )
        sigma = math.sqrt(math.pi / 2.0) * float(np.mean(np.abs(lap))) / 6.0
        noise_scores.append(sigma)

    si = float(np.max(si_values)) if si_values else 0.0
    spatial = float(np.clip(np.mean(grad_scores) * 5.0, 0.0, 100.0)) if grad_scores else 0.0
    noise = float(np.mean(noise_scores)) if noise_scores else 0.0
    return (round(si, 2), round(spatial, 2), round(noise, 3))


def classify_content(
    si: float,
    ti: float,
    noise_level: float,
    duplicate_ratio: float,
) -> str:
    if ti < 1.0 and duplicate_ratio > 0.90:
        return "static"
    if noise_level > 4.5:
        return "grainy"
    if duplicate_ratio > 0.45 and noise_level < 1.2:
        return "screencast"
    if ti > 18.0:
        return "high_motion"
    if ti < 5.0 and si < 35.0:
        return "low_motion"
    return "standard"


def align_crop_box(
    orig_w: int,
    orig_h: int,
    min_x: int,
    min_y: int,
    max_x2: int,
    max_y2: int,
    *,
    align: int = 8,
) -> CropBox | None:
    """Clamp, filter, and align a detected crop box downward to mod-8 dimensions."""
    min_x = max(0, min_x - (min_x % 2))
    min_y = max(0, min_y - (min_y % 2))
    raw_w = _even(min(orig_w - min_x, max_x2 - min_x), minimum=0)
    raw_h = _even(min(orig_h - min_y, max_y2 - min_y), minimum=0)

    if raw_w < align or raw_h < align:
        return None

    # Ignore negligible border trims (< 2% area) before alignment rounding
    if (raw_w * raw_h) / float(orig_w * orig_h) > 0.98:
        return None

    cw = (raw_w // align) * align
    ch = (raw_h // align) * align
    if cw <= 0 or ch <= 0:
        return None

    # Center trimmed remainder while keeping offsets even for 4:2:0 chroma alignment
    x = min_x + (((raw_w - cw) // 2) & ~1)
    y = min_y + (((raw_h - ch) // 2) & ~1)
    x = min(x, max(0, orig_w - cw))
    y = min(y, max(0, orig_h - ch))
    x -= x % 2
    y -= y % 2

    return CropBox(width=cw, height=ch, x=x, y=y)


def detect_crop(
    path: str,
    orig_w: int,
    orig_h: int,
    windows: list[tuple[float, float]],
    *,
    progress: ProgressReporter | None = None,
) -> CropBox | None:
    """Detect stable black bars across sample windows using ffmpeg cropdetect."""
    boxes: list[tuple[int, int, int, int]] = []
    for start, _length in windows:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-ss", f"{start:.3f}",
            "-i", path,
            "-an", "-sn", "-dn",
            "-frames:v", "4",
            "-vf", "cropdetect=limit=24:round=2:reset=0",
            "-f", "null",
            "-",
        ]
        if progress:
            progress.cmd(cmd)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        for match in _CROP_RE.finditer(proc.stderr):
            cw, ch, cx, cy = (int(match.group(i)) for i in range(1, 5))
            if cw >= orig_w * 0.35 and ch >= orig_h * 0.35:
                boxes.append((cw, ch, cx, cy))

    if not boxes:
        return None

    min_x = min(b[2] for b in boxes)
    min_y = min(b[3] for b in boxes)
    max_x2 = max(b[2] + b[0] for b in boxes)
    max_y2 = max(b[3] + b[1] for b in boxes)

    return align_crop_box(orig_w, orig_h, min_x, min_y, max_x2, max_y2, align=8)


def _extract_luma_frames(
    path: str,
    start: float,
    width: int,
    height: int,
    vf: str | None = None,
    num_frames: int = 1,
    duration: float | None = None,
    progress: ProgressReporter | None = None,
) -> list[np.ndarray]:
    """Decode raw 8-bit grayscale frames from ffmpeg directly into numpy arrays."""
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-ss", f"{start:.3f}",
    ]
    if duration is not None:
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend(["-i", path, "-an", "-sn", "-dn"])

    if vf:
        cmd.extend(["-vf", vf])

    if duration is None:
        cmd.extend(["-frames:v", str(num_frames)])
    else:
        cmd.extend(["-fps_mode", "passthrough"])

    cmd.extend(["-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"])
    if progress:
        progress.cmd(cmd)
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return []

    frame_size = width * height
    total_frames = len(proc.stdout) // frame_size
    if total_frames <= 0:
        return []

    buf = np.frombuffer(proc.stdout[: total_frames * frame_size], dtype=np.uint8)
    arr = buf.reshape((total_frames, height, width))
    return [arr[i].copy() for i in range(total_frames)]


def analyze_video(
    media: MediaInfo,
    *,
    num_samples: int = 5,
    sample_duration: float = 2.0,
    enable_crop: bool = True,
    enable_purify: bool = True,
    ssim_threshold: float = 0.988,
    p10_threshold: float = 0.955,
    progress: ProgressReporter | None = None,
) -> AnalysisResult:
    """Run full spatial, temporal, crop, SI/TI, and noise analysis on a probed video."""
    orig_w = media.video.width
    orig_h = media.video.height
    windows = select_sample_windows(media.duration, num_samples, sample_duration)
    label = f"Analyzing {os.path.basename(media.path)}"

    if progress:
        progress.info(
            f"Analyze {os.path.basename(media.path)}: {orig_w}x{orig_h} @ {media.video.fps:.2f} fps, "
            f"{media.duration:.1f}s ({len(windows)} sample window(s))"
        )
        progress.bar(label, 0, 5, "(crop detection)")

    t_phase = time.perf_counter()
    crop: CropBox | None = None
    if enable_crop and orig_w >= 160 and orig_h >= 120:
        crop = detect_crop(media.path, orig_w, orig_h, windows, progress=progress)

    active_w = crop.width if crop else orig_w
    active_h = crop.height if crop else orig_h
    crop_vf = crop.ffmpeg_filter if crop else None

    if progress:
        crop_msg = crop.ffmpeg_filter if crop else "none"
        progress.info(f"Crop detection: {crop_msg} -> active {active_w}x{active_h} ({time.perf_counter() - t_phase:.1f}s)")
        progress.bar(label, 1, 5, "(sampling luma frames)")

    # 1. Extract representative full-resolution luma frames for FFT, SSIM, SI & noise
    t_phase = time.perf_counter()
    spatial_frames: list[np.ndarray] = []
    for start, length in windows:
        mid = start + length * 0.5
        frames = _extract_luma_frames(
            media.path,
            start=mid,
            width=active_w,
            height=active_h,
            vf=crop_vf,
            num_frames=1,
            progress=progress,
        )
        spatial_frames.extend(frames)

    if progress:
        progress.info(f"Extracted {len(spatial_frames)} full-res luma frame(s) ({time.perf_counter() - t_phase:.1f}s)")
        progress.bar(label, 2, 5, "(FFT & round-trip SSIM)")

    t_phase = time.perf_counter()
    fft_w, fft_h = estimate_fft_effective_resolution(spatial_frames)
    if fft_w == 0 or fft_h == 0:
        fft_w, fft_h = active_w, active_h

    roundtrip_ssim, roundtrip_p10 = evaluate_roundtrip_ssim_detailed(spatial_frames, active_w, active_h)
    eff_w, eff_h = pick_effective_resolution(
        active_w,
        active_h,
        fft_w,
        fft_h,
        roundtrip_ssim,
        ssim_threshold=ssim_threshold,
        roundtrip_p10_ssim=roundtrip_p10,
        p10_threshold=p10_threshold,
    )

    si, spatial_complexity, noise_level = measure_spatial_and_noise(spatial_frames)

    if progress:
        progress.info(
            f"Spatial: effective {eff_w}x{eff_h} (FFT {fft_w}x{fft_h}), SI={si:.1f}, "
            f"noise={noise_level:.2f} ({time.perf_counter() - t_phase:.1f}s)"
        )
        if roundtrip_ssim:
            rt_str = ", ".join(
                f"{h}p={s:.4f}(p10={roundtrip_p10.get(h, s):.4f})"
                for h, s in sorted(roundtrip_ssim.items(), reverse=True)
            )
            progress.detail(f"Round-trip SSIM: {rt_str}")
        progress.bar(label, 3, 5, "(FPS cadence & motion)")

    # 2. Extract low-res continuous clips for true FPS cadence & TI
    t_phase = time.perf_counter()
    proxy_w = _even(min(active_w, 320), minimum=64)
    proxy_h = _even(int(round(active_h * (proxy_w / float(active_w)))), minimum=64)
    scale_vf = f"scale={proxy_w}:{proxy_h}:flags=bilinear"
    cadence_vf = f"{crop_vf},{scale_vf}" if crop_vf else scale_vf

    cadence_windows = windows if len(windows) <= 3 else [windows[0], windows[len(windows) // 2], windows[-1]]
    cadence_cap = 1.0 if media.video.fps >= 15.0 else 2.0
    clips: list[list[np.ndarray]] = []
    for start, length in cadence_windows:
        clip_frames = _extract_luma_frames(
            media.path,
            start=start,
            width=proxy_w,
            height=proxy_h,
            vf=cadence_vf,
            duration=min(length, cadence_cap),
            progress=progress,
        )
        if clip_frames:
            clips.append(clip_frames)

    measured_fps, eff_fps, dup_ratio, temporal_motion, ti = analyze_frame_cadence(
        clips, media.video.fps
    )

    if progress:
        total_cf = sum(len(c) for c in clips)
        progress.info(
            f"Cadence ({total_cf} proxy frames): true FPS {eff_fps:.2f} "
            f"(dup {dup_ratio * 100:.0f}%), TI={ti:.1f} ({time.perf_counter() - t_phase:.1f}s)"
        )
        progress.bar(label, 4, 5, "(source health)")

    t_phase = time.perf_counter()
    content_type = classify_content(si, ti, noise_level, dup_ratio)
    health = analyze_source_health(
        spatial_frames,
        clips,
        noise_level,
        enable_purify=enable_purify,
        source_size=(orig_w, orig_h),
        active_size=(active_w, active_h),
        effective_size=(eff_w, eff_h),
        duplicate_ratio=dup_ratio,
    )

    if progress:
        progress.info(
            f"Health: {health.health_score:.1f}/100 (signal {health.signal_health:.1f}, "
            f"blk={health.blockiness:.1f}, rng={health.ringing:.1f}, tmp={health.temporal_instability:.1f}, "
            f"fake={health.fake_capacity:.1f}, bnd={health.banding_score:.1f}, "
            f"purify={health.purify_vf or 'none'}) ({time.perf_counter() - t_phase:.1f}s)"
        )
        progress.bar(label, 5, 5, f"(health {health.health_score:.0f}/100)")
        progress.finish_bar()

    return AnalysisResult(
        source_width=orig_w,
        source_height=orig_h,
        active_width=active_w,
        active_height=active_h,
        crop=crop,
        fft_width=fft_w,
        fft_height=fft_h,
        roundtrip_ssim=roundtrip_ssim,
        roundtrip_p10_ssim=roundtrip_p10,
        effective_width=eff_w,
        effective_height=eff_h,
        nominal_fps=media.video.fps,
        measured_unique_fps=measured_fps,
        effective_fps=eff_fps,
        duplicate_ratio=dup_ratio,
        si=si,
        ti=ti,
        spatial_complexity=spatial_complexity,
        temporal_motion=temporal_motion,
        noise_level=noise_level,
        content_type=content_type,
        samples_used=len(windows),
        health=health,
    )
