# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reference-free source health analysis (4 signal-anomaly classes) and adaptive purification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SourceHealth:
    health_score: float          # 0..100 overall 4-class source health (Q_src)
    signal_health: float         # 0..100 classes 1/2/4 signal cleanliness (artifacts/noise/banding)
    temporal_instability: float  # 0..100 class 1: flicker / sensor snow / dark-light noise
    blockiness: float            # 0..100 class 2a: 8x8 DCT mosaic / macroblocking
    ringing: float               # 0..100 class 2b: edge halo / mosquito ringing
    artifact_score: float        # 0..100 combined class 2: unnatural high-freq artifacts
    fake_capacity: float         # 0..100 class 3: upscaled resolution / duplicate FPS / black bars
    banding_score: float         # 0..100 class 4: 8-bit stair-step color banding
    purify_filters: list[str]    # adaptive ffmpeg pre-filters (deblock, hqdn3d, gradfun)
    prefer_10bit: bool           # True when 10-bit encoding avoids re-banding / saves bits

    @property
    def purify_vf(self) -> str | None:
        return ",".join(self.purify_filters) if self.purify_filters else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["purify_vf"] = self.purify_vf
        return data


def measure_blockiness(frames: list[np.ndarray]) -> float:
    """Measure 8x8 block-boundary discontinuity (Wang-Bovik style) in 0..100.

    Natural clean images have boundary_jump / interior_jump ~= 1.0.
    Compressed blocky/mosaic images show elevated jumps specifically at x%8==7 and y%8==7,
    especially across otherwise flat 8x8 interiors.
    """
    if not frames:
        return 0.0

    ratios: list[float] = []
    flat_step_scores: list[float] = []

    for frame in frames:
        img = frame.astype(np.float32)
        h, w = img.shape
        if h < 32 or w < 32:
            continue

        # Horizontal pixel differences: col i is |img[:, i+1] - img[:, i]|
        dx = np.abs(img[:, 1:] - img[:, :-1])
        # Vertical pixel differences: row i is |img[i+1, :] - img[i, :]|
        dy = np.abs(img[1:, :] - img[:-1, :])

        # Boundary columns: indices 7, 15, 23, ...
        bx_idx = np.arange(7, dx.shape[1], 8)
        ix_mask = np.ones(dx.shape[1], dtype=bool)
        ix_mask[bx_idx] = False

        by_idx = np.arange(7, dy.shape[0], 8)
        iy_mask = np.ones(dy.shape[0], dtype=bool)
        iy_mask[by_idx] = False

        if len(bx_idx) < 2 or len(by_idx) < 2:
            continue

        bx_mean = float(np.mean(dx[:, bx_idx]))
        ix_mean = float(np.mean(dx[:, ix_mask]))
        by_mean = float(np.mean(dy[by_idx, :]))
        iy_mean = float(np.mean(dy[iy_mask, :]))

        # Only meaningful when image is not totally blank
        rx = bx_mean / max(ix_mean, 0.35) if bx_mean > 0.3 else 1.0
        ry = by_mean / max(iy_mean, 0.35) if by_mean > 0.3 else 1.0
        ratios.append(0.5 * (rx + ry))

        # Flat-interior block step detector (strongest signature of heavy mosaic):
        # Blocks whose interior std is tiny (< 1.5) yet whose 8x8 border jump is noticeable (> 2.5)
        bh, bw = h // 8, w // 8
        blks = img[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8)
        interior_std = blks[:, 1:7, :, 1:7].std(axis=(1, 3))
        if bh >= 2 and bw >= 2:
            right_jump = np.abs(blks[:, :, :-1, 7] - blks[:, :, 1:, 0]).mean(axis=1)
            bot_jump = np.abs(blks[:-1, 7, :, :] - blks[1:, 0, :, :]).mean(axis=2)
            flat_pair_x = (interior_std[:, :-1] < 1.5) & (interior_std[:, 1:] < 1.5)
            flat_pair_y = (interior_std[:-1, :] < 1.5) & (interior_std[1:, :] < 1.5)
            step_x = flat_pair_x & (right_jump > 2.2)
            step_y = flat_pair_y & (bot_jump > 2.2)
            total_pairs = flat_pair_x.size + flat_pair_y.size
            if total_pairs > 0:
                flat_step_scores.append(
                    (float(np.sum(step_x)) + float(np.sum(step_y))) / float(total_pairs)
                )

    if not ratios:
        return 0.0

    mean_ratio = float(np.mean(ratios))
    # ratio 1.04 -> 0, 1.15 -> ~20, 1.35 -> ~55, 1.60+ -> 100
    ratio_score = np.clip((mean_ratio - 1.04) * 180.0, 0.0, 100.0)
    flat_score = (
        np.clip(float(np.mean(flat_step_scores)) * 450.0, 0.0, 100.0)
        if flat_step_scores
        else 0.0
    )
    return round(float(max(ratio_score, 0.65 * ratio_score + 0.55 * flat_score)), 2)


def measure_ringing(frames: list[np.ndarray]) -> float:
    """Measure edge-adjacent oscillatory halo / mosquito ringing artifact energy in 0..100."""
    if not frames:
        return 0.0

    scores: list[float] = []
    for frame in frames:
        img = frame.astype(np.float32)
        h, w = img.shape
        if h < 24 or w < 24:
            continue

        gx = np.abs(img[1:-1, 2:] - img[1:-1, :-2]) * 0.5
        gy = np.abs(img[2:, 1:-1] - img[:-2, 1:-1]) * 0.5
        grad = np.sqrt(gx * gx + gy * gy)

        # Signed 2nd-derivative high-pass residual
        lap = np.abs(
            4.0 * img[1:-1, 1:-1]
            - img[:-2, 1:-1]
            - img[2:, 1:-1]
            - img[1:-1, :-2]
            - img[1:-1, 2:]
        )

        strong_edge = grad > 35.0
        if int(np.sum(strong_edge)) < 20:
            continue

        # 2px inner exclusion zone (legitimate anti-aliased edge transition)
        inner = strong_edge.copy()
        for shift in (1, 2):
            inner[shift:, :] |= strong_edge[:-shift, :]
            inner[:-shift, :] |= strong_edge[shift:, :]
            inner[:, shift:] |= strong_edge[:, :-shift]
            inner[:, :-shift] |= strong_edge[:, shift:]

        # 3..5px outer ring where mosquito ringing / over-sharpening halos live
        outer = inner.copy()
        for shift in (3, 4):
            outer[shift:, :] |= strong_edge[:-shift, :]
            outer[:-shift, :] |= strong_edge[shift:, :]
            outer[:, shift:] |= strong_edge[:, :-shift]
            outer[:, :-shift] |= strong_edge[:, shift:]

        # Restrict ring to locally quiet pixels so real texture near edges is not miscounted
        halo = outer & (~inner) & (grad < 6.0)
        flat = (~outer) & (grad < 4.0)

        if int(np.sum(halo)) < 40 or int(np.sum(flat)) < 150:
            continue

        halo_hp = float(np.mean(lap[halo]))
        flat_hp = float(np.mean(lap[flat]))
        # Clean anti-aliased edges have halo_hp ~= flat_hp + 0..3; mosquito ringing jumps +6..25
        excess = max(0.0, halo_hp - flat_hp - 5.5)
        scores.append(float(np.clip(excess * 5.0, 0.0, 100.0)))

    return round(float(np.mean(scores)), 2) if scores else 0.0


def measure_temporal_instability(
    clips: list[list[np.ndarray]],
    spatial_noise: float,
) -> float:
    """Measure class 1: temporal high-frequency jitter/snow in static flat regions (0..100)."""
    flat_temporal_stds: list[float] = []

    for clip in clips:
        if len(clip) < 3:
            continue
        # Sample up to 16 consecutive pairs per clip
        step = max(1, (len(clip) - 1) // 16)
        for idx in range(step, len(clip), step):
            prev = clip[idx - 1].astype(np.float32)
            curr = clip[idx].astype(np.float32)
            h, w = curr.shape
            if h < 16 or w < 16:
                continue

            # Exclude exact duplicate frames (they have 0 temporal noise by construction)
            diff = curr - prev
            if float(np.mean(np.abs(diff))) < 0.08:
                continue

            # Locate spatially flat pixels (low Sobel gradient)
            gx = np.abs(curr[1:-1, 2:] - curr[1:-1, :-2]) * 0.5
            gy = np.abs(curr[2:, 1:-1] - curr[:-2, 1:-1]) * 0.5
            flat_mask = (gx + gy) < 5.0

            # Exclude blocks undergoing real bulk motion by checking 8x8 block mean shift
            bh, bw = (h - 2) // 8, (w - 2) // 8
            if bh < 2 or bw < 2:
                continue
            d_crop = diff[1 : 1 + bh * 8, 1 : 1 + bw * 8]
            f_crop = flat_mask[: bh * 8, : bw * 8]

            d_blk = d_crop.reshape(bh, 8, bw, 8)
            blk_mean_shift = np.abs(d_blk.mean(axis=(1, 3)))
            # Zero-mean jitter in static blocks: bulk shift < 1.5
            static_blk = np.repeat(np.repeat(blk_mean_shift < 1.5, 8, axis=0), 8, axis=1)
            mask = f_crop & static_blk
            if int(np.sum(mask)) >= 120:
                flat_temporal_stds.append(float(np.std(d_crop[mask])))

    t_std = float(np.median(flat_temporal_stds)) if flat_temporal_stds else 0.0
    # Combine flat-region temporal jitter with spatial Immerkaer noise floor
    # Clean video: t_std < 0.7, spatial_noise < 1.5 -> score ~0
    # Snowy / dark-light noisy video: t_std ~ 3..10, spatial_noise ~ 4..12 -> score 40..100
    t_score = np.clip((t_std - 0.85) * 16.0, 0.0, 100.0)
    s_score = np.clip((spatial_noise - 2.2) * 12.0, 0.0, 100.0)
    return round(float(max(t_score, 0.6 * t_score + 0.5 * s_score)), 2)


def measure_banding(frames: list[np.ndarray]) -> float:
    """Measure class 4: 8-bit stair-step color banding in smooth gradients (0..100).

    Applies a 3x3 mean filter first to suppress +/-1 codec dither while preserving
    flat banding plateaus and abrupt contour steps across 32x32 blocks.
    """
    if not frames:
        return 0.0

    ratios: list[float] = []
    for frame in frames:
        raw = frame.astype(np.float32)
        if raw.shape[0] < 66 or raw.shape[1] < 66:
            continue

        sm = (
            raw[:-2, :-2] + raw[:-2, 1:-1] + raw[:-2, 2:]
            + raw[1:-1, :-2] + raw[1:-1, 1:-1] + raw[1:-1, 2:]
            + raw[2:, :-2] + raw[2:, 1:-1] + raw[2:, 2:]
        ) / 9.0

        h, w = sm.shape
        bh, bw = h // 32, w // 32
        if bh < 2 or bw < 2:
            continue

        bf = sm[: bh * 32, : bw * 32].reshape(bh, 32, bw, 32).transpose(0, 2, 1, 3)
        b_rng = bf.max(axis=(2, 3)) - bf.min(axis=(2, 3))
        dx = np.abs(bf[:, :, :, 1:] - bf[:, :, :, :-1])
        dy = np.abs(bf[:, :, 1:, :] - bf[:, :, :-1, :])
        mean_step = 0.5 * (dx.mean(axis=(2, 3)) + dy.mean(axis=(2, 3)))

        cand = (b_rng >= 5.0) & (b_rng <= 48.0) & (mean_step < 2.0)
        n_cand = int(np.sum(cand))
        if n_cand < 4:
            continue

        flat_frac = 0.5 * ((dx < 0.6).mean(axis=(2, 3)) + (dy < 0.6).mean(axis=(2, 3)))
        step_frac = 0.5 * ((dx >= 1.8).mean(axis=(2, 3)) + (dy >= 1.8).mean(axis=(2, 3)))
        banded_mask = cand & (flat_frac > 0.72) & (step_frac > 0.015)
        ratios.append(float(np.sum(banded_mask)) / float(n_cand))

    if not ratios:
        return 0.0
    mean_r = float(np.mean(ratios))
    # < 0.08 normal -> 0, 0.25+ noticeable banding -> 28..100
    return round(float(np.clip((mean_r - 0.08) * 165.0, 0.0, 100.0)), 2)


def measure_fake_capacity(
    source_size: tuple[int, int] | None = None,
    active_size: tuple[int, int] | None = None,
    effective_size: tuple[int, int] | None = None,
    duplicate_ratio: float = 0.0,
) -> float:
    """Measure class 3: wasted container capacity (0..100) from upscaling, duplicate FPS, and black bars."""
    bar_waste = 0.0
    if source_size is not None and active_size is not None:
        src_px = max(1, source_size[0] * source_size[1])
        act_px = max(0, min(src_px, active_size[0] * active_size[1]))
        bar_waste = max(0.0, 1.0 - act_px / float(src_px))
        if bar_waste < 0.02:
            bar_waste = 0.0

    res_waste = 0.0
    if active_size is not None and effective_size is not None:
        act_px = max(1, active_size[0] * active_size[1])
        eff_px = max(0, min(act_px, effective_size[0] * effective_size[1]))
        res_waste = max(0.0, 1.0 - eff_px / float(act_px))

    # Only count genuine cadence duplication (>= 30% duplicate frames) as FPS bloat
    fps_waste = float(np.clip(duplicate_ratio, 0.0, 1.0)) if duplicate_ratio >= 0.30 else 0.0

    useful_ratio = (1.0 - bar_waste) * (1.0 - res_waste) * (1.0 - fps_waste)
    return round(float(np.clip((1.0 - useful_ratio) * 100.0, 0.0, 100.0)), 2)


def analyze_source_health(
    spatial_frames: list[np.ndarray],
    clips: list[list[np.ndarray]],
    spatial_noise: float,
    *,
    enable_purify: bool = True,
    source_size: tuple[int, int] | None = None,
    active_size: tuple[int, int] | None = None,
    effective_size: tuple[int, int] | None = None,
    duplicate_ratio: float = 0.0,
) -> SourceHealth:
    """Evaluate all 4 unified defect classes and build an adaptive purification chain."""
    blockiness = measure_blockiness(spatial_frames)
    ringing = measure_ringing(spatial_frames)
    artifact_score = round(float(min(100.0, max(blockiness, 0.75 * blockiness + 0.45 * ringing))), 2)
    temporal_instability = measure_temporal_instability(clips, spatial_noise)
    fake_capacity = measure_fake_capacity(
        source_size=source_size,
        active_size=active_size,
        effective_size=effective_size,
        duplicate_ratio=duplicate_ratio,
    )
    banding_score = measure_banding(spatial_frames)

    # Classes 1/2/4 signal cleanliness (used for VMAF target relaxation)
    signal_penalty = (
        0.45 * artifact_score
        + 0.35 * temporal_instability
        + 0.20 * banding_score
    )
    signal_health = round(float(np.clip(100.0 - signal_penalty, 20.0, 100.0)), 1)

    # Overall 4-class source health Q_src in [20, 100] including Class 3 fake capacity
    total_penalty = signal_penalty + 0.50 * fake_capacity
    health_score = round(float(np.clip(100.0 - total_penalty, 20.0, 100.0)), 1)

    purify_filters: list[str] = []
    if enable_purify:
        # Class 2: Deblock mosaic / macroblocking
        if blockiness >= 50.0:
            purify_filters.append("deblock=filter=strong:block=8:alpha=0.12:beta=0.06")
        elif blockiness >= 25.0:
            purify_filters.append("deblock=filter=weak:block=8")

        # Class 1: Lightweight temporal/3D denoise for sensor snow / dark-light flicker
        if temporal_instability >= 55.0:
            purify_filters.append("hqdn3d=3.0:2.0:6.0:4.5")
        elif temporal_instability >= 25.0:
            purify_filters.append("hqdn3d=1.5:1.2:4.0:3.0")

        # Class 4: Gentle debanding for 8-bit stair-step contours
        if banding_score >= 55.0:
            purify_filters.append("gradfun=strength=1.8:radius=16")
        elif banding_score >= 25.0:
            purify_filters.append("gradfun=strength=1.2:radius=16")

    prefer_10bit = (banding_score >= 20.0) or (temporal_instability >= 25.0)

    return SourceHealth(
        health_score=health_score,
        signal_health=signal_health,
        temporal_instability=temporal_instability,
        blockiness=blockiness,
        ringing=ringing,
        artifact_score=artifact_score,
        fake_capacity=fake_capacity,
        banding_score=banding_score,
        purify_filters=purify_filters,
        prefer_10bit=prefer_10bit,
    )


def calibrate_target_vmaf(base_vmaf: float, health_score: float) -> float:
    """Calibrate target VMAF downward when the source itself has compression/noise defects.

    Healthy source (Q_src >= 85): target VMAF is unchanged.
    Degraded source (Q_src < 85): target relaxes proportionally so the encoder does not
    waste bytes preserving mosaic, ringing, or snow.
    """
    deficit = max(0.0, 85.0 - float(health_score))
    calibrated = float(base_vmaf) - 0.16 * deficit
    floor = max(80.0, float(base_vmaf) - 7.5)
    return round(max(floor, min(float(base_vmaf), calibrated)), 2)
