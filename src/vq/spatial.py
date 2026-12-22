# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Spatial quality measurements: Lanczos-2 resampling, block SSIM, 2D FFT, and resolution selection."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

STANDARD_HEIGHTS = (2160, 1440, 1080, 720, 540, 480, 360, 240)


def _even(value: int, minimum: int = 2) -> int:
    v = max(minimum, int(round(value)))
    return v - (v % 2)


def compute_ssim_stats(img1: np.ndarray, img2: np.ndarray, win_size: int = 8) -> tuple[float, float]:
    """Fast vectorized block SSIM returning (mean_ssim, p10_ssim) for 2D luma images."""
    a = np.asarray(img1, dtype=np.float32)
    b = np.asarray(img2, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"SSIM shape mismatch: {a.shape} vs {b.shape}")
    h, w = a.shape
    if h < win_size or w < win_size:
        win_size = max(1, min(h, w))
    if win_size <= 1:
        mse = float(np.mean((a - b) ** 2))
        val = 1.0 if mse == 0.0 else float(1.0 / (1.0 + mse / 65025.0))
        return (val, val)

    bh = h // win_size
    bw = w // win_size
    a_blk = a[: bh * win_size, : bw * win_size].reshape(bh, win_size, bw, win_size)
    b_blk = b[: bh * win_size, : bw * win_size].reshape(bh, win_size, bw, win_size)

    mu1 = a_blk.mean(axis=(1, 3), dtype=np.float64)
    mu2 = b_blk.mean(axis=(1, 3), dtype=np.float64)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum((a_blk * a_blk).mean(axis=(1, 3), dtype=np.float64) - mu1_sq, 0.0)
    sigma2_sq = np.maximum((b_blk * b_blk).mean(axis=(1, 3), dtype=np.float64) - mu2_sq, 0.0)
    sigma12 = (a_blk * b_blk).mean(axis=(1, 3), dtype=np.float64) - mu1_mu2

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)
    return (float(np.mean(ssim_map)), float(np.percentile(ssim_map, 10)))


def compute_ssim(img1: np.ndarray, img2: np.ndarray, win_size: int = 8) -> float:
    """Fast vectorized block SSIM for 2D luma images in [0, 255]."""
    return compute_ssim_stats(img1, img2, win_size=win_size)[0]


@lru_cache(maxsize=64)
def _lanczos_taps(src_len: int, dst_len: int, a: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Build sparse 1D Lanczos-a tap indices and normalized weights of shape (dst_len, taps)."""
    scale = src_len / float(dst_len)
    filter_scale = max(1.0, scale)
    radius = a * filter_scale

    dst_coords = (np.arange(dst_len, dtype=np.float32) + 0.5) * scale - 0.5
    centers = np.floor(dst_coords).astype(np.int32)
    half_taps = int(math.ceil(radius)) + 1
    offsets = np.arange(-half_taps, half_taps + 1, dtype=np.int32)

    idx = centers[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < src_len)
    idx_clipped = np.clip(idx, 0, src_len - 1)

    x = (dst_coords[:, None] - idx_clipped.astype(np.float32)) / float(filter_scale)
    in_support = valid & (np.abs(x) < a)
    weights = np.zeros_like(x, dtype=np.float32)
    xm = x[in_support]
    weights[in_support] = (np.sinc(xm) * np.sinc(xm / float(a))).astype(np.float32)

    row_sums = weights.sum(axis=1, keepdims=True)
    zero_rows = np.abs(row_sums[:, 0]) < 1e-12
    if np.any(zero_rows):
        weights[zero_rows, :] = 0.0
        weights[zero_rows, half_taps] = 1.0
        row_sums = weights.sum(axis=1, keepdims=True)
    weights /= row_sums
    return (idx_clipped, weights)


def resample_luma(img: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    """Fast sparse separable Lanczos-2 resample of a 2D float32 luma image."""
    src_h, src_w = img.shape
    if src_h == dst_h and src_w == dst_w:
        return img.copy()

    src = img.astype(np.float32, copy=False)
    if src_h != dst_h:
        idx_y, w_y = _lanczos_taps(src_h, dst_h)
        tmp = np.zeros((dst_h, src_w), dtype=np.float32)
        for k in range(idx_y.shape[1]):
            tmp += src[idx_y[:, k], :] * w_y[:, k : k + 1]
    else:
        tmp = src

    if src_w != dst_w:
        idx_x, w_x = _lanczos_taps(src_w, dst_w)
        out = np.zeros((dst_h, dst_w), dtype=np.float32)
        for k in range(idx_x.shape[1]):
            out += tmp[:, idx_x[:, k]] * w_x[None, :, k]
    else:
        out = tmp

    return np.clip(out, 0.0, 255.0)


def estimate_fft_effective_resolution(frames: list[np.ndarray]) -> tuple[int, int]:
    """Estimate effective (width, height) from 2D FFT spectral roll-off of luma frames."""
    if not frames:
        return (0, 0)
    h, w = frames[0].shape
    if h < 16 or w < 16:
        return (w, h)

    win_y = np.hanning(h).astype(np.float32)
    win_x = np.hanning(w).astype(np.float32)
    window = np.outer(win_y, win_x)

    power_acc = np.zeros((h, w // 2 + 1), dtype=np.float64)
    valid = 0
    for f in frames:
        if f.shape != (h, w):
            continue
        centered = f.astype(np.float32) - float(np.mean(f))
        if float(np.std(centered)) < 1.0:
            continue
        spec = np.fft.rfft2(centered * window)
        power_acc += (spec.real * spec.real + spec.imag * spec.imag)
        valid += 1

    if valid == 0:
        return (w, h)

    power = power_acc / float(valid)

    h_prof = power.sum(axis=0)
    half_h = h // 2
    v_prof = np.zeros(half_h + 1, dtype=np.float64)
    v_prof[0] = power[0].sum()
    for k in range(1, half_h):
        v_prof[k] = power[k].sum() + power[h - k].sum()
    if h % 2 == 0:
        v_prof[half_h] = power[half_h].sum()
    else:
        v_prof[half_h] = power[half_h].sum() + power[h - half_h].sum()

    def _cutoff_ratio(profile: np.ndarray) -> float:
        n = len(profile)
        if n < 8:
            return 1.0
        ac = profile[1:].copy()
        tail_start = max(1, int(len(ac) * 0.90))
        noise_floor = float(np.median(ac[tail_start:]))
        signal = np.maximum(ac - noise_floor * 1.25, 0.0)
        total = float(signal.sum())
        if total <= 1e-12:
            return 1.0
        cdf = np.cumsum(signal) / total
        idx = int(np.searchsorted(cdf, 0.992))
        ratio = (idx + 1) / float(len(ac))
        return float(np.clip(ratio, 0.15, 1.0))

    r_w = _cutoff_ratio(h_prof)
    r_h = _cutoff_ratio(v_prof)
    eff_w = _even(min(w, max(64, int(round(w * r_w)))))
    eff_h = _even(min(h, max(64, int(round(h * r_h)))))
    return (eff_w, eff_h)


def evaluate_roundtrip_ssim_detailed(
    frames: list[np.ndarray],
    active_w: int,
    active_h: int,
) -> tuple[dict[int, float], dict[int, float]]:
    """Measure downscale->upscale round-trip (mean SSIM, p10 worst-region SSIM) per height."""
    mean_res: dict[int, float] = {active_h: 1.0}
    p10_res: dict[int, float] = {active_h: 1.0}
    if not frames:
        return (mean_res, p10_res)

    aspect = active_w / float(active_h)
    # Require meaningful downscale step (<= 88% of active_h) so minor crop remainders aren't scaled
    candidates = [h for h in STANDARD_HEIGHTS if h <= active_h * 0.88 and h >= 240]
    for cand_h in candidates:
        cand_w = _even(int(round(cand_h * aspect)))
        if cand_w < 64 or cand_w >= active_w:
            continue
        mean_scores = []
        p10_scores = []
        for frame in frames:
            down = resample_luma(frame, cand_h, cand_w)
            up = resample_luma(down, active_h, active_w)
            m_s, p10_s = compute_ssim_stats(frame, up)
            mean_scores.append(m_s)
            p10_scores.append(p10_s)
        if mean_scores:
            mean_res[cand_h] = round(float(np.mean(mean_scores)), 5)
            p10_res[cand_h] = round(float(np.mean(p10_scores)), 5)
    return (mean_res, p10_res)


def evaluate_roundtrip_ssim(
    frames: list[np.ndarray],
    active_w: int,
    active_h: int,
) -> dict[int, float]:
    """Measure downscale->upscale round-trip mean SSIM for standard heights below active_h."""
    return evaluate_roundtrip_ssim_detailed(frames, active_w, active_h)[0]


def pick_effective_resolution(
    active_w: int,
    active_h: int,
    fft_w: int,
    fft_h: int,
    roundtrip_ssim: dict[int, float],
    ssim_threshold: float = 0.988,
    roundtrip_p10_ssim: dict[int, float] | None = None,
    p10_threshold: float = 0.955,
) -> tuple[int, int]:
    """Choose the lowest standard resolution preserving both global and local detail."""
    aspect = active_w / float(active_h)
    passing: list[int] = []
    for h, score in roundtrip_ssim.items():
        if score < ssim_threshold:
            continue
        if roundtrip_p10_ssim is not None and h in roundtrip_p10_ssim:
            if roundtrip_p10_ssim[h] < p10_threshold:
                continue
        passing.append(h)

    if not passing:
        return (active_w, active_h)

    chosen_h = min(passing)
    if chosen_h < active_h and fft_h > chosen_h * 1.35:
        score = roundtrip_ssim.get(chosen_h, 0.0)
        if score < ssim_threshold + 0.005:
            higher = sorted(h for h in roundtrip_ssim if h > chosen_h)
            if higher:
                chosen_h = higher[0]

    if chosen_h >= active_h:
        return (active_w, active_h)
    chosen_w = _even(int(round(chosen_h * aspect)))
    return (min(active_w, chosen_w), chosen_h)
