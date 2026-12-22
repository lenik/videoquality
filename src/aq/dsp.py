# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pure-NumPy audio DSP primitives: channels, Welch PSD spectrum, bit depth, and content classifier."""

from __future__ import annotations

import math

import numpy as np

STANDARD_SAMPLE_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)

_EPS = 1e-10


def _to_dbfs(linear: float) -> float:
    return 20.0 * math.log10(max(linear, _EPS))


def analyze_channels(
    samples: np.ndarray,
) -> tuple[int, str, str | None, float, float, list[int]]:
    """Analyze channel activity and stereo/surround redundancy.

    Returns (effective_channels, channel_mode, channel_af, stereo_corr, side_mid_db, active_indices).
    """
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]
    n, ch = samples.shape
    if n == 0 or ch == 0:
        return (1, "silent", None, 1.0, -99.0, [])

    ch_rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2, axis=0))
    ch_rms_db = np.array([_to_dbfs(float(r)) for r in ch_rms], dtype=np.float64)
    max_db = float(np.max(ch_rms_db))

    if max_db < -68.0:
        return (1, "silent", None, 1.0, -99.0, [])

    active_indices = [
        i for i in range(ch)
        if ch_rms_db[i] >= -68.0 and ch_rms_db[i] >= max_db - 35.0
    ]
    if not active_indices:
        active_indices = [int(np.argmax(ch_rms_db))]

    if ch == 1:
        return (1, "mono", None, 1.0, -99.0, [0])

    def _pair_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        a64 = a.astype(np.float64)
        b64 = b.astype(np.float64)
        mid = 0.5 * (a64 + b64)
        side = 0.5 * (a64 - b64)
        rms_m = math.sqrt(float(np.mean(mid * mid)))
        rms_s = math.sqrt(float(np.mean(side * side)))
        sm_db = 20.0 * math.log10((rms_s + _EPS) / (rms_m + _EPS))
        a_c = a64 - float(np.mean(a64))
        b_c = b64 - float(np.mean(b64))
        denom = math.sqrt(float(np.sum(a_c * a_c)) * float(np.sum(b_c * b_c))) + _EPS
        corr = float(np.sum(a_c * b_c)) / denom
        corr = max(-1.0, min(1.0, corr))
        return (corr, sm_db)

    if ch == 2:
        if len(active_indices) == 1:
            idx = active_indices[0]
            return (1, "one_channel_silent", f"pan=mono|c0=c{idx}", 0.0, 0.0, active_indices)
        corr, sm_db = _pair_stats(samples[:, 0], samples[:, 1])
        level_diff = abs(float(ch_rms_db[0] - ch_rms_db[1]))
        if (corr >= 0.995 and sm_db < -28.0) or (corr >= 0.999 and level_diff < 1.5):
            return (1, "dual_mono", None, round(corr, 4), round(sm_db, 1), [0, 1])
        if corr >= 0.975 and sm_db < -20.0:
            return (2, "narrow_stereo", None, round(corr, 4), round(sm_db, 1), [0, 1])
        return (2, "true_stereo", None, round(corr, 4), round(sm_db, 1), [0, 1])

    # Multichannel (ch > 2)
    if len(active_indices) == 1:
        idx = active_indices[0]
        return (1, "fake_surround_mono", f"pan=mono|c0=c{idx}", 1.0, -99.0, active_indices)

    if len(active_indices) == 2:
        i0, i1 = active_indices[0], active_indices[1]
        corr, sm_db = _pair_stats(samples[:, i0], samples[:, i1])
        if corr >= 0.995 and sm_db < -28.0:
            return (1, "fake_surround_mono", f"pan=mono|c0=c{i0}", round(corr, 4), round(sm_db, 1), active_indices)
        af = None if (i0 == 0 and i1 == 1) else f"pan=stereo|c0=c{i0}|c1=c{i1}"
        return (2, "fake_surround_stereo", af, round(corr, 4), round(sm_db, 1), active_indices)

    base = samples[:, active_indices[0]]
    all_dup = True
    for idx in active_indices[1:]:
        corr, sm_db = _pair_stats(base, samples[:, idx])
        if not (corr >= 0.995 and sm_db < -28.0):
            all_dup = False
            break
    if all_dup:
        return (1, "fake_surround_mono", f"pan=mono|c0=c{active_indices[0]}", 1.0, -99.0, active_indices)

    corr_lr, sm_lr = _pair_stats(samples[:, 0], samples[:, 1])
    return (ch, "multichannel", None, round(corr_lr, 4), round(sm_lr, 1), active_indices)


def snap_sample_rate(effective_bandwidth_hz: int, source_sample_rate: int) -> int:
    """Choose the lowest standard sample rate that preserves effective_bandwidth_hz without upsampling."""
    if source_sample_rate <= 8000:
        return source_sample_rate

    cap_sr = min(source_sample_rate, 48000)
    if source_sample_rate == 44100:
        cap_sr = 44100

    needed_sr = effective_bandwidth_hz * 2.0 * 1.12
    for rate in STANDARD_SAMPLE_RATES:
        if rate > cap_sr:
            break
        if rate >= needed_sr:
            return rate
    return cap_sr


def analyze_spectrum(
    mono: np.ndarray,
    sample_rate: int,
) -> tuple[int, int, bool, float, float, float, float]:
    """Compute Welch PSD and return spectral bandwidth and content features.

    Returns (eff_bw_hz, eff_sr, brickwall_detected, centroid_hz, flatness, speech_ratio, hf_ratio).
    """
    nyquist = sample_rate / 2.0
    if mono.size < 512:
        return (int(nyquist), snap_sample_rate(int(nyquist), sample_rate), False, 0.0, 0.0, 0.0, 0.0)

    if sample_rate >= 88200:
        n_fft = 8192
    elif sample_rate <= 24000:
        n_fft = 2048
    else:
        n_fft = 4096
    n_fft = min(n_fft, 1 << int(math.floor(math.log2(max(256, mono.size)))))
    hop = max(128, n_fft // 2)

    n_frames = 1 + (mono.size - n_fft) // hop
    if n_frames <= 0:
        return (int(nyquist), snap_sample_rate(int(nyquist), sample_rate), False, 0.0, 0.0, 0.0, 0.0)

    stride_frames = max(1, n_frames // 240)
    window = np.hanning(n_fft).astype(np.float32)
    win_norm = float(np.sum(window * window)) + _EPS

    frame_starts = range(0, n_frames * hop, hop * stride_frames)
    frames = []
    frame_rms = []
    for s in frame_starts:
        if s + n_fft > mono.size:
            break
        seg = mono[s : s + n_fft]
        r = math.sqrt(float(np.mean(seg * seg)))
        frames.append(seg)
        frame_rms.append(r)

    if not frames:
        return (int(nyquist), snap_sample_rate(int(nyquist), sample_rate), False, 0.0, 0.0, 0.0, 0.0)

    rms_arr = np.array(frame_rms, dtype=np.float64)
    active_mask = rms_arr >= 10.0 ** (-62.0 / 20.0)
    if not np.any(active_mask):
        thresh = float(np.percentile(rms_arr, 75))
        active_mask = rms_arr >= max(thresh, _EPS)

    selected = np.stack([f for f, ok in zip(frames, active_mask) if ok], axis=0)
    if selected.size == 0:
        return (0, 8000, False, 0.0, 0.0, 0.0, 0.0)

    spec = np.fft.rfft(selected * window[np.newaxis, :], axis=1)
    psd = np.mean((spec.real * spec.real + spec.imag * spec.imag), axis=0) / win_norm
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    aud_mask = (freqs >= 50.0) & (freqs <= min(20000.0, nyquist))
    aud_psd = psd[aud_mask]
    aud_freqs = freqs[aud_mask]
    total_energy = float(np.sum(aud_psd)) + 1e-20

    centroid_hz = float(np.sum(aud_freqs * aud_psd) / total_energy)

    flat_mask = (freqs >= 100.0) & (freqs <= min(16000.0, nyquist))
    flat_psd = psd[flat_mask]
    if flat_psd.size > 0:
        geo_mean = math.exp(float(np.mean(np.log(flat_psd + 1e-20))))
        arith_mean = float(np.mean(flat_psd)) + 1e-20
        flatness = max(0.0, min(1.0, geo_mean / arith_mean))
    else:
        flatness = 0.0

    speech_mask = (freqs >= 250.0) & (freqs <= min(3500.0, nyquist))
    speech_ratio = float(np.sum(psd[speech_mask])) / total_energy

    hf_mask = (freqs >= 6000.0) & (freqs <= min(20000.0, nyquist))
    hf_ratio = float(np.sum(psd[hf_mask])) / total_energy if np.any(hf_mask) else 0.0

    band_width = 250.0 if sample_rate <= 48000 else 500.0
    n_bands = max(4, int(nyquist // band_width))
    band_centers = np.empty(n_bands, dtype=np.float64)
    band_db = np.empty(n_bands, dtype=np.float64)
    for b in range(n_bands):
        lo = b * band_width
        hi = min(nyquist, (b + 1) * band_width)
        m = (freqs >= lo) & (freqs < hi) if b < n_bands - 1 else (freqs >= lo) & (freqs <= hi)
        band_centers[b] = 0.5 * (lo + hi)
        val = float(np.mean(psd[m])) if np.any(m) else 1e-20
        band_db[b] = 10.0 * math.log10(max(val, 1e-20))

    core_mask = (band_centers >= 100.0) & (band_centers <= min(6000.0, nyquist * 0.85))
    if np.any(core_mask):
        ref_db = float(np.percentile(band_db[core_mask], 95))
    else:
        ref_db = float(np.max(band_db))

    top_k = max(2, n_bands // 10)
    upper_floor_db = float(np.median(band_db[-top_k:]))

    abs_thresh = ref_db - 48.0
    if upper_floor_db < ref_db - 42.0:
        eff_thresh = max(abs_thresh, upper_floor_db + 8.0)
    else:
        eff_thresh = abs_thresh

    eff_bw = int(band_width)
    cutoff_idx = 0
    for b in range(n_bands - 1, -1, -1):
        if band_db[b] >= eff_thresh:
            eff_bw = int(min(nyquist, (b + 1) * band_width))
            cutoff_idx = b
            break

    brickwall = False
    if eff_bw < nyquist * 0.88 and cutoff_idx + 2 < n_bands:
        below_db = float(np.mean(band_db[max(0, cutoff_idx - 2) : cutoff_idx + 1]))
        above_db = float(np.mean(band_db[min(n_bands - 1, cutoff_idx + 2) :]))
        if below_db - above_db >= 20.0:
            brickwall = True

    eff_sr = snap_sample_rate(eff_bw, sample_rate)
    return (
        eff_bw,
        eff_sr,
        brickwall,
        round(centroid_hz, 1),
        round(flatness, 4),
        round(speech_ratio, 4),
        round(hf_ratio, 4),
    )


def estimate_effective_bit_depth(samples: np.ndarray, nominal_bit_depth: int) -> int:
    """For lossless/PCM sources (>= 24-bit), check if samples are actually zero-padded 16-bit."""
    if nominal_bit_depth <= 0:
        return 0
    if nominal_bit_depth <= 16:
        return nominal_bit_depth
    flat = samples.ravel()
    if flat.size > 65536:
        flat = flat[:65536]
    scaled16 = flat.astype(np.float64) * 32768.0
    err16 = np.max(np.abs(scaled16 - np.round(scaled16))) if flat.size > 0 else 0.0
    if err16 < 1e-3:
        return 16
    return nominal_bit_depth


def classify_audio_content(
    *,
    rms_dbfs: float,
    peak_dbfs: float,
    crest_factor_db: float,
    dynamic_range_db: float,
    active_ratio: float,
    modulation_db: float,
    effective_bandwidth_hz: int,
    effective_channels: int,
    centroid_hz: float,
    flatness: float,
    speech_ratio: float,
    hf_ratio: float,
) -> str:
    """Classify audio into silence, speech, ambient, music, or complex_music."""
    if rms_dbfs < -65.0 and peak_dbfs < -55.0:
        return "silence"

    if (
        speech_ratio >= 0.70
        and hf_ratio < 0.08
        and (
            effective_bandwidth_hz <= 13500
            or active_ratio < 0.88
            or modulation_db >= 4.5
            or effective_channels == 1
        )
    ):
        return "speech"

    if (
        dynamic_range_db < 6.0
        and hf_ratio < 0.05
        and centroid_hz < 1200.0
        and modulation_db < 3.5
    ):
        return "ambient"

    if effective_bandwidth_hz >= 15000 and (
        hf_ratio >= 0.12 or (flatness >= 0.12 and crest_factor_db >= 10.0)
    ):
        return "complex_music"

    return "music"
