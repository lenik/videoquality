# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audio signal analysis: spectral bandwidth, true channels, dynamics, content type, and health."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import subprocess
import time
from typing import Any

import numpy as np

from aq.probe import AudioMediaInfo
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vq.progress import ProgressReporter

STANDARD_SAMPLE_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)

_EPS = 1e-10


def _to_dbfs(linear: float) -> float:
    return 20.0 * math.log10(max(linear, _EPS))


@dataclass(frozen=True)
class AudioHealth:
    health_score: float       # 0..100 overall health
    signal_health: float      # 0..100 signal quality (clipping, dc offset, noise)
    fake_capacity: float      # 0..100 wasted sample rate / fake stereo / lossless-of-lossy
    clipping_ratio: float     # fraction of samples clipped (|x| >= 0.999)
    dc_offset: float          # max channel DC offset
    noise_floor_dbfs: float   # 10th percentile frame RMS
    brickwall_detected: bool  # sharp low-pass cutoff (e.g., MP3 transcode in FLAC/WAV)
    issues: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AudioAnalysisResult:
    source_sample_rate: int
    effective_bandwidth_hz: int
    effective_sample_rate: int
    source_channels: int
    effective_channels: int
    channel_mode: str           # mono, true_stereo, narrow_stereo, dual_mono, one_channel_silent, multichannel, fake_surround_stereo, fake_surround_mono, silent
    channel_af: str | None      # optional ffmpeg -af filter (e.g., pan=mono|c0=c0)
    stereo_correlation: float   # -1..1 (1.0 for mono/dual_mono)
    side_mid_db: float          # side/mid ratio in dB (very negative for mono/dual_mono)
    rms_dbfs: float
    peak_dbfs: float
    crest_factor_db: float
    dynamic_range_db: float
    active_ratio: float
    spectral_centroid_hz: float
    spectral_flatness: float
    speech_band_ratio: float
    hf_energy_ratio: float
    content_type: str           # silence, speech, ambient, music, complex_music
    effective_bit_depth: int    # measured for lossless/PCM; 0 for lossy
    health: AudioHealth
    windows_sampled: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["health"] = self.health.to_dict()
        return data


def extract_audio_samples(
    media: AudioMediaInfo,
    windows: list[tuple[float, float]],
    *,
    progress: ProgressReporter | None = None,
) -> list[np.ndarray]:
    """Decode sampled timeline windows to float32 PCM arrays shaped (N, channels)."""
    track = media.audio
    ch = max(1, track.channels)
    sr = max(8000, track.sample_rate)
    chunks: list[np.ndarray] = []

    for start, length in windows:
        cmd = [
            "ffmpeg",
            "-v", "error",
            "-ss", f"{start:.3f}",
            "-t", f"{length:.3f}",
            "-i", media.path,
            "-map", f"0:{track.index}",
            "-vn", "-sn", "-dn",
            "-f", "f32le",
            "-ac", str(ch),
            "-ar", str(sr),
            "pipe:1",
        ]
        if progress:
            progress.cmd(cmd)
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            continue
        raw = proc.stdout
        frame_bytes = ch * 4
        n_frames = len(raw) // frame_bytes
        if n_frames <= 0:
            continue
        arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype="<f4").reshape(n_frames, ch)
        chunks.append(arr.copy())

    return chunks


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

    # Check if all active channels are identical copies of the first active channel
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

    # Human hearing ceiling is ~20 kHz; 48 kHz (24 kHz Nyquist) is transparent for lossy/general audio.
    cap_sr = min(source_sample_rate, 48000)
    if source_sample_rate == 44100:
        cap_sr = 44100

    # Require ~12% transition-band margin above effective bandwidth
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

    # Cap total FFT frames for speed on long clips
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
        # All quiet: take loudest 25% of frames
        thresh = float(np.percentile(rms_arr, 75))
        active_mask = rms_arr >= max(thresh, _EPS)

    selected = np.stack([f for f, ok in zip(frames, active_mask) if ok], axis=0)
    if selected.size == 0:
        return (0, 8000, False, 0.0, 0.0, 0.0, 0.0)

    spec = np.fft.rfft(selected * window[np.newaxis, :], axis=1)
    psd = np.mean((spec.real * spec.real + spec.imag * spec.imag), axis=0) / win_norm
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    # Spectral summary features in audible range (50 Hz .. min(20kHz, nyquist))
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

    # Band-wise roll-off detection (250 Hz bands)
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

    # Reference level in core band (100 Hz .. min(6000 Hz, 0.8*nyquist))
    core_mask = (band_centers >= 100.0) & (band_centers <= min(6000.0, nyquist * 0.85))
    if np.any(core_mask):
        ref_db = float(np.percentile(band_db[core_mask], 95))
    else:
        ref_db = float(np.max(band_db))

    # Estimate upper-frequency noise floor from top 10% of bands
    top_k = max(2, n_bands // 10)
    upper_floor_db = float(np.median(band_db[-top_k:]))

    # Threshold: meaningful signal must be within 48 dB of core reference,
    # AND if there is a quiet upper noise floor, at least 8 dB above that floor.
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

    # Detect sharp brickwall low-pass cutoff (typical of MP3 16kHz / upsampled files)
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
    # Test if float32 values match exact 16-bit quantization grid (x * 32768 is integer)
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


def analyze_audio_pcm(
    samples_list: list[np.ndarray],
    *,
    sample_rate: int,
    source_channels: int,
    nominal_bit_depth: int = 0,
    is_lossless: bool = False,
) -> AudioAnalysisResult:
    """Analyze decoded float32 PCM chunks and return AudioAnalysisResult."""
    if not samples_list:
        empty_health = AudioHealth(
            health_score=0.0,
            signal_health=0.0,
            fake_capacity=0.0,
            clipping_ratio=0.0,
            dc_offset=0.0,
            noise_floor_dbfs=-99.0,
            brickwall_detected=False,
            issues=["decode_empty"],
        )
        return AudioAnalysisResult(
            source_sample_rate=sample_rate,
            effective_bandwidth_hz=0,
            effective_sample_rate=min(sample_rate, 48000),
            source_channels=source_channels,
            effective_channels=source_channels,
            channel_mode="silent",
            channel_af=None,
            stereo_correlation=1.0,
            side_mid_db=-99.0,
            rms_dbfs=-99.0,
            peak_dbfs=-99.0,
            crest_factor_db=0.0,
            dynamic_range_db=0.0,
            active_ratio=0.0,
            spectral_centroid_hz=0.0,
            spectral_flatness=0.0,
            speech_band_ratio=0.0,
            hf_energy_ratio=0.0,
            content_type="silence",
            effective_bit_depth=nominal_bit_depth if is_lossless else 0,
            health=empty_health,
            windows_sampled=0,
        )

    all_pcm = np.concatenate(samples_list, axis=0)
    eff_ch, ch_mode, ch_af, stereo_corr, side_mid_db, active_indices = analyze_channels(all_pcm)

    # Mix active channels to mono for dynamics and spectral analysis
    if active_indices:
        mono = np.mean(all_pcm[:, active_indices], axis=1).astype(np.float32)
    else:
        mono = np.mean(all_pcm, axis=1).astype(np.float32)

    rms = math.sqrt(float(np.mean(mono.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(all_pcm))) if all_pcm.size > 0 else 0.0
    rms_dbfs = _to_dbfs(rms)
    peak_dbfs = _to_dbfs(peak)
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs)

    # 50 ms frame RMS for dynamics, active ratio, noise floor, and modulation
    frame_len = max(64, int(round(sample_rate * 0.05)))
    n_dyn_frames = mono.size // frame_len
    if n_dyn_frames >= 2:
        framed = mono[: n_dyn_frames * frame_len].reshape(n_dyn_frames, frame_len).astype(np.float64)
        f_rms = np.sqrt(np.mean(framed * framed, axis=1))
        f_db = np.array([_to_dbfs(float(x)) for x in f_rms], dtype=np.float64)
        noise_floor_dbfs = float(np.percentile(f_db, 10))
        active_frames = f_db[f_db > -55.0]
        active_ratio = float(active_frames.size) / float(n_dyn_frames)
        if active_frames.size >= 2:
            dynamic_range_db = float(np.percentile(active_frames, 95) - np.percentile(active_frames, 10))
            modulation_db = float(np.std(active_frames))
        else:
            dynamic_range_db = 0.0
            modulation_db = 0.0
    else:
        noise_floor_dbfs = rms_dbfs
        active_ratio = 1.0 if rms_dbfs > -55.0 else 0.0
        dynamic_range_db = 0.0
        modulation_db = 0.0

    # Spectral analysis
    eff_bw, eff_sr, brickwall, centroid_hz, flatness, speech_ratio, hf_ratio = analyze_spectrum(
        mono, sample_rate
    )

    content_type = classify_audio_content(
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        crest_factor_db=crest_factor_db,
        dynamic_range_db=dynamic_range_db,
        active_ratio=active_ratio,
        modulation_db=modulation_db,
        effective_bandwidth_hz=eff_bw,
        effective_channels=eff_ch,
        centroid_hz=centroid_hz,
        flatness=flatness,
        speech_ratio=speech_ratio,
        hf_ratio=hf_ratio,
    )

    eff_bits = estimate_effective_bit_depth(all_pcm, nominal_bit_depth) if is_lossless else 0

    # Health & defect scoring
    clipping_ratio = float(np.mean(np.abs(all_pcm) >= 0.999)) if all_pcm.size > 0 else 0.0
    dc_offset = float(np.max(np.abs(np.mean(all_pcm.astype(np.float64), axis=0)))) if all_pcm.size > 0 else 0.0

    issues: list[str] = []
    sig_penalty = 0.0
    if clipping_ratio > 0.001:
        issues.append("clipping")
        sig_penalty += min(35.0, clipping_ratio * 2500.0 + 5.0)
    if dc_offset > 0.015:
        issues.append("dc_offset")
        sig_penalty += min(15.0, dc_offset * 150.0)
    if content_type != "silence" and noise_floor_dbfs > -35.0 and dynamic_range_db < 8.0:
        issues.append("high_noise_floor")
        sig_penalty += 10.0

    signal_health = max(0.0, min(100.0, 100.0 - sig_penalty))

    fake_penalty = 0.0
    if sample_rate > eff_sr:
        sr_waste = (sample_rate - eff_sr) / float(sample_rate)
        fake_penalty += min(45.0, sr_waste * 70.0)
        issues.append("oversampled")
    if source_channels > eff_ch:
        ch_waste = (source_channels - eff_ch) / float(source_channels)
        fake_penalty += min(45.0, ch_waste * 65.0)
        if ch_mode in ("dual_mono", "one_channel_silent", "fake_surround_mono", "fake_surround_stereo"):
            issues.append(ch_mode)
    if is_lossless and brickwall and eff_bw < 18500:
        fake_penalty += 25.0
        issues.append("lossless_of_lossy")
    if is_lossless and nominal_bit_depth >= 24 and eff_bits == 16:
        fake_penalty += 15.0
        issues.append("padded_bit_depth")

    fake_capacity = max(0.0, min(100.0, fake_penalty))
    health_score = max(0.0, min(100.0, signal_health - fake_capacity * 0.5))

    health = AudioHealth(
        health_score=round(health_score, 1),
        signal_health=round(signal_health, 1),
        fake_capacity=round(fake_capacity, 1),
        clipping_ratio=round(clipping_ratio, 6),
        dc_offset=round(dc_offset, 5),
        noise_floor_dbfs=round(noise_floor_dbfs, 1),
        brickwall_detected=brickwall,
        issues=issues,
    )

    return AudioAnalysisResult(
        source_sample_rate=sample_rate,
        effective_bandwidth_hz=eff_bw,
        effective_sample_rate=eff_sr,
        source_channels=source_channels,
        effective_channels=eff_ch,
        channel_mode=ch_mode,
        channel_af=ch_af,
        stereo_correlation=stereo_corr,
        side_mid_db=side_mid_db,
        rms_dbfs=round(rms_dbfs, 1),
        peak_dbfs=round(peak_dbfs, 1),
        crest_factor_db=round(crest_factor_db, 1),
        dynamic_range_db=round(dynamic_range_db, 1),
        active_ratio=round(active_ratio, 3),
        spectral_centroid_hz=centroid_hz,
        spectral_flatness=flatness,
        speech_band_ratio=speech_ratio,
        hf_energy_ratio=hf_ratio,
        content_type=content_type,
        effective_bit_depth=eff_bits,
        health=health,
        windows_sampled=len(samples_list),
    )


def _select_audio_windows(
    duration: float,
    num_samples: int = 5,
    sample_duration: float = 4.0,
) -> list[tuple[float, float]]:
    num_samples = max(1, num_samples)
    sample_duration = max(0.5, sample_duration)
    if duration <= 0.0:
        return [(0.0, sample_duration)]
    if duration <= num_samples * sample_duration * 1.15:
        return [(0.0, min(duration, max(sample_duration * num_samples, 20.0)))]
    margin = duration * 0.05 if duration >= 30.0 else 0.0
    usable_start = margin
    usable_end = max(usable_start + sample_duration, duration - margin - sample_duration)
    if num_samples == 1:
        mid = (usable_start + usable_end) * 0.5
        return [(round(mid, 3), round(sample_duration, 3))]
    step = (usable_end - usable_start) / (num_samples - 1)
    return [
        (round(usable_start + idx * step, 3), round(sample_duration, 3))
        for idx in range(num_samples)
    ]


def analyze_audio(
    media: AudioMediaInfo,
    *,
    num_samples: int = 5,
    sample_duration: float = 4.0,
    progress: ProgressReporter | None = None,
) -> AudioAnalysisResult:
    """Sample timeline windows from an audio or video file and analyze actual audio quality."""
    t0 = time.perf_counter()
    dur = media.audio.duration or media.duration
    windows = _select_audio_windows(dur, num_samples=num_samples, sample_duration=sample_duration)

    if progress:
        progress.info(
            f"Analyzing audio ({media.audio.codec}, {media.audio.channels}ch, "
            f"{media.audio.sample_rate} Hz, {len(windows)} window(s))..."
        )

    chunks = extract_audio_samples(media, windows, progress=progress)
    res = analyze_audio_pcm(
        chunks,
        sample_rate=media.audio.sample_rate,
        source_channels=media.audio.channels,
        nominal_bit_depth=media.audio.bit_depth,
        is_lossless=media.audio.is_lossless,
    )
    if progress:
        progress.info(
            f"Audio analysis complete: {res.content_type}, bw ~{res.effective_bandwidth_hz} Hz "
            f"-> {res.effective_sample_rate} Hz, {res.source_channels}ch -> {res.effective_channels}ch "
            f"({res.channel_mode}) ({time.perf_counter() - t0:.1f}s)"
        )
    return res
