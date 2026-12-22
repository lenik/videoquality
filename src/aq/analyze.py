# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audio signal analysis: timeline PCM extraction, dynamics, health scoring, and result models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import subprocess
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from aq.dsp import (
    STANDARD_SAMPLE_RATES,
    _to_dbfs,
    analyze_channels,
    analyze_spectrum,
    classify_audio_content,
    estimate_effective_bit_depth,
    snap_sample_rate,
)
from aq.probe import AudioMediaInfo

if TYPE_CHECKING:
    from vq.progress import ProgressReporter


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

    if active_indices:
        mono = np.mean(all_pcm[:, active_indices], axis=1).astype(np.float32)
    else:
        mono = np.mean(all_pcm, axis=1).astype(np.float32)

    rms = math.sqrt(float(np.mean(mono.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(all_pcm))) if all_pcm.size > 0 else 0.0
    rms_dbfs = _to_dbfs(rms)
    peak_dbfs = _to_dbfs(peak)
    crest_factor_db = max(0.0, peak_dbfs - rms_dbfs)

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


__all__ = [
    "AudioAnalysisResult",
    "AudioHealth",
    "STANDARD_SAMPLE_RATES",
    "analyze_audio",
    "analyze_audio_pcm",
    "analyze_channels",
    "analyze_spectrum",
    "classify_audio_content",
    "estimate_effective_bit_depth",
    "extract_audio_samples",
    "snap_sample_rate",
]
