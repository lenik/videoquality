# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Encoding recommendation engine: quality tiers, VBV, audio, keep-vs-reencode, and convex-hull."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import shlex
from typing import Any

from vq.analyze import AnalysisResult, CropBox, pick_effective_resolution
from aq.analyze import AudioAnalysisResult, analyze_audio
from aq.probe import probe_audio
from aq.recommend import AudioRecommendation, recommend_audio_encoding
from vq.health import calibrate_target_vmaf
from vq.hull import (
    CODEC_SPECS,
    _build_vf_chain,
    _codec_encode_args,
    build_ffmpeg_args,
    convex_hull_calibrate,
)
from vq.probe import MediaInfo
from vq.progress import ProgressReporter

QUALITY_TIERS: dict[str, dict[str, float | int]] = {
    "high": {
        "target_vmaf": 96.0,
        "res_ssim": 0.994,
        "p10_ssim": 0.975,
        "crf_delta": -3,
        "bpp_factor": 1.35,
    },
    "balanced": {
        "target_vmaf": 93.5,
        "res_ssim": 0.988,
        "p10_ssim": 0.955,
        "crf_delta": 0,
        "bpp_factor": 1.0,
    },
    "compact": {
        "target_vmaf": 89.0,
        "res_ssim": 0.978,
        "p10_ssim": 0.930,
        "crf_delta": 3,
        "bpp_factor": 0.72,
    },
}


@dataclass(frozen=True)
class Recommendation:
    action: str  # "reencode" or "keep"
    quality_tier: str
    base_vmaf: float
    target_vmaf: float
    source_health: float
    codec: str
    encoder: str
    preset: str
    crf: int
    pix_fmt: str
    crop: CropBox | None
    purify_vf: str | None
    width: int
    height: int
    fps: float | None  # None means preserve source fps
    maxrate: int | None
    bufsize: int | None
    audio_action: str  # "copy", "aac", "libopus", "libmp3lame", "flac", "none"
    audio_bitrate: int
    estimated_video_bitrate: int
    estimated_total_bitrate: int
    estimated_size_bytes: int
    savings_percent: float
    trial_calibrated: bool
    trial_score: float | None
    trial_metric: str | None  # "vmaf_neg" or "ssim_approx"
    reasons: list[str]
    ffmpeg_cmd: str
    audio_channels: int | None = None
    audio_sample_rate: int | None = None
    audio_af: str | None = None
    audio_application: str | None = None
    audio_vbr_quality: int | None = None
    audio_analysis: AudioAnalysisResult | None = None
    audio_recommendation: AudioRecommendation | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["crop"] = self.crop.to_dict() if self.crop else None
        data["audio_analysis"] = self.audio_analysis.to_dict() if self.audio_analysis else None
        data["audio_recommendation"] = (
            self.audio_recommendation.to_dict() if self.audio_recommendation else None
        )
        return data


def _heuristic_crf(codec: str, quality_tier: str, content_type: str) -> int:
    spec = CODEC_SPECS[codec]
    tier = QUALITY_TIERS[quality_tier]
    crf = int(spec["base_crf"]) + int(tier["crf_delta"])
    if content_type in ("static", "screencast"):
        crf += 2
    elif content_type == "high_motion":
        crf -= 1
    elif content_type == "grainy":
        crf -= 1
    return max(int(spec["min_crf"]), min(int(spec["max_crf"]), crf))


def _estimate_video_bitrate_heuristic(
    width: int,
    height: int,
    fps: float,
    codec: str,
    quality_tier: str,
    analysis: AnalysisResult,
) -> int:
    """Estimate target video bitrate (bps) from resolution, fps, codec, and SI/TI."""
    spec = CODEC_SPECS[codec]
    tier = QUALITY_TIERS[quality_tier]

    bppf = 0.075 * float(spec["efficiency"]) * float(tier["bpp_factor"])
    spatial_mult = 0.68 + min(analysis.si, 120.0) / 120.0 * 0.72
    motion_mult = 0.65 + min(analysis.ti, 30.0) / 30.0 * 0.85
    noise_mult = 1.0 + min(analysis.noise_level, 8.0) * 0.04

    if analysis.content_type == "static":
        motion_mult = 0.25
    elif analysis.content_type == "screencast":
        motion_mult = 0.45

    bps = width * height * fps * bppf * spatial_mult * motion_mult * noise_mult
    return max(64_000, int(round(bps)))


def _choose_audio(media: MediaInfo, codec: str) -> tuple[str, int]:
    if media.audio is None:
        return ("none", 0)
    a = media.audio
    efficient_codecs = {"aac", "opus", "mp3", "vorbis"}
    max_efficient = 96_000 if a.channels <= 1 else (192_000 if a.channels <= 2 else 384_000)

    if codec == "vp9":
        if a.codec in ("opus", "vorbis") and (a.bitrate <= max_efficient or a.bitrate == 0):
            return ("copy", a.bitrate or 128_000)
        target = 64_000 if a.channels <= 1 else (96_000 if a.channels <= 2 else 192_000)
        return ("libopus", target)

    if a.codec in efficient_codecs and 0 < a.bitrate <= max_efficient:
        return ("copy", a.bitrate)

    target = 64_000 if a.channels <= 1 else (128_000 if a.channels <= 2 else 256_000)
    return ("aac", target)


def _compute_vbv(est_video_bps: int, codec: str, enable_vbv: bool) -> tuple[int | None, int | None]:
    if not enable_vbv or not CODEC_SPECS[codec].get("supports_vbv"):
        return (None, None)
    raw_max = max(est_video_bps * 1.6, 300_000)
    maxrate = int(math.ceil(raw_max / 50_000.0) * 50_000)
    bufsize = maxrate * 2
    return (maxrate, bufsize)


def recommend_encoding(
    media: MediaInfo,
    analysis: AnalysisResult,
    *,
    quality_tier: str = "balanced",
    codec: str = "h265",
    preset: str | None = None,
    fast: bool = False,
    output_path: str | None = None,
    min_vmaf: float | None = None,
    vmaf_bin: str | None = None,
    enable_vbv: bool = True,
    enable_purify: bool = True,
    audio_codec: str = "auto",
    analyze_audio_track: bool = True,
    keep_surround: bool = False,
    progress: ProgressReporter | None = None,
) -> Recommendation:
    """Compute optimal non-wasteful encoding parameters using health-calibrated VMAF convex hull."""
    if quality_tier not in QUALITY_TIERS:
        raise ValueError(f"Unsupported quality tier: {quality_tier}")
    if codec not in CODEC_SPECS:
        raise ValueError(f"Unsupported codec: {codec}")

    tier = QUALITY_TIERS[quality_tier]
    spec = CODEC_SPECS[codec]
    encoder = str(spec["encoder"])
    chosen_preset = preset or str(spec["preset"])

    base_vmaf = float(tier["target_vmaf"])
    health_score = analysis.health.health_score if analysis.health else 100.0
    signal_health = analysis.health.signal_health if analysis.health else 100.0
    if min_vmaf is not None:
        target_vmaf = float(min_vmaf)
    else:
        # Relax target VMAF only for signal defects (classes 1/2/4), not structural waste
        # that is already stripped by cropping, deduplication, or downscaling.
        target_vmaf = calibrate_target_vmaf(base_vmaf, signal_health)

    purify_vf = analysis.health.purify_vf if (enable_purify and analysis.health) else None

    rec_w, rec_h = pick_effective_resolution(
        analysis.active_width,
        analysis.active_height,
        analysis.fft_width,
        analysis.fft_height,
        analysis.roundtrip_ssim,
        ssim_threshold=float(tier["res_ssim"]),
        roundtrip_p10_ssim=analysis.roundtrip_p10_ssim,
        p10_threshold=float(tier["p10_ssim"]),
    )

    target_fps: float | None = None
    if analysis.duplicate_ratio >= 0.30 and analysis.effective_fps < analysis.nominal_fps * 0.92:
        target_fps = analysis.effective_fps

    prefer_10bit = bool(analysis.health and analysis.health.prefer_10bit)
    if codec in ("h265", "av1") and (media.video.bit_depth >= 10 or media.video.is_hdr or prefer_10bit):
        pix_fmt = "yuv420p10le"
    else:
        pix_fmt = "yuv420p"

    crf = _heuristic_crf(codec, quality_tier, analysis.content_type)
    if signal_health < 75.0:
        crf = min(int(spec["max_crf"]), crf + 2)
    trial_calibrated = False
    trial_score: float | None = None
    trial_metric: str | None = None
    est_video_bps: int | None = None

    if not fast and media.duration >= 0.5:
        rec_w, rec_h, crf, trial_score, est_video_bps, trial_metric = convex_hull_calibrate(
            media,
            analysis,
            tier=tier,
            target_vmaf=target_vmaf,
            codec=codec,
            encoder=encoder,
            initial_crf=crf,
            purify_vf=purify_vf,
            target_fps=target_fps,
            pix_fmt=pix_fmt,
            vmaf_bin=vmaf_bin,
            progress=progress,
        )
        if trial_score is not None and est_video_bps is not None:
            trial_calibrated = True
            if codec in ("h265", "h264") and chosen_preset in ("medium", "slow", "slower", "veryslow"):
                est_video_bps = int(est_video_bps * 0.88)

    vf = _build_vf_chain(
        analysis.crop,
        analysis.active_width,
        analysis.active_height,
        rec_w,
        rec_h,
        target_fps,
        purify_vf=purify_vf,
    )

    eff_fps_num = target_fps if target_fps is not None else analysis.nominal_fps
    if est_video_bps is None:
        est_video_bps = _estimate_video_bitrate_heuristic(
            rec_w, rec_h, eff_fps_num, codec, quality_tier, analysis
        )

    maxrate, bufsize = _compute_vbv(est_video_bps, codec, enable_vbv)

    audio_channels: int | None = None
    audio_sample_rate: int | None = None
    audio_af: str | None = None
    audio_application: str | None = None
    audio_vbr_quality: int | None = None
    audio_analysis: AudioAnalysisResult | None = None
    audio_rec: AudioRecommendation | None = None

    if media.audio is None:
        audio_action, audio_bps = ("none", 0)
    elif audio_codec == "copy":
        audio_action, audio_bps = ("copy", media.audio.bitrate)
    elif analyze_audio_track and os.path.isfile(media.path):
        try:
            a_media = probe_audio(media.path, progress=progress)
            a_samples = max(2, min(5, analysis.samples_used))
            audio_analysis = analyze_audio(
                a_media,
                num_samples=a_samples,
                sample_duration=3.0,
                progress=progress,
            )
            audio_rec = recommend_audio_encoding(
                a_media,
                audio_analysis,
                quality_tier=quality_tier,
                codec=audio_codec,
                output_path=output_path,
                video_codec=codec,
                video_bitrate_bps=est_video_bps,
                video_content_type=analysis.content_type,
                keep_surround=keep_surround,
            )
            if audio_rec.action == "keep":
                audio_action = "copy"
                audio_bps = audio_rec.estimated_bitrate
            else:
                audio_action = audio_rec.encoder
                audio_bps = audio_rec.bitrate if audio_rec.bitrate > 0 else audio_rec.estimated_bitrate
                audio_channels = audio_rec.channels
                audio_sample_rate = audio_rec.sample_rate
                audio_af = audio_rec.af
                audio_application = audio_rec.application
                audio_vbr_quality = audio_rec.vbr_quality
        except Exception:
            audio_action, audio_bps = _choose_audio(media, codec)
    else:
        audio_action, audio_bps = _choose_audio(media, codec)

    est_total_bps = est_video_bps + audio_bps

    if media.duration > 0:
        est_size_bytes = int((est_total_bps * media.duration) / 8.0)
    else:
        est_size_bytes = media.size_bytes

    if media.size_bytes > 0:
        savings_pct = ((media.size_bytes - est_size_bytes) / float(media.size_bytes)) * 100.0
    else:
        savings_pct = 0.0

    reasons: list[str] = []
    structural_change = False

    if analysis.crop is not None:
        structural_change = True
        reasons.append(
            f"Crop black bars: {analysis.source_width}x{analysis.source_height} -> "
            f"{analysis.crop.width}x{analysis.crop.height}"
        )

    if purify_vf:
        reasons.append(f"Purify source defects (health {health_score:.0f}/100): {purify_vf}")

    if target_vmaf < base_vmaf - 0.1 and min_vmaf is None:
        reasons.append(
            f"Calibrate target VMAF {base_vmaf:.1f} -> {target_vmaf:.1f} (avoid spending bits on source artifacts)"
        )

    if prefer_10bit and pix_fmt == "yuv420p10le" and media.video.bit_depth < 10:
        reasons.append("Promote to 10-bit (yuv420p10le) to prevent banding and improve compression efficiency")

    if rec_w < analysis.active_width or rec_h < analysis.active_height:
        structural_change = True
        reasons.append(
            f"Downscale to effective detail: {analysis.active_width}x{analysis.active_height} -> "
            f"{rec_w}x{rec_h}"
        )

    if target_fps is not None:
        structural_change = True
        reasons.append(
            f"Reduce frame rate: {analysis.nominal_fps:.2f} -> {target_fps:.2f} fps "
            f"({analysis.duplicate_ratio * 100:.0f}% duplicate frames)"
        )

    if audio_rec is not None and audio_rec.action == "reencode":
        for a_reason in audio_rec.reasons:
            if not a_reason.startswith("Estimated audio size reduction"):
                reasons.append(f"Audio: {a_reason}")

    if savings_pct >= 10.0:
        reasons.append(f"Estimated size reduction: {savings_pct:.1f}%")

    if savings_pct < 0.0 and analysis.crop is None:
        action = "keep"
        reasons.append(
            "Re-encoding at target quality would increase file size; keeping source to avoid wasting bytes"
        )
    elif not structural_change and savings_pct < 10.0:
        action = "keep"
        reasons.append(
            "Source is already efficiently encoded; re-encoding saves <10% and risks generation loss"
        )
    else:
        action = "reencode"

    if output_path is None:
        stem, _ = os.path.splitext(media.path)
        output_path = f"{stem}.optimized{spec['default_ext']}"

    ff_args = build_ffmpeg_args(
        media.path,
        output_path,
        codec=codec,
        encoder=encoder,
        preset=chosen_preset,
        crf=crf,
        pix_fmt=pix_fmt,
        vf=vf,
        audio_action=audio_action,
        audio_bitrate=audio_bps,
        audio_channels=audio_channels,
        audio_sample_rate=audio_sample_rate,
        audio_af=audio_af,
        audio_application=audio_application,
        audio_vbr_quality=audio_vbr_quality,
        maxrate=maxrate,
        bufsize=bufsize,
    )

    return Recommendation(
        action=action,
        quality_tier=quality_tier,
        base_vmaf=base_vmaf,
        target_vmaf=target_vmaf,
        source_health=health_score,
        codec=codec,
        encoder=encoder,
        preset=chosen_preset,
        crf=crf,
        pix_fmt=pix_fmt,
        crop=analysis.crop,
        purify_vf=purify_vf,
        width=rec_w,
        height=rec_h,
        fps=target_fps,
        maxrate=maxrate,
        bufsize=bufsize,
        audio_action=audio_action,
        audio_bitrate=audio_bps,
        estimated_video_bitrate=est_video_bps,
        estimated_total_bitrate=est_total_bps,
        estimated_size_bytes=est_size_bytes,
        savings_percent=round(savings_pct, 1),
        trial_calibrated=trial_calibrated,
        trial_score=trial_score,
        trial_metric=trial_metric,
        reasons=reasons,
        ffmpeg_cmd=shlex.join(ff_args),
        audio_channels=audio_channels,
        audio_sample_rate=audio_sample_rate,
        audio_af=audio_af,
        audio_application=audio_application,
        audio_vbr_quality=audio_vbr_quality,
        audio_analysis=audio_analysis,
        audio_recommendation=audio_rec,
    )


__all__ = [
    "CODEC_SPECS",
    "QUALITY_TIERS",
    "Recommendation",
    "_build_vf_chain",
    "_codec_encode_args",
    "build_ffmpeg_args",
    "recommend_encoding",
]
