# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unified video + audio quality profile (.prof) save, load, and target adaptation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
import shlex
from typing import Any

from aq.analyze import AudioAnalysisResult, AudioHealth
from aq.probe import AudioMediaInfo
from aq.recommend import AUDIO_CODEC_SPECS, AudioRecommendation, build_audio_ffmpeg_args
from vq.analyze import AnalysisResult, CropBox
from vq.health import SourceHealth
from vq.hull import CODEC_SPECS, _build_vf_chain, build_ffmpeg_args
from vq.probe import MediaInfo
from vq.recommend import Recommendation

PROFILE_FORMAT = "videoquality-profile"
PROFILE_VERSION = 1


def default_profile_path(sample_path: str) -> str:
    """Return the default profile path (<sample>.prof) for a given sample media file."""
    return f"{sample_path}.prof"


def resolve_profile_arg(
    profile_arg: str | None,
    files: list[str],
) -> tuple[str | None, list[str]]:
    """Resolve -p/--profile [FILE] and handle greedy nargs='?' consumption of a single input FILE."""
    if profile_arg is None:
        return (None, files)

    resolved_files = list(files)
    if profile_arg != "" and not resolved_files and not profile_arg.lower().endswith(".prof"):
        # User ran e.g. `videoquality -p sample.mp4` where argparse consumed sample.mp4 as FILE.
        resolved_files = [profile_arg]
        return (default_profile_path(profile_arg), resolved_files)

    if profile_arg == "":
        if resolved_files:
            return (default_profile_path(resolved_files[0]), resolved_files)
        return ("", resolved_files)

    return (profile_arg, resolved_files)


@dataclass(frozen=True)
class QualityProfile:
    created_by: str  # "videoquality" or "audioquality"
    sample_path: str
    video_analysis: AnalysisResult | None = None
    video_recommendation: Recommendation | None = None
    audio_analysis: AudioAnalysisResult | None = None
    audio_recommendation: AudioRecommendation | None = None

    def to_dict(self) -> dict[str, Any]:
        video_block: dict[str, Any] | None = None
        if self.video_analysis is not None and self.video_recommendation is not None:
            rec_dict = self.video_recommendation.to_dict()
            # Top-level "audio" block stores audio analysis/recommendation cleanly without duplication.
            rec_dict["audio_analysis"] = None
            rec_dict["audio_recommendation"] = None
            video_block = {
                "analysis": self.video_analysis.to_dict(),
                "recommendation": rec_dict,
            }

        audio_block: dict[str, Any] | None = None
        if self.audio_analysis is not None and self.audio_recommendation is not None:
            audio_block = {
                "analysis": self.audio_analysis.to_dict(),
                "recommendation": self.audio_recommendation.to_dict(),
            }

        return {
            "format": PROFILE_FORMAT,
            "version": PROFILE_VERSION,
            "created_by": self.created_by,
            "sample_path": self.sample_path,
            "video": video_block,
            "audio": audio_block,
        }


def _crop_from_dict(data: dict[str, Any] | None) -> CropBox | None:
    if not data:
        return None
    return CropBox(
        width=int(data["width"]),
        height=int(data["height"]),
        x=int(data["x"]),
        y=int(data["y"]),
    )


def _source_health_from_dict(data: dict[str, Any] | None) -> SourceHealth | None:
    if not data:
        return None
    return SourceHealth(
        health_score=float(data["health_score"]),
        signal_health=float(data.get("signal_health", data["health_score"])),
        temporal_instability=float(data["temporal_instability"]),
        blockiness=float(data["blockiness"]),
        ringing=float(data["ringing"]),
        artifact_score=float(data.get("artifact_score", 0.0)),
        fake_capacity=float(data["fake_capacity"]),
        banding_score=float(data["banding_score"]),
        purify_filters=list(data.get("purify_filters", [])),
        prefer_10bit=bool(data.get("prefer_10bit", False)),
    )


def _int_key_map(raw: dict[str, Any] | None) -> dict[int, float]:
    if not raw:
        return {}
    return {int(k): float(v) for k, v in raw.items()}


def _video_analysis_from_dict(data: dict[str, Any]) -> AnalysisResult:
    return AnalysisResult(
        source_width=int(data["source_width"]),
        source_height=int(data["source_height"]),
        crop=_crop_from_dict(data.get("crop")),
        active_width=int(data["active_width"]),
        active_height=int(data["active_height"]),
        fft_width=int(data["fft_width"]),
        fft_height=int(data["fft_height"]),
        effective_width=int(data["effective_width"]),
        effective_height=int(data["effective_height"]),
        roundtrip_ssim=_int_key_map(data.get("roundtrip_ssim")),
        roundtrip_p10_ssim=_int_key_map(data.get("roundtrip_p10_ssim")),
        nominal_fps=float(data["nominal_fps"]),
        measured_unique_fps=float(data["measured_unique_fps"]),
        effective_fps=float(data["effective_fps"]),
        duplicate_ratio=float(data["duplicate_ratio"]),
        si=float(data["si"]),
        ti=float(data["ti"]),
        spatial_complexity=float(data.get("spatial_complexity", data["si"])),
        temporal_motion=float(data.get("temporal_motion", data["ti"])),
        noise_level=float(data["noise_level"]),
        content_type=str(data["content_type"]),
        samples_used=int(data["samples_used"]),
        health=_source_health_from_dict(data.get("health")),
    )


def _audio_health_from_dict(data: dict[str, Any]) -> AudioHealth:
    return AudioHealth(
        health_score=float(data["health_score"]),
        signal_health=float(data["signal_health"]),
        fake_capacity=float(data["fake_capacity"]),
        clipping_ratio=float(data["clipping_ratio"]),
        dc_offset=float(data["dc_offset"]),
        noise_floor_dbfs=float(data["noise_floor_dbfs"]),
        brickwall_detected=bool(data["brickwall_detected"]),
        issues=list(data.get("issues", [])),
    )


def _audio_analysis_from_dict(data: dict[str, Any]) -> AudioAnalysisResult:
    return AudioAnalysisResult(
        source_sample_rate=int(data["source_sample_rate"]),
        effective_bandwidth_hz=int(data["effective_bandwidth_hz"]),
        effective_sample_rate=int(data["effective_sample_rate"]),
        source_channels=int(data["source_channels"]),
        effective_channels=int(data["effective_channels"]),
        channel_mode=str(data["channel_mode"]),
        channel_af=data.get("channel_af"),
        stereo_correlation=float(data["stereo_correlation"]),
        side_mid_db=float(data["side_mid_db"]),
        rms_dbfs=float(data["rms_dbfs"]),
        peak_dbfs=float(data["peak_dbfs"]),
        crest_factor_db=float(data["crest_factor_db"]),
        dynamic_range_db=float(data["dynamic_range_db"]),
        active_ratio=float(data["active_ratio"]),
        spectral_centroid_hz=float(data["spectral_centroid_hz"]),
        spectral_flatness=float(data["spectral_flatness"]),
        speech_band_ratio=float(data["speech_band_ratio"]),
        hf_energy_ratio=float(data["hf_energy_ratio"]),
        content_type=str(data["content_type"]),
        effective_bit_depth=int(data["effective_bit_depth"]),
        health=_audio_health_from_dict(data["health"]),
        windows_sampled=int(data["windows_sampled"]),
    )


def _audio_recommendation_from_dict(data: dict[str, Any]) -> AudioRecommendation:
    return AudioRecommendation(
        action=str(data["action"]),
        quality_tier=str(data["quality_tier"]),
        codec=str(data["codec"]),
        encoder=str(data["encoder"]),
        sample_rate=int(data["sample_rate"]),
        channels=int(data["channels"]),
        bitrate=int(data["bitrate"]),
        af=data.get("af"),
        application=data.get("application"),
        estimated_bitrate=int(data["estimated_bitrate"]),
        estimated_size_bytes=int(data["estimated_size_bytes"]),
        savings_percent=float(data["savings_percent"]),
        reasons=list(data.get("reasons", [])),
        ffmpeg_cmd=str(data.get("ffmpeg_cmd", "")),
        vbr_quality=int(data["vbr_quality"]) if data.get("vbr_quality") is not None else None,
    )


def _video_recommendation_from_dict(
    data: dict[str, Any],
    *,
    audio_analysis: AudioAnalysisResult | None = None,
    audio_recommendation: AudioRecommendation | None = None,
) -> Recommendation:
    return Recommendation(
        action=str(data["action"]),
        quality_tier=str(data["quality_tier"]),
        base_vmaf=float(data["base_vmaf"]),
        target_vmaf=float(data["target_vmaf"]),
        source_health=float(data["source_health"]),
        codec=str(data["codec"]),
        encoder=str(data["encoder"]),
        preset=str(data["preset"]),
        crf=int(data["crf"]),
        pix_fmt=str(data["pix_fmt"]),
        crop=_crop_from_dict(data.get("crop")),
        purify_vf=data.get("purify_vf"),
        width=int(data["width"]),
        height=int(data["height"]),
        fps=float(data["fps"]) if data.get("fps") is not None else None,
        maxrate=int(data["maxrate"]) if data.get("maxrate") is not None else None,
        bufsize=int(data["bufsize"]) if data.get("bufsize") is not None else None,
        audio_action=str(data["audio_action"]),
        audio_bitrate=int(data["audio_bitrate"]),
        estimated_video_bitrate=int(data["estimated_video_bitrate"]),
        estimated_total_bitrate=int(data["estimated_total_bitrate"]),
        estimated_size_bytes=int(data["estimated_size_bytes"]),
        savings_percent=float(data["savings_percent"]),
        trial_calibrated=bool(data["trial_calibrated"]),
        trial_score=float(data["trial_score"]) if data.get("trial_score") is not None else None,
        trial_metric=data.get("trial_metric"),
        reasons=list(data.get("reasons", [])),
        ffmpeg_cmd=str(data.get("ffmpeg_cmd", "")),
        audio_channels=int(data["audio_channels"]) if data.get("audio_channels") is not None else None,
        audio_sample_rate=(
            int(data["audio_sample_rate"]) if data.get("audio_sample_rate") is not None else None
        ),
        audio_af=data.get("audio_af"),
        audio_application=data.get("audio_application"),
        audio_vbr_quality=(
            int(data["audio_vbr_quality"]) if data.get("audio_vbr_quality") is not None else None
        ),
        audio_analysis=audio_analysis,
        audio_recommendation=audio_recommendation,
    )


def save_profile(path: str, profile: QualityProfile) -> None:
    """Write a QualityProfile to a JSON .prof file."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(profile.to_dict(), fh, indent=2)
        fh.write("\n")


def load_profile(path: str) -> QualityProfile:
    """Load and validate a QualityProfile from a JSON .prof file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Profile file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, dict) or raw.get("format") != PROFILE_FORMAT:
        raise ValueError(f"Invalid profile format in {path}")

    audio_analysis: AudioAnalysisResult | None = None
    audio_rec: AudioRecommendation | None = None
    if isinstance(raw.get("audio"), dict):
        a_blk = raw["audio"]
        if a_blk.get("analysis") and a_blk.get("recommendation"):
            audio_analysis = _audio_analysis_from_dict(a_blk["analysis"])
            audio_rec = _audio_recommendation_from_dict(a_blk["recommendation"])

    video_analysis: AnalysisResult | None = None
    video_rec: Recommendation | None = None
    if isinstance(raw.get("video"), dict):
        v_blk = raw["video"]
        if v_blk.get("analysis") and v_blk.get("recommendation"):
            video_analysis = _video_analysis_from_dict(v_blk["analysis"])
            video_rec = _video_recommendation_from_dict(
                v_blk["recommendation"],
                audio_analysis=audio_analysis,
                audio_recommendation=audio_rec,
            )

    return QualityProfile(
        created_by=str(raw.get("created_by", "unknown")),
        sample_path=str(raw.get("sample_path", "")),
        video_analysis=video_analysis,
        video_recommendation=video_rec,
        audio_analysis=audio_analysis,
        audio_recommendation=audio_rec,
    )


def adapt_video_recommendation(
    media: MediaInfo,
    sample_analysis: AnalysisResult,
    sample_rec: Recommendation,
    *,
    output_path: str | None = None,
) -> Recommendation:
    """Adapt a loaded video Recommendation to a specific target media file and output path."""
    tv = media.video
    same_dims = tv.width == sample_analysis.source_width and tv.height == sample_analysis.source_height
    crop = sample_rec.crop if same_dims else None
    active_w = crop.width if crop else tv.width
    active_h = crop.height if crop else tv.height

    if same_dims:
        out_w, out_h = sample_rec.width, sample_rec.height
    elif active_h > sample_rec.height and active_h > 0:
        out_h = sample_rec.height
        out_w = max(2, int(round(active_w * (out_h / float(active_h)))))
        out_w -= out_w % 2
    else:
        out_w, out_h = active_w, active_h

    target_fps = sample_rec.fps if (sample_rec.fps is not None and tv.fps > sample_rec.fps * 1.05) else None
    audio_action = "none" if media.audio is None else sample_rec.audio_action
    audio_bps = 0 if media.audio is None else sample_rec.audio_bitrate
    est_total = sample_rec.estimated_video_bitrate + audio_bps
    est_size = int((est_total * media.duration) / 8.0) if media.duration > 0 else media.size_bytes
    savings = (
        ((media.size_bytes - est_size) / float(media.size_bytes)) * 100.0
        if media.size_bytes > 0
        else 0.0
    )

    if output_path is None:
        stem, _ = os.path.splitext(media.path)
        ext = str(CODEC_SPECS.get(sample_rec.codec, {}).get("default_ext", ".mp4"))
        output_path = f"{stem}.optimized{ext}"

    vf = _build_vf_chain(crop, active_w, active_h, out_w, out_h, target_fps, purify_vf=sample_rec.purify_vf)
    ff_args = build_ffmpeg_args(
        media.path,
        output_path,
        codec=sample_rec.codec,
        encoder=sample_rec.encoder,
        preset=sample_rec.preset,
        crf=sample_rec.crf,
        pix_fmt=sample_rec.pix_fmt,
        vf=vf,
        audio_action=audio_action,
        audio_bitrate=audio_bps,
        audio_channels=sample_rec.audio_channels,
        audio_sample_rate=sample_rec.audio_sample_rate,
        audio_af=sample_rec.audio_af,
        audio_application=sample_rec.audio_application,
        audio_vbr_quality=sample_rec.audio_vbr_quality,
        maxrate=sample_rec.maxrate,
        bufsize=sample_rec.bufsize,
    )
    return replace(
        sample_rec,
        crop=crop,
        width=out_w,
        height=out_h,
        fps=target_fps,
        audio_action=audio_action,
        audio_bitrate=audio_bps,
        estimated_total_bitrate=est_total,
        estimated_size_bytes=est_size,
        savings_percent=round(savings, 1),
        ffmpeg_cmd=shlex.join(ff_args),
    )


def adapt_audio_recommendation(
    media: AudioMediaInfo,
    sample_rec: AudioRecommendation,
    *,
    output_path: str | None = None,
) -> AudioRecommendation:
    """Adapt a loaded AudioRecommendation to a specific target audio/video file and output path."""
    rec = sample_rec
    if output_path is None:
        stem, ext = os.path.splitext(media.path)
        default_ext = str(AUDIO_CODEC_SPECS.get(rec.codec, {}).get("default_ext", ".opus"))
        if media.has_video:
            output_path = f"{stem}.audio{default_ext}"
        else:
            out_ext = ext if rec.action == "keep" and ext else default_ext
            output_path = f"{stem}.optimized{out_ext}"
    else:
        out_ext = os.path.splitext(output_path)[1].lower()
        ext_codec_map = {
            ".opus": "opus",
            ".mp3": "mp3",
            ".flac": "flac",
            ".m4a": "aac",
            ".aac": "aac",
            ".webm": "opus",
        }
        req_codec = ext_codec_map.get(out_ext)
        if req_codec and rec.codec != "copy" and rec.codec != req_codec:
            spec = AUDIO_CODEC_SPECS[req_codec]
            valid_rates = spec["valid_rates"]
            sr = next((r for r in valid_rates if r >= rec.sample_rate), valid_rates[-1])
            rec = replace(
                rec,
                codec=req_codec,
                encoder=str(spec["encoder"]),
                sample_rate=sr,
                application=("audio" if req_codec == "opus" else None),
            )

    dur = media.audio.duration or media.duration
    src_bytes = (
        int((media.audio.bitrate * dur) / 8.0)
        if media.has_video and media.audio.bitrate > 0 and dur > 0
        else media.size_bytes
    )
    est_bytes = int((rec.estimated_bitrate * dur) / 8.0) if dur > 0 else src_bytes
    savings = (
        ((src_bytes - est_bytes) / float(src_bytes)) * 100.0
        if src_bytes > 0
        else 0.0
    )
    ff_args = build_audio_ffmpeg_args(media, output_path, rec)
    return replace(
        rec,
        estimated_size_bytes=est_bytes,
        savings_percent=round(savings, 1),
        ffmpeg_cmd=shlex.join(ff_args),
    )
