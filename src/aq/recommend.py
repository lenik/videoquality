# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audio encoding recommendation engine: 4-dimension decision matrix, VBR, and keep-vs-reencode."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import shlex
from typing import Any

from aq.analyze import AudioAnalysisResult
from aq.codecs import (
    AUDIO_CODEC_SPECS,
    AUDIO_IMBALANCE_MIN_BPS_MONO,
    AUDIO_IMBALANCE_MIN_BPS_STEREO,
    AUDIO_IMBALANCE_SHARE,
    AUDIO_QUALITY_TIERS,
    PERCEPTUAL_FLOOR_BPS,
    VIDEO_CONTAINER_EXTS,
    compute_target_bitrate,
    imbalance_sweet_spot_bps,
    is_source_codec_compatible,
    resolve_target_codec,
    select_mp3_vbr_quality,
    snap_rate_for_codec,
)
from aq.probe import AudioMediaInfo


@dataclass(frozen=True)
class AudioRecommendation:
    action: str               # "reencode" or "keep"
    quality_tier: str
    codec: str                # "opus", "aac", "mp3", "flac", "copy"
    encoder: str              # "libopus", "aac", "libmp3lame", "flac", "copy"
    sample_rate: int
    channels: int
    bitrate: int              # target bps (0 for flac / unknown copy / mp3 VBR)
    af: str | None
    application: str | None   # "voip" or "audio" for libopus
    estimated_bitrate: int    # bps
    estimated_size_bytes: int
    savings_percent: float
    reasons: list[str]
    ffmpeg_cmd: str
    vbr_quality: int | None = None  # libmp3lame -q:a 0..9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audio_encode_args(rec: AudioRecommendation) -> list[str]:
    """Return ffmpeg audio-only encoding flags for an AudioRecommendation."""
    if rec.action == "keep" or rec.encoder == "copy":
        return ["-c:a", "copy"]

    args: list[str] = []
    if rec.af:
        args.extend(["-af", rec.af])
    args.extend(["-c:a", rec.encoder])
    if rec.encoder == "libopus" and rec.application:
        args.extend(["-application", rec.application])
    if rec.encoder == "libmp3lame" and rec.vbr_quality is not None:
        args.extend(["-q:a", str(rec.vbr_quality)])
    elif rec.bitrate > 0 and rec.codec != "flac":
        args.extend(["-b:a", f"{rec.bitrate // 1000}k"])
    if rec.channels > 0:
        args.extend(["-ac", str(rec.channels)])
    if rec.sample_rate > 0:
        args.extend(["-ar", str(rec.sample_rate)])
    return args


def build_audio_ffmpeg_args(
    media: AudioMediaInfo,
    output_path: str,
    rec: AudioRecommendation,
) -> list[str]:
    """Build full ffmpeg command for standalone audioquality transcoding or video audio remuxing."""
    cmd = ["ffmpeg", "-hide_banner", "-y", "-i", media.path]
    out_ext = os.path.splitext(output_path)[1].lower()
    preserve_video = media.has_video and out_ext in VIDEO_CONTAINER_EXTS

    if preserve_video:
        cmd.extend(["-map", "0:v", "-c:v", "copy", "-map", f"0:{media.audio.index}"])
    else:
        cmd.extend(["-vn", "-map", f"0:{media.audio.index}"])

    cmd.extend(audio_encode_args(rec))

    if out_ext in (".mp4", ".m4a"):
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(output_path)
    return cmd


def recommend_audio_encoding(
    media: AudioMediaInfo,
    analysis: AudioAnalysisResult,
    *,
    quality_tier: str = "balanced",
    codec: str = "auto",
    output_path: str | None = None,
    video_codec: str | None = None,
    video_bitrate_bps: int | None = None,
    video_content_type: str | None = None,
    keep_surround: bool = False,
) -> AudioRecommendation:
    """Determine optimal non-wasteful audio codec, sample rate, channels, and bitrate.

    Follows the 4-dimension decision matrix:
      1. Codec compatibility (MP4/MOV require AAC/MP3; incompatible tracks must transcode)
      2. Channel reduction (fake stereo/surround + default 5.1/7.1 -> 2ch unless keep_surround)
      3. Perceptual transparency floor (balanced/high copy already-transparent lossy streams)
      4. Audio/video bitrate share imbalance (>140k and >20% of output -> compress to sweet spot)
    """
    if quality_tier not in AUDIO_QUALITY_TIERS:
        raise ValueError(f"Unsupported quality tier: {quality_tier}")

    track = media.audio
    target_codec = resolve_target_codec(codec, output_path=output_path, video_codec=video_codec)
    spec = AUDIO_CODEC_SPECS[target_codec]
    encoder = str(spec["encoder"])

    # Cross-modal video SI/TI synergy: static/screencast video with speech-dominant audio
    effective_content = analysis.content_type
    video_speech_hint = False
    if (
        video_content_type in ("static", "screencast")
        and effective_content == "music"
        and analysis.hf_energy_ratio < 0.08
        and analysis.speech_band_ratio >= 0.55
    ):
        effective_content = "speech"
        video_speech_hint = True

    # Rule 2: Target channels (fake stereo/surround + surround downmix unless --keep-surround)
    target_ch = analysis.effective_channels
    af = analysis.channel_af
    surround_downmixed = False
    if target_ch > 2 and not keep_surround:
        target_ch = 2
        af = None
        surround_downmixed = True
    elif effective_content == "speech" and analysis.channel_mode == "narrow_stereo":
        target_ch = 1
        af = None

    target_sr = snap_rate_for_codec(analysis.effective_sample_rate, track.sample_rate, target_codec)

    application: str | None = None
    if target_codec == "opus":
        application = "voip" if effective_content in ("speech", "silence") else "audio"

    # Rule 4: Check audio/video bitrate share imbalance
    ratio_imbalanced = False
    audio_share = 0.0
    if video_bitrate_bps is not None and video_bitrate_bps > 0 and track.bitrate > 0:
        audio_share = track.bitrate / float(video_bitrate_bps + track.bitrate)
        imbalance_thresh = (
            AUDIO_IMBALANCE_MIN_BPS_MONO if track.channels <= 1 else AUDIO_IMBALANCE_MIN_BPS_STEREO
        )
        if track.bitrate > imbalance_thresh and audio_share > AUDIO_IMBALANCE_SHARE:
            ratio_imbalanced = True

    est_bps = compute_target_bitrate(
        target_codec,
        quality_tier,
        effective_content,
        target_ch,
        analysis.effective_bandwidth_hz,
        target_sr,
        analysis.effective_bit_depth,
    )

    if ratio_imbalanced and not spec["lossless"]:
        sweet_cap = imbalance_sweet_spot_bps(target_codec, effective_content, target_ch)
        if est_bps > sweet_cap:
            est_bps = sweet_cap

    vbr_quality: int | None = None
    if target_codec == "mp3":
        vbr_quality = select_mp3_vbr_quality(
            quality_tier, effective_content, ratio_imbalanced=ratio_imbalanced
        )
        target_bps = 0
    elif spec["lossless"]:
        target_bps = 0
    else:
        target_bps = est_bps

    if not track.is_lossless and not spec["lossless"] and track.bitrate > 0 and est_bps > track.bitrate:
        clamped = max(int(spec["min_kbps"]) * 1000, (track.bitrate // 8000) * 8000)
        est_bps = clamped
        if target_codec != "mp3":
            target_bps = clamped

    dur = track.duration or media.duration
    if media.has_video:
        src_audio_bytes = int((track.bitrate * dur) / 8.0) if (track.bitrate > 0 and dur > 0) else 0
    else:
        src_audio_bytes = media.size_bytes

    est_bytes = int((est_bps * dur) / 8.0) if dur > 0 else src_audio_bytes
    if src_audio_bytes > 0:
        savings_pct = ((src_audio_bytes - est_bytes) / float(src_audio_bytes)) * 100.0
    elif track.bitrate > 0:
        savings_pct = ((track.bitrate - est_bps) / float(track.bitrate)) * 100.0
    else:
        savings_pct = 0.0

    reasons: list[str] = []
    structural_change = False
    compatible = is_source_codec_compatible(
        track.codec, target_codec, output_path=output_path, video_codec=video_codec
    )

    if surround_downmixed:
        structural_change = True
        reasons.append(
            f"Downmix surround {track.channels}ch -> 2ch stereo for universal playback "
            "(pass --keep-surround to retain)"
        )
    elif target_ch < track.channels:
        structural_change = True
        reasons.append(
            f"Reduce channels: {track.channels}ch -> {target_ch}ch ({analysis.channel_mode})"
        )

    if video_speech_hint:
        reasons.append(
            f"Video content ({video_content_type}) with speech-dominant spectrum -> speech audio profile"
        )

    if target_sr < track.sample_rate:
        if track.is_lossless or track.codec.lower() != "opus":
            if track.is_lossless or savings_pct >= 15.0:
                structural_change = True
        reasons.append(
            f"Downsample: {track.sample_rate} Hz -> {target_sr} Hz "
            f"(effective bandwidth ~{analysis.effective_bandwidth_hz} Hz)"
        )

    if effective_content == "silence":
        reasons.append("Audio track is silent; using minimal bitrate")

    if track.is_lossless and not spec["lossless"]:
        structural_change = True
        desc = f"VBR q={vbr_quality}" if vbr_quality is not None else f"{est_bps // 1000} kbps"
        reasons.append(f"Compress lossless {track.codec} to {target_codec} ({desc})")
        if analysis.health.brickwall_detected and analysis.effective_bandwidth_hz < 18500:
            reasons.append(
                f"Detected ~{analysis.effective_bandwidth_hz} Hz brickwall cutoff in lossless source "
                "(likely transcoded from lossy)"
            )

    if not compatible:
        structural_change = True
        reasons.append(f"Transcode {track.codec} -> {target_codec} for target format compatibility")

    if ratio_imbalanced and est_bps < track.bitrate:
        reasons.append(
            f"Audio share is {audio_share * 100.0:.0f}% of estimated output (>20%) with "
            f"{track.bitrate // 1000} kbps source; compressing to ~{est_bps // 1000} kbps"
        )

    # Rule 3: Perceptual transparency floor (balanced/high tiers copy already-transparent compatible audio)
    src_floor_map = PERCEPTUAL_FLOOR_BPS.get(track.codec.lower())
    perceptual_floor = src_floor_map.get(track.channels) if src_floor_map else None
    at_perceptual_floor = (
        quality_tier in ("balanced", "high")
        and compatible
        and not track.is_lossless
        and perceptual_floor is not None
        and 0 < track.bitrate <= perceptual_floor
        and target_ch == track.channels
        and not ratio_imbalanced
        and effective_content != "silence"
    )

    if savings_pct >= 15.0 and not at_perceptual_floor:
        reasons.append(f"Estimated audio size reduction: {savings_pct:.1f}%")

    explicit_codec_change = codec != "auto" and track.codec.lower() != target_codec
    if not compatible or explicit_codec_change:
        action = "reencode"
    elif track.is_lossless and not spec["lossless"]:
        action = "reencode"
    elif ratio_imbalanced and est_bps < track.bitrate:
        action = "reencode"
    elif at_perceptual_floor:
        action = "keep"
        reasons.append(
            f"Source {track.codec} ({track.channels}ch, {track.bitrate // 1000} kbps) is at/below "
            "perceptual transparency floor; copying directly to avoid generation loss"
        )
    elif savings_pct < 0.0 and not structural_change:
        action = "keep"
        reasons.append(
            "Re-encoding at target quality would increase size; keeping source stream"
        )
    elif not structural_change and savings_pct < 15.0:
        action = "keep"
        reasons.append(
            "Source audio is already efficiently encoded; re-encoding saves <15% and risks generation loss"
        )
    else:
        action = "reencode"

    if action == "keep":
        final_codec = "copy"
        final_encoder = "copy"
        final_sr = track.sample_rate
        final_ch = track.channels
        final_bps = track.bitrate
        final_est_bps = track.bitrate or est_bps
        final_est_bytes = src_audio_bytes
        final_savings = 0.0
        final_af = None
        final_app = None
        final_vbr_q = None
    else:
        final_codec = target_codec
        final_encoder = encoder
        final_sr = target_sr
        final_ch = target_ch
        final_bps = target_bps
        final_est_bps = est_bps
        final_est_bytes = est_bytes
        final_savings = round(savings_pct, 1)
        final_af = af
        final_app = application
        final_vbr_q = vbr_quality

    if output_path is None:
        stem, ext = os.path.splitext(media.path)
        if media.has_video and video_codec is None:
            out_ext = str(spec["default_ext"])
            output_path = f"{stem}.audio{out_ext}"
        else:
            out_ext = ext if action == "keep" and ext else str(spec["default_ext"])
            output_path = f"{stem}.optimized{out_ext}"

    preview = AudioRecommendation(
        action=action,
        quality_tier=quality_tier,
        codec=final_codec,
        encoder=final_encoder,
        sample_rate=final_sr,
        channels=final_ch,
        bitrate=final_bps,
        af=final_af,
        application=final_app,
        estimated_bitrate=final_est_bps,
        estimated_size_bytes=final_est_bytes,
        savings_percent=final_savings,
        reasons=reasons,
        ffmpeg_cmd="",
        vbr_quality=final_vbr_q,
    )
    ff_args = build_audio_ffmpeg_args(media, output_path, preview)
    return AudioRecommendation(
        action=preview.action,
        quality_tier=preview.quality_tier,
        codec=preview.codec,
        encoder=preview.encoder,
        sample_rate=preview.sample_rate,
        channels=preview.channels,
        bitrate=preview.bitrate,
        af=preview.af,
        application=preview.application,
        estimated_bitrate=preview.estimated_bitrate,
        estimated_size_bytes=preview.estimated_size_bytes,
        savings_percent=preview.savings_percent,
        reasons=preview.reasons,
        ffmpeg_cmd=shlex.join(ff_args),
        vbr_quality=preview.vbr_quality,
    )


__all__ = [
    "AUDIO_CODEC_SPECS",
    "AUDIO_QUALITY_TIERS",
    "AudioRecommendation",
    "PERCEPTUAL_FLOOR_BPS",
    "VIDEO_CONTAINER_EXTS",
    "audio_encode_args",
    "build_audio_ffmpeg_args",
    "recommend_audio_encoding",
]
