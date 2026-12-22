# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audio encoding recommendation engine: codec, sample rate, channels, bitrate, and keep-vs-reencode."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import shlex
from typing import Any

from vq.audio_analyze import AudioAnalysisResult
from vq.audio_probe import AudioMediaInfo

AUDIO_QUALITY_TIERS = ("high", "balanced", "compact")

AUDIO_CODEC_SPECS: dict[str, dict[str, Any]] = {
    "opus": {
        "encoder": "libopus",
        "default_ext": ".opus",
        "valid_rates": (8000, 12000, 16000, 24000, 48000),
        "lossless": False,
        "min_kbps": 12,
        "max_kbps": 510,
    },
    "aac": {
        "encoder": "aac",
        "default_ext": ".m4a",
        "valid_rates": (8000, 16000, 22050, 24000, 32000, 44100, 48000),
        "lossless": False,
        "min_kbps": 24,
        "max_kbps": 512,
    },
    "mp3": {
        "encoder": "libmp3lame",
        "default_ext": ".mp3",
        "valid_rates": (8000, 16000, 22050, 24000, 32000, 44100, 48000),
        "lossless": False,
        "min_kbps": 32,
        "max_kbps": 320,
    },
    "flac": {
        "encoder": "flac",
        "default_ext": ".flac",
        "valid_rates": (8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000),
        "lossless": True,
        "min_kbps": 0,
        "max_kbps": 0,
    },
}

VIDEO_CONTAINER_EXTS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts"})

# Base stereo (2ch) bitrates in kbps (for speech we define 1ch directly in _BASE_SPEECH_1CH_KBPS)
_BASE_SPEECH_1CH_KBPS: dict[str, dict[str, int]] = {
    "opus": {"compact": 24, "balanced": 32, "high": 48},
    "aac":  {"compact": 32, "balanced": 48, "high": 64},
    "mp3":  {"compact": 48, "balanced": 64, "high": 96},
}

_BASE_STEREO_KBPS: dict[str, dict[str, dict[str, int]]] = {
    "opus": {
        "ambient":       {"compact": 48, "balanced": 64,  "high": 96},
        "music":         {"compact": 64, "balanced": 96,  "high": 128},
        "complex_music": {"compact": 80, "balanced": 128, "high": 160},
    },
    "aac": {
        "ambient":       {"compact": 64,  "balanced": 96,  "high": 128},
        "music":         {"compact": 96,  "balanced": 128, "high": 192},
        "complex_music": {"compact": 128, "balanced": 160, "high": 256},
    },
    "mp3": {
        "ambient":       {"compact": 96,  "balanced": 128, "high": 160},
        "music":         {"compact": 128, "balanced": 160, "high": 192},
        "complex_music": {"compact": 160, "balanced": 192, "high": 256},
    },
}


@dataclass(frozen=True)
class AudioRecommendation:
    action: str               # "reencode" or "keep"
    quality_tier: str
    codec: str                # "opus", "aac", "mp3", "flac", "copy"
    encoder: str              # "libopus", "aac", "libmp3lame", "flac", "copy"
    sample_rate: int
    channels: int
    bitrate: int              # target bps (0 for flac / unknown copy)
    af: str | None
    application: str | None   # "voip" or "audio" for libopus
    estimated_bitrate: int    # bps
    estimated_size_bytes: int
    savings_percent: float
    reasons: list[str]
    ffmpeg_cmd: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _snap_rate_for_codec(effective_sr: int, source_sr: int, codec: str) -> int:
    valid = AUDIO_CODEC_SPECS[codec]["valid_rates"]
    if codec == "opus":
        # libopus only accepts 8, 12, 16, 24, 48 kHz; never exceed 48 kHz
        for r in valid:
            if r >= effective_sr:
                return r
        return 48000

    cap = min(source_sr, valid[-1])
    for r in valid:
        if r > cap:
            break
        if r >= effective_sr:
            return r
    # Fallback to highest valid <= cap
    under = [r for r in valid if r <= cap]
    return under[-1] if under else valid[0]


def _resolve_target_codec(
    requested_codec: str,
    *,
    output_path: str | None = None,
    video_codec: str | None = None,
) -> str:
    if requested_codec != "auto":
        if requested_codec not in AUDIO_CODEC_SPECS:
            raise ValueError(f"Unsupported audio codec: {requested_codec}")
        return requested_codec

    if video_codec:
        if video_codec in ("vp9", "av1"):
            return "opus"
        return "aac"

    if output_path:
        ext = os.path.splitext(output_path)[1].lower()
        if ext in (".opus", ".ogg", ".oga", ".webm", ".mkv", ".mka"):
            return "opus"
        if ext in (".m4a", ".aac", ".mp4", ".mov"):
            return "aac"
        if ext == ".mp3":
            return "mp3"
        if ext == ".flac":
            return "flac"

    return "opus"


def _is_source_codec_compatible(
    source_codec: str,
    target_codec: str,
    *,
    output_path: str | None = None,
    video_codec: str | None = None,
) -> bool:
    sc = source_codec.lower()
    if video_codec == "vp9":
        return sc in ("opus", "vorbis")
    if video_codec in ("h264", "h265"):
        return sc in ("aac", "mp3", "opus")
    if video_codec == "av1":
        return sc in ("opus", "aac", "mp3", "vorbis", "flac")
    if output_path:
        ext = os.path.splitext(output_path)[1].lower()
        if ext in (".opus",):
            return sc == "opus"
        if ext in (".webm",):
            return sc in ("opus", "vorbis")
        if ext in (".m4a", ".mp4", ".mov"):
            return sc in ("aac", "mp3", "opus", "alac")
        if ext == ".mp3":
            return sc == "mp3"
        if ext == ".flac":
            return sc == "flac"
    return sc == target_codec or sc in ("opus", "aac", "mp3", "vorbis")


def _compute_target_bitrate(
    codec: str,
    quality_tier: str,
    content_type: str,
    channels: int,
    effective_bw_hz: int,
    sample_rate: int,
    effective_bit_depth: int,
) -> int:
    spec = AUDIO_CODEC_SPECS[codec]
    if spec["lossless"]:
        bits = effective_bit_depth if effective_bit_depth > 0 else 16
        ratio = 0.35 if content_type in ("silence", "speech") else 0.58
        return max(32_000, int(round(sample_rate * channels * bits * ratio)))

    if content_type == "silence":
        kbps = 16 if codec == "opus" else (24 if codec == "aac" else 32)
        return kbps * 1000

    if content_type == "speech":
        base_1ch = _BASE_SPEECH_1CH_KBPS[codec][quality_tier]
        if channels <= 1:
            ch_mult = 1.0
        elif channels == 2:
            ch_mult = 1.65
        else:
            ch_mult = 1.0 + 0.65 * (channels - 1)
        kbps = base_1ch * ch_mult
        # Bandwidth scaling for narrowband phone/voice recordings
        if effective_bw_hz <= 4500:
            kbps *= 0.70
        elif effective_bw_hz <= 8500:
            kbps *= 0.85
    else:
        ctype_key = content_type if content_type in _BASE_STEREO_KBPS[codec] else "music"
        base_2ch = _BASE_STEREO_KBPS[codec][ctype_key][quality_tier]
        if channels <= 1:
            ch_mult = 0.62
        elif channels == 2:
            ch_mult = 1.0
        elif channels <= 4:
            ch_mult = 1.6
        elif channels <= 6:
            ch_mult = 2.25
        else:
            ch_mult = 2.75
        kbps = base_2ch * ch_mult
        # Narrower effective bandwidth needs fewer bits
        if effective_bw_hz <= 8500:
            kbps *= 0.68
        elif effective_bw_hz <= 12500:
            kbps *= 0.82
        elif effective_bw_hz <= 15500:
            kbps *= 0.92

    # Round cleanly to 8 kbps steps (or 4 kbps below 48 kbps)
    step = 4 if kbps < 48 else 8
    kbps_int = int(round(kbps / step) * step)
    kbps_int = max(int(spec["min_kbps"]), min(int(spec["max_kbps"]), kbps_int))
    return kbps_int * 1000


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
    if rec.bitrate > 0 and rec.codec != "flac":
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
) -> AudioRecommendation:
    """Determine optimal non-wasteful audio codec, sample rate, channels, and bitrate."""
    if quality_tier not in AUDIO_QUALITY_TIERS:
        raise ValueError(f"Unsupported quality tier: {quality_tier}")

    track = media.audio
    target_codec = _resolve_target_codec(codec, output_path=output_path, video_codec=video_codec)
    spec = AUDIO_CODEC_SPECS[target_codec]
    encoder = str(spec["encoder"])

    # Determine target channels
    target_ch = analysis.effective_channels
    af = analysis.channel_af
    if analysis.content_type == "speech" and analysis.channel_mode == "narrow_stereo":
        target_ch = 1
        af = None

    # Determine target sample rate (valid for chosen codec)
    target_sr = _snap_rate_for_codec(analysis.effective_sample_rate, track.sample_rate, target_codec)

    # Opus application mode
    application: str | None = None
    if target_codec == "opus":
        application = "voip" if analysis.content_type in ("speech", "silence") else "audio"

    # Compute target / estimated bitrate
    est_bps = _compute_target_bitrate(
        target_codec,
        quality_tier,
        analysis.content_type,
        target_ch,
        analysis.effective_bandwidth_hz,
        target_sr,
        analysis.effective_bit_depth,
    )
    target_bps = 0 if spec["lossless"] else est_bps

    # Never exceed source lossy bitrate when re-encoding lossy -> lossy without structural upgrade
    if not track.is_lossless and not spec["lossless"] and track.bitrate > 0 and target_bps > track.bitrate:
        # Clamp to source bitrate rounded to 8k
        clamped = max(int(spec["min_kbps"]) * 1000, (track.bitrate // 8000) * 8000)
        target_bps = clamped
        est_bps = clamped

    dur = track.duration or media.duration
    if media.has_video:
        # Estimate audio-only stream bytes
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

    # Reasons and keep-vs-reencode decision
    reasons: list[str] = []
    structural_change = False
    compatible = _is_source_codec_compatible(
        track.codec, target_codec, output_path=output_path, video_codec=video_codec
    )

    if target_ch < track.channels:
        structural_change = True
        reasons.append(
            f"Reduce channels: {track.channels}ch -> {target_ch}ch ({analysis.channel_mode})"
        )

    if target_sr < track.sample_rate:
        # Opus containers always report 48 kHz; for already-lossy compatible streams,
        # downsampling alone only justifies re-encoding if it yields meaningful bitrate savings.
        if track.is_lossless or track.codec.lower() != "opus":
            if track.is_lossless or savings_pct >= 15.0:
                structural_change = True
        reasons.append(
            f"Downsample: {track.sample_rate} Hz -> {target_sr} Hz "
            f"(effective bandwidth ~{analysis.effective_bandwidth_hz} Hz)"
        )

    if analysis.content_type == "silence":
        reasons.append("Audio track is silent; using minimal bitrate")

    if track.is_lossless and not spec["lossless"]:
        structural_change = True
        reasons.append(
            f"Compress lossless {track.codec} to {target_codec} ({target_bps // 1000} kbps)"
        )
        if analysis.health.brickwall_detected and analysis.effective_bandwidth_hz < 18500:
            reasons.append(
                f"Detected ~{analysis.effective_bandwidth_hz} Hz brickwall cutoff in lossless source "
                "(likely transcoded from lossy)"
            )

    if not compatible:
        structural_change = True
        reasons.append(f"Transcode {track.codec} -> {target_codec} for target format compatibility")

    if savings_pct >= 15.0:
        reasons.append(f"Estimated audio size reduction: {savings_pct:.1f}%")

    # Keep-vs-reencode guard: avoid generation loss on already-efficient lossy audio
    explicit_codec_change = codec != "auto" and track.codec.lower() != target_codec
    if not compatible or explicit_codec_change:
        action = "reencode"
    elif track.is_lossless and not spec["lossless"]:
        action = "reencode"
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

    if output_path is None:
        stem, ext = os.path.splitext(media.path)
        if media.has_video and video_codec is None:
            out_ext = str(spec["default_ext"])
            output_path = f"{stem}.audio{out_ext}"
        else:
            out_ext = ext if action == "keep" and ext else str(spec["default_ext"])
            output_path = f"{stem}.optimized{out_ext}"

    # Build preview Recommendation to generate ffmpeg_cmd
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
    )
