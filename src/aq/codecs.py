# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audio codec specifications, compatibility rules, perceptual floors, and bitrate tables."""

from __future__ import annotations

import os
from typing import Any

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

# Perceptual transparency floors (bps) with +4k tolerance for VBR/container overhead.
PERCEPTUAL_FLOOR_BPS: dict[str, dict[int, int]] = {
    "aac":    {1: 68_000, 2: 132_000},
    "opus":   {1: 52_000, 2: 100_000},
    "mp3":    {1: 68_000, 2: 132_000},
    "vorbis": {1: 68_000, 2: 132_000},
}

AUDIO_IMBALANCE_SHARE = 0.20
AUDIO_IMBALANCE_MIN_BPS_STEREO = 140_000
AUDIO_IMBALANCE_MIN_BPS_MONO = 72_000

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
        "music":         {"compact": 112, "balanced": 160, "high": 192},
        "complex_music": {"compact": 128, "balanced": 168, "high": 192},
    },
}


def snap_rate_for_codec(effective_sr: int, source_sr: int, codec: str) -> int:
    valid = AUDIO_CODEC_SPECS[codec]["valid_rates"]
    if codec == "opus":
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
    under = [r for r in valid if r <= cap]
    return under[-1] if under else valid[0]


def resolve_target_codec(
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


def is_source_codec_compatible(
    source_codec: str,
    target_codec: str,
    *,
    output_path: str | None = None,
    video_codec: str | None = None,
) -> bool:
    """Check universal container/player compatibility (Rule 1)."""
    sc = source_codec.lower()
    if video_codec == "vp9":
        return sc in ("opus", "vorbis")
    if video_codec in ("h264", "h265"):
        return sc in ("aac", "mp3")
    if video_codec == "av1":
        return sc in ("opus", "aac", "mp3", "vorbis", "flac")
    if output_path:
        ext = os.path.splitext(output_path)[1].lower()
        if ext == ".opus":
            return sc == "opus"
        if ext == ".webm":
            return sc in ("opus", "vorbis")
        if ext in (".m4a", ".mp4", ".mov"):
            return sc in ("aac", "mp3")
        if ext == ".mp3":
            return sc == "mp3"
        if ext == ".flac":
            return sc == "flac"
        if ext in (".mkv", ".mka"):
            return sc in ("opus", "aac", "mp3", "vorbis", "flac")
    return sc == target_codec or sc in ("opus", "aac", "mp3", "vorbis")


def select_mp3_vbr_quality(
    quality_tier: str,
    content_type: str,
    *,
    ratio_imbalanced: bool = False,
) -> int:
    """Select libmp3lame VBR quality (-q:a 0..9, lower is higher quality)."""
    if content_type == "silence":
        return 9
    if content_type == "speech":
        if ratio_imbalanced:
            return 7
        return {"high": 4, "balanced": 6, "compact": 7}[quality_tier]
    if ratio_imbalanced:
        return 6
    return {"high": 2, "balanced": 4, "compact": 6}[quality_tier]


def compute_target_bitrate(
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
        if effective_bw_hz <= 8500:
            kbps *= 0.68
        elif effective_bw_hz <= 12500:
            kbps *= 0.82
        elif effective_bw_hz <= 15500:
            kbps *= 0.92

    step = 4 if kbps < 48 else 8
    kbps_int = int(round(kbps / step) * step)
    kbps_int = max(int(spec["min_kbps"]), min(int(spec["max_kbps"]), kbps_int))
    return kbps_int * 1000


def imbalance_sweet_spot_bps(codec: str, effective_content: str, channels: int) -> int:
    """Sweet-spot cap when audio bitrate dominates (>20%) a low-bitrate video."""
    is_voice = effective_content in ("speech", "silence")
    if codec == "opus":
        if channels <= 1:
            return 32_000 if is_voice else 48_000
        return 64_000 if is_voice else 96_000
    if codec == "aac":
        if channels <= 1:
            return 64_000
        return 96_000 if is_voice else 128_000
    if channels <= 1:
        return 64_000
    return 96_000 if is_voice else 128_000
