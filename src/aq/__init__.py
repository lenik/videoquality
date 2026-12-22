# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Audio quality analysis and encoding recommendation engine."""

from __future__ import annotations

from aq.analyze import (
    AudioAnalysisResult,
    AudioHealth,
    analyze_audio,
    analyze_audio_pcm,
    analyze_channels,
    analyze_spectrum,
    classify_audio_content,
    estimate_effective_bit_depth,
    snap_sample_rate,
)
from aq.encode import AudioEncodeResult, transcode_audio, transcode_audio_inplace_atomic
from aq.metrics import detect_visqol_backend, measure_audio_quality, parse_visqol_mos
from aq.probe import AudioMediaInfo, AudioTrackInfo, is_lossless_codec, probe_audio
from aq.recommend import (
    AUDIO_CODEC_SPECS,
    AUDIO_QUALITY_TIERS,
    PERCEPTUAL_FLOOR_BPS,
    AudioRecommendation,
    audio_encode_args,
    build_audio_ffmpeg_args,
    recommend_audio_encoding,
)
from aq.report import format_audio_report

__all__ = [
    "AUDIO_CODEC_SPECS",
    "AUDIO_QUALITY_TIERS",
    "AudioAnalysisResult",
    "AudioEncodeResult",
    "AudioHealth",
    "AudioMediaInfo",
    "AudioRecommendation",
    "AudioTrackInfo",
    "PERCEPTUAL_FLOOR_BPS",
    "analyze_audio",
    "analyze_audio_pcm",
    "analyze_channels",
    "analyze_spectrum",
    "audio_encode_args",
    "build_audio_ffmpeg_args",
    "classify_audio_content",
    "detect_visqol_backend",
    "estimate_effective_bit_depth",
    "format_audio_report",
    "is_lossless_codec",
    "measure_audio_quality",
    "parse_visqol_mos",
    "probe_audio",
    "recommend_audio_encoding",
    "snap_sample_rate",
    "transcode_audio",
    "transcode_audio_inplace_atomic",
]
