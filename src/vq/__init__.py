# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Video quality analysis and encoding recommendation engine."""

from __future__ import annotations

from vq.analyze import AnalysisResult, CropBox, analyze_video
from vq.audio_analyze import AudioAnalysisResult, AudioHealth, analyze_audio, analyze_audio_pcm
from vq.audio_encode import AudioEncodeResult, transcode_audio, transcode_audio_inplace_atomic
from vq.audio_probe import AudioMediaInfo, AudioTrackInfo, probe_audio
from vq.audio_recommend import AudioRecommendation, recommend_audio_encoding
from vq.batch import collect_apply_targets, preflight_check_writable, transcode_inplace_atomic
from vq.encode import EncodeResult, transcode_video
from vq.health import SourceHealth, analyze_source_health, calibrate_target_vmaf
from vq.metrics import detect_metric_backend, measure_perceptual_quality
from vq.probe import AudioStreamInfo, MediaInfo, VideoStreamInfo, probe_video
from vq.progress import ProgressReporter
from vq.recommend import Recommendation, recommend_encoding

__all__ = [
    "AnalysisResult",
    "AudioAnalysisResult",
    "AudioEncodeResult",
    "AudioHealth",
    "AudioMediaInfo",
    "AudioRecommendation",
    "AudioStreamInfo",
    "AudioTrackInfo",
    "CropBox",
    "EncodeResult",
    "MediaInfo",
    "ProgressReporter",
    "Recommendation",
    "SourceHealth",
    "VideoStreamInfo",
    "analyze_audio",
    "analyze_audio_pcm",
    "analyze_source_health",
    "analyze_video",
    "calibrate_target_vmaf",
    "collect_apply_targets",
    "detect_metric_backend",
    "measure_perceptual_quality",
    "preflight_check_writable",
    "probe_audio",
    "probe_video",
    "recommend_audio_encoding",
    "recommend_encoding",
    "transcode_audio",
    "transcode_audio_inplace_atomic",
    "transcode_inplace_atomic",
    "transcode_video",
]
