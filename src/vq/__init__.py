# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Video quality analysis and encoding recommendation engine."""

from __future__ import annotations

from vq.analyze import AnalysisResult, CropBox, analyze_video
from vq.batch import collect_apply_targets, preflight_check_writable, transcode_inplace_atomic
from vq.encode import EncodeResult, transcode_video
from vq.health import SourceHealth, analyze_source_health, calibrate_target_vmaf
from vq.metrics import detect_metric_backend, measure_perceptual_quality
from vq.probe import AudioStreamInfo, MediaInfo, VideoStreamInfo, probe_video
from vq.profile import (
    QualityProfile,
    adapt_audio_recommendation,
    adapt_video_recommendation,
    default_profile_path,
    load_profile,
    resolve_profile_arg,
    save_profile,
)
from vq.progress import ProgressReporter
from vq.recommend import Recommendation, recommend_encoding

__all__ = [
    "AnalysisResult",
    "AudioStreamInfo",
    "CropBox",
    "EncodeResult",
    "MediaInfo",
    "ProgressReporter",
    "QualityProfile",
    "Recommendation",
    "SourceHealth",
    "VideoStreamInfo",
    "adapt_audio_recommendation",
    "adapt_video_recommendation",
    "analyze_source_health",
    "analyze_video",
    "calibrate_target_vmaf",
    "collect_apply_targets",
    "default_profile_path",
    "detect_metric_backend",
    "load_profile",
    "measure_perceptual_quality",
    "preflight_check_writable",
    "probe_video",
    "recommend_encoding",
    "resolve_profile_arg",
    "save_profile",
    "transcode_inplace_atomic",
    "transcode_video",
]
