# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Video quality analysis and encoding recommendation engine."""

from __future__ import annotations

from vq.analyze import AnalysisResult, CropBox, analyze_video
from vq.encode import EncodeResult, transcode_video
from vq.health import SourceHealth, analyze_source_health, calibrate_target_vmaf
from vq.metrics import detect_metric_backend, measure_perceptual_quality
from vq.probe import AudioStreamInfo, MediaInfo, VideoStreamInfo, probe_video
from vq.recommend import Recommendation, recommend_encoding

__all__ = [
    "AnalysisResult",
    "AudioStreamInfo",
    "CropBox",
    "EncodeResult",
    "MediaInfo",
    "Recommendation",
    "SourceHealth",
    "VideoStreamInfo",
    "analyze_source_health",
    "analyze_video",
    "calibrate_target_vmaf",
    "detect_metric_backend",
    "measure_perceptual_quality",
    "probe_video",
    "recommend_encoding",
    "transcode_video",
]
