# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FFprobe audio metadata extraction for standalone audio files and video audio tracks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import subprocess
from typing import Any

def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "N/A":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "N/A":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

LOSSLESS_AUDIO_CODECS = frozenset(
    {
        "flac",
        "alac",
        "wavpack",
        "ape",
        "tta",
        "mlp",
        "truehd",
        "shorten",
        "tak",
        "als",
    }
)


def is_lossless_codec(codec: str) -> bool:
    c = (codec or "").lower()
    return c.startswith("pcm_") or c in LOSSLESS_AUDIO_CODECS


def _infer_audio_bit_depth(stream: dict[str, Any], codec: str) -> int:
    for key in ("bits_per_raw_sample", "bits_per_sample"):
        val = _safe_int(stream.get(key))
        if val > 0:
            return val
    c = codec.lower()
    if c.startswith("pcm_"):
        for bits in (64, 32, 24, 16, 8):
            if str(bits) in c:
                return bits
    sample_fmt = str(stream.get("sample_fmt", "")).lower()
    if "64" in sample_fmt or "dbl" in sample_fmt:
        return 64
    if "32" in sample_fmt or "flt" in sample_fmt:
        return 32
    if "24" in sample_fmt:
        return 24
    if "16" in sample_fmt:
        return 16
    if "u8" in sample_fmt or "s8" in sample_fmt:
        return 8
    return 0


@dataclass(frozen=True)
class AudioTrackInfo:
    index: int
    audio_index: int
    codec: str
    profile: str
    channels: int
    channel_layout: str
    sample_rate: int
    sample_fmt: str
    bit_depth: int
    bitrate: int
    duration: float
    is_lossless: bool
    language: str
    title: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AudioMediaInfo:
    path: str
    format_name: str
    duration: float
    size_bytes: int
    total_bitrate: int
    has_video: bool
    audio: AudioTrackInfo
    audio_stream_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format_name": self.format_name,
            "duration": round(self.duration, 3),
            "size_bytes": self.size_bytes,
            "total_bitrate": self.total_bitrate,
            "has_video": self.has_video,
            "audio_stream_count": self.audio_stream_count,
            "audio": self.audio.to_dict(),
        }


def _select_audio_stream(
    audio_streams: list[dict[str, Any]],
    stream_index: int | None,
) -> tuple[int, dict[str, Any]]:
    if not audio_streams:
        raise ValueError("No audio stream found in file")
    if stream_index is not None:
        if 0 <= stream_index < len(audio_streams):
            return (stream_index, audio_streams[stream_index])
        for a_idx, s in enumerate(audio_streams):
            if _safe_int(s.get("index"), -1) == stream_index:
                return (a_idx, s)
        raise ValueError(
            f"Audio stream {stream_index} not found (file has {len(audio_streams)} audio stream(s))"
        )
    for a_idx, s in enumerate(audio_streams):
        if (s.get("disposition") or {}).get("default"):
            return (a_idx, s)
    return (0, audio_streams[0])


def probe_audio(
    path: str,
    *,
    stream_index: int | None = None,
    progress: Any = None,
) -> AudioMediaInfo:
    """Run ffprobe on an audio file or video file and extract AudioMediaInfo."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    if progress is not None:
        progress.cmd(cmd)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or f"ffprobe failed with exit code {proc.returncode}"
        raise RuntimeError(f"ffprobe error for {path}: {msg}")

    data = json.loads(proc.stdout)
    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    video_streams = [
        s for s in streams
        if s.get("codec_type") == "video"
        and not (s.get("disposition") or {}).get("attached_pic")
    ]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio_idx, a_raw = _select_audio_stream(audio_streams, stream_index)

    has_video = len(video_streams) > 0
    size_bytes = _safe_int(fmt.get("size")) or os.path.getsize(path)
    fmt_duration = _safe_float(fmt.get("duration"))
    a_duration = _safe_float(a_raw.get("duration")) or fmt_duration
    duration = fmt_duration or a_duration

    total_bitrate = _safe_int(fmt.get("bit_rate"))
    if total_bitrate <= 0 and duration > 0:
        total_bitrate = int((size_bytes * 8) / duration)

    codec = str(a_raw.get("codec_name", "unknown"))
    channels = max(1, _safe_int(a_raw.get("channels"), 2))
    sample_rate = max(8000, _safe_int(a_raw.get("sample_rate"), 48000))
    bit_depth = _infer_audio_bit_depth(a_raw, codec)
    bitrate = _safe_int(a_raw.get("bit_rate"))
    if bitrate <= 0:
        if not has_video and total_bitrate > 0:
            bitrate = total_bitrate
        elif codec.lower().startswith("pcm_") and bit_depth > 0:
            bitrate = sample_rate * channels * bit_depth

    tags = a_raw.get("tags") or {}
    language = str(tags.get("language", tags.get("LANGUAGE", "")))
    title = str(tags.get("title", tags.get("TITLE", "")))
    layout = str(a_raw.get("channel_layout") or (f"{channels}ch" if channels > 2 else ("mono" if channels == 1 else "stereo")))

    track = AudioTrackInfo(
        index=_safe_int(a_raw.get("index")),
        audio_index=audio_idx,
        codec=codec,
        profile=str(a_raw.get("profile", "")),
        channels=channels,
        channel_layout=layout,
        sample_rate=sample_rate,
        sample_fmt=str(a_raw.get("sample_fmt", "")),
        bit_depth=bit_depth,
        bitrate=bitrate,
        duration=a_duration,
        is_lossless=is_lossless_codec(codec),
        language=language,
        title=title,
    )

    return AudioMediaInfo(
        path=path,
        format_name=str(fmt.get("format_name", "")),
        duration=duration,
        size_bytes=size_bytes,
        total_bitrate=total_bitrate,
        has_video=has_video,
        audio=track,
        audio_stream_count=len(audio_streams),
    )
