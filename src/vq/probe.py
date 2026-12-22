# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""FFprobe metadata extraction and timeline sampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import subprocess
from typing import Any


@dataclass(frozen=True)
class VideoStreamInfo:
    index: int
    codec: str
    width: int
    height: int
    sar: str
    dar: str
    r_fps: float
    avg_fps: float
    fps: float
    pix_fmt: str
    bit_depth: int
    bitrate: int
    color_space: str
    color_transfer: str
    color_primaries: str
    color_range: str
    rotation: int
    is_hdr: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AudioStreamInfo:
    index: int
    codec: str
    channels: int
    sample_rate: int
    bitrate: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MediaInfo:
    path: str
    format_name: str
    duration: float
    size_bytes: int
    total_bitrate: int
    video: VideoStreamInfo
    audio: AudioStreamInfo | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format_name": self.format_name,
            "duration": round(self.duration, 3),
            "size_bytes": self.size_bytes,
            "total_bitrate": self.total_bitrate,
            "video": self.video.to_dict(),
            "audio": self.audio.to_dict() if self.audio else None,
        }


def parse_fraction(value: str | None) -> float:
    """Parse an ffprobe rational string like '30000/1001' into a float."""
    if not value or value in ("0/0", "N/A"):
        return 0.0
    if "/" in value:
        num_s, den_s = value.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            return num / den if den != 0.0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def _infer_bit_depth(stream: dict[str, Any]) -> int:
    raw = stream.get("bits_per_raw_sample")
    if raw is not None:
        try:
            val = int(raw)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    pix_fmt = str(stream.get("pix_fmt", "")).lower()
    if "12" in pix_fmt:
        return 12
    if "10" in pix_fmt or "p010" in pix_fmt:
        return 10
    return 8


def _extract_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (TypeError, ValueError):
            pass
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return int(float(side["rotation"])) % 360
            except (TypeError, ValueError):
                pass
    return 0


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


def _pick_video_stream(streams: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [
        s for s in streams
        if s.get("codec_type") == "video"
        and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not candidates:
        raise ValueError("No video stream found in file")
    for s in candidates:
        if (s.get("disposition") or {}).get("default"):
            return s
    return candidates[0]


def _pick_audio_stream(streams: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [s for s in streams if s.get("codec_type") == "audio"]
    if not candidates:
        return None
    for s in candidates:
        if (s.get("disposition") or {}).get("default"):
            return s
    return candidates[0]


def probe_video(path: str, *, progress: Any = None) -> MediaInfo:
    """Run ffprobe on a video file and return structured MediaInfo."""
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

    v_raw = _pick_video_stream(streams)
    a_raw = _pick_audio_stream(streams)

    size_bytes = _safe_int(fmt.get("size")) or os.path.getsize(path)
    duration = _safe_float(fmt.get("duration")) or _safe_float(v_raw.get("duration"))
    total_bitrate = _safe_int(fmt.get("bit_rate"))
    if total_bitrate <= 0 and duration > 0:
        total_bitrate = int((size_bytes * 8) / duration)

    r_fps = parse_fraction(v_raw.get("r_frame_rate"))
    avg_fps = parse_fraction(v_raw.get("avg_frame_rate"))
    # Prefer avg_frame_rate when sensible (handles VFR/container quirks), fallback to r_frame_rate
    if 0.5 <= avg_fps <= 240.0:
        fps = avg_fps
    elif 0.5 <= r_fps <= 240.0:
        fps = r_fps
    else:
        fps = avg_fps or r_fps or 30.0

    audio_info: AudioStreamInfo | None = None
    audio_bitrate = 0
    if a_raw is not None:
        audio_bitrate = _safe_int(a_raw.get("bit_rate"))
        audio_info = AudioStreamInfo(
            index=_safe_int(a_raw.get("index")),
            codec=str(a_raw.get("codec_name", "unknown")),
            channels=_safe_int(a_raw.get("channels"), 2),
            sample_rate=_safe_int(a_raw.get("sample_rate"), 48000),
            bitrate=audio_bitrate,
        )

    v_bitrate = _safe_int(v_raw.get("bit_rate"))
    if v_bitrate <= 0 and total_bitrate > 0:
        v_bitrate = max(1, total_bitrate - audio_bitrate)

    color_transfer = str(v_raw.get("color_transfer", ""))
    color_primaries = str(v_raw.get("color_primaries", ""))
    bit_depth = _infer_bit_depth(v_raw)
    is_hdr = (
        color_transfer in ("smpte2084", "arib-std-b67")
        or (color_primaries == "bt2020" and bit_depth >= 10)
    )

    video_info = VideoStreamInfo(
        index=_safe_int(v_raw.get("index")),
        codec=str(v_raw.get("codec_name", "unknown")),
        width=_safe_int(v_raw.get("width")),
        height=_safe_int(v_raw.get("height")),
        sar=str(v_raw.get("sample_aspect_ratio", "1:1")),
        dar=str(v_raw.get("display_aspect_ratio", "")),
        r_fps=round(r_fps, 4),
        avg_fps=round(avg_fps, 4),
        fps=round(fps, 4),
        pix_fmt=str(v_raw.get("pix_fmt", "yuv420p")),
        bit_depth=bit_depth,
        bitrate=v_bitrate,
        color_space=str(v_raw.get("color_space", "")),
        color_transfer=color_transfer,
        color_primaries=color_primaries,
        color_range=str(v_raw.get("color_range", "")),
        rotation=_extract_rotation(v_raw),
        is_hdr=is_hdr,
    )

    return MediaInfo(
        path=path,
        format_name=str(fmt.get("format_name", "")),
        duration=duration,
        size_bytes=size_bytes,
        total_bitrate=total_bitrate,
        video=video_info,
        audio=audio_info,
    )


def select_sample_windows(
    duration: float,
    num_samples: int = 5,
    sample_duration: float = 2.0,
) -> list[tuple[float, float]]:
    """Select evenly distributed (start_sec, length_sec) windows across a video."""
    num_samples = max(1, num_samples)
    sample_duration = max(0.5, sample_duration)

    if duration <= 0.0:
        return [(0.0, sample_duration)]

    if duration <= sample_duration:
        return [(0.0, duration)]

    if duration <= num_samples * sample_duration * 1.15:
        # Short clip: cover evenly without overlap
        count = max(1, int(duration // sample_duration))
        step = duration / count
        windows: list[tuple[float, float]] = []
        for idx in range(count):
            start = idx * step
            length = min(sample_duration, duration - start)
            if length >= 0.4:
                windows.append((round(start, 3), round(length, 3)))
        return windows or [(0.0, duration)]

    # Skip intro/outro 5% on longer videos (>= 30s)
    margin = duration * 0.05 if duration >= 30.0 else 0.0
    usable_start = margin
    usable_end = max(usable_start + sample_duration, duration - margin - sample_duration)
    if num_samples == 1:
        mid = (usable_start + usable_end) * 0.5
        return [(round(mid, 3), round(sample_duration, 3))]

    step = (usable_end - usable_start) / (num_samples - 1)
    return [
        (round(usable_start + idx * step, 3), round(sample_duration, 3))
        for idx in range(num_samples)
    ]
