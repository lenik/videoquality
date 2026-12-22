# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Built-in ffmpeg audio transcoder and atomic in-place batch applier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any, TextIO

from aq.metrics import measure_audio_quality
from aq.probe import AudioMediaInfo, probe_audio
from aq.recommend import (
    AudioRecommendation,
    build_audio_ffmpeg_args,
)

if TYPE_CHECKING:
    from vq.progress import ProgressReporter

_AUDIO_TMP_PREFIX = ".audioquality."


@dataclass(frozen=True)
class AudioEncodeResult:
    input_path: str
    output_path: str
    skipped: bool
    input_bytes: int
    output_bytes: int
    savings_percent: float
    command: str
    verified_score: float | None = None
    verified_metric: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_ffmpeg_audio(
    cmd: list[str],
    duration: float,
    label: str,
    *,
    quiet: bool = False,
    progress: ProgressReporter | None = None,
    progress_stream: TextIO = sys.stderr,
) -> None:
    run_cmd = [cmd[0], "-nostats", "-progress", "pipe:1", *cmd[1:]]
    total_us = int(duration * 1_000_000) if duration > 0 else 0
    is_tty = hasattr(progress_stream, "isatty") and progress_stream.isatty()
    use_reporter = progress is not None and progress.enabled
    last_pct = -1

    if use_reporter and progress is not None:
        progress.cmd(run_cmd)
        progress.bar(label, 0, max(1, total_us))

    with subprocess.Popen(
        run_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("out_time_us=") and total_us > 0:
                val_s = line.split("=", 1)[1]
                if val_s.isdigit():
                    cur_us = int(val_s)
                    if use_reporter and progress is not None:
                        progress.bar(
                            label,
                            cur_us,
                            total_us,
                            f"({cur_us / 1_000_000:.1f}/{duration:.1f}s)",
                        )
                    elif not quiet:
                        pct = min(100, int((cur_us * 100) / total_us))
                        if pct >= last_pct + 5 or (is_tty and pct != last_pct):
                            last_pct = pct
                            end = "\r" if is_tty else "\n"
                            progress_stream.write(f"{label}: {pct:3d}%{end}")
                            progress_stream.flush()
        stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        ret = proc.wait()

    if use_reporter and progress is not None:
        if ret == 0:
            progress.bar(label, 1, 1)
        progress.finish_bar()
    elif is_tty and not quiet and last_pct >= 0:
        progress_stream.write("\n")
        progress_stream.flush()

    if ret != 0:
        msg = stderr_text.strip().splitlines()[-1] if stderr_text.strip() else f"exit code {ret}"
        raise RuntimeError(f"ffmpeg audio transcode failed: {msg}")


def transcode_audio(
    media: AudioMediaInfo,
    rec: AudioRecommendation,
    output_path: str,
    *,
    force: bool = False,
    dry_run: bool = False,
    quiet: bool = False,
    verify: bool = False,
    visqol_bin: str | None = None,
    speech_mode: bool = False,
    progress: ProgressReporter | None = None,
    progress_stream: TextIO = sys.stderr,
) -> AudioEncodeResult:
    """Execute recommended ffmpeg audio transcode (or video audio remux)."""
    cmd = build_audio_ffmpeg_args(media, output_path, rec)
    cmd_str = shlex.join(cmd)

    if (rec.action == "keep" and not force) or dry_run:
        if progress:
            reason = "dry-run" if dry_run else "already optimal (keep)"
            progress.status(f"Skipped {os.path.basename(output_path)} ({reason})")
        return AudioEncodeResult(
            input_path=media.path,
            output_path=output_path,
            skipped=True,
            input_bytes=media.size_bytes,
            output_bytes=0,
            savings_percent=0.0,
            command=cmd_str,
        )

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dur = media.audio.duration or media.duration
    label = f"Encoding {os.path.basename(output_path)}"
    if progress:
        progress.info(f"Transcoding {os.path.basename(media.path)} -> {os.path.basename(output_path)}")

    _run_ffmpeg_audio(
        cmd,
        dur,
        label,
        quiet=quiet,
        progress=progress,
        progress_stream=progress_stream,
    )

    out_bytes = os.path.getsize(output_path) if os.path.isfile(output_path) else 0
    savings = (
        ((media.size_bytes - out_bytes) / float(media.size_bytes)) * 100.0
        if media.size_bytes > 0 and out_bytes > 0
        else 0.0
    )

    verified_score: float | None = None
    verified_metric: str | None = None
    if verify and os.path.isfile(output_path):
        verified_score, verified_metric = measure_audio_quality(
            media.path,
            output_path,
            ref_stream_index=media.audio.index,
            speech_mode=speech_mode,
            visqol_bin=visqol_bin,
            progress=progress,
        )

    return AudioEncodeResult(
        input_path=media.path,
        output_path=output_path,
        skipped=False,
        input_bytes=media.size_bytes,
        output_bytes=out_bytes,
        savings_percent=round(savings, 1),
        command=cmd_str,
        verified_score=verified_score,
        verified_metric=verified_metric,
    )


def transcode_audio_inplace_atomic(
    target_path: str,
    rec: AudioRecommendation,
    *,
    stream_index: int | None = None,
    index: int = 1,
    total: int = 1,
    force: bool = False,
    dry_run: bool = False,
    verify: bool = False,
    visqol_bin: str | None = None,
    speech_mode: bool = False,
    progress: ProgressReporter | None = None,
) -> AudioEncodeResult:
    """Re-encode target audio (or audio track in video) to a sibling temp file and atomically replace."""
    target_media = probe_audio(target_path, stream_index=stream_index)
    label = f"[{index}/{total}] {os.path.basename(target_path)}"

    display_cmd = build_audio_ffmpeg_args(target_media, target_path, rec)
    display_cmd_str = shlex.join(display_cmd)

    if (rec.action == "keep" and not force) or dry_run:
        if progress:
            reason = "dry-run" if dry_run else "already optimal (keep)"
            progress.status(f"{label}: skipped ({reason})")
        return AudioEncodeResult(
            input_path=target_path,
            output_path=target_path,
            skipped=True,
            input_bytes=target_media.size_bytes,
            output_bytes=target_media.size_bytes,
            savings_percent=0.0,
            command=display_cmd_str,
        )

    abs_target = os.path.abspath(target_path)
    parent_dir = os.path.dirname(abs_target) or "."
    ext = Path(abs_target).suffix or ".opus"
    fd, tmp_path = tempfile.mkstemp(prefix=_AUDIO_TMP_PREFIX, suffix=ext, dir=parent_dir)
    os.close(fd)

    try:
        cmd = build_audio_ffmpeg_args(target_media, tmp_path, rec)
        dur = target_media.audio.duration or target_media.duration
        _run_ffmpeg_audio(cmd, dur, label, quiet=True, progress=progress)

        if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise RuntimeError(f"ffmpeg produced empty output for {target_path}")

        verified_score: float | None = None
        verified_metric: str | None = None
        if verify:
            verified_score, verified_metric = measure_audio_quality(
                target_path,
                tmp_path,
                ref_stream_index=target_media.audio.index,
                speech_mode=speech_mode,
                visqol_bin=visqol_bin,
                progress=progress,
            )

        out_bytes = os.path.getsize(tmp_path)
        savings = (
            ((target_media.size_bytes - out_bytes) / float(target_media.size_bytes)) * 100.0
            if target_media.size_bytes > 0
            else 0.0
        )

        try:
            shutil.copymode(target_path, tmp_path)
        except OSError:
            pass
        os.replace(tmp_path, target_path)
        tmp_path = ""

        return AudioEncodeResult(
            input_path=target_path,
            output_path=target_path,
            skipped=False,
            input_bytes=target_media.size_bytes,
            output_bytes=out_bytes,
            savings_percent=round(savings, 1),
            command=display_cmd_str,
            verified_score=verified_score,
            verified_metric=verified_metric,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
