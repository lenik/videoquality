# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Built-in ffmpeg transcoder with progress reporting and optional VMAF verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import shlex
import subprocess
import sys
from typing import Any, TextIO

from vq.analyze import AnalysisResult
from vq.metrics import measure_perceptual_quality
from vq.probe import MediaInfo
from vq.progress import ProgressReporter
from vq.recommend import Recommendation, _build_vf_chain, build_ffmpeg_args


@dataclass(frozen=True)
class EncodeResult:
    input_path: str
    output_path: str
    skipped: bool
    input_bytes: int
    output_bytes: int
    savings_percent: float
    verified_score: float | None
    verified_metric: str | None
    command: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def transcode_video(
    media: MediaInfo,
    analysis: AnalysisResult,
    rec: Recommendation,
    output_path: str,
    *,
    force: bool = False,
    dry_run: bool = False,
    quiet: bool = False,
    verify: bool = False,
    vmaf_bin: str | None = None,
    progress: ProgressReporter | None = None,
    progress_stream: TextIO = sys.stderr,
) -> EncodeResult:
    """Execute recommended ffmpeg transcode with live progress reporting."""
    vf = _build_vf_chain(
        rec.crop,
        analysis.active_width,
        analysis.active_height,
        rec.width,
        rec.height,
        rec.fps,
        purify_vf=rec.purify_vf,
    )
    cmd = build_ffmpeg_args(
        media.path,
        output_path,
        codec=rec.codec,
        encoder=rec.encoder,
        preset=rec.preset,
        crf=rec.crf,
        pix_fmt=rec.pix_fmt,
        vf=vf,
        audio_action=rec.audio_action,
        audio_bitrate=rec.audio_bitrate,
        audio_channels=rec.audio_channels,
        audio_sample_rate=rec.audio_sample_rate,
        audio_af=rec.audio_af,
        audio_application=rec.audio_application,
        audio_vbr_quality=rec.audio_vbr_quality,
        maxrate=rec.maxrate,
        bufsize=rec.bufsize,
    )
    cmd_str = shlex.join(cmd)

    if (rec.action == "keep" and not force) or dry_run:
        if progress:
            reason = "dry-run" if dry_run else "already optimal (keep)"
            progress.status(f"Skipped {os.path.basename(output_path)} ({reason})")
        return EncodeResult(
            input_path=media.path,
            output_path=output_path,
            skipped=True,
            input_bytes=media.size_bytes,
            output_bytes=0,
            savings_percent=0.0,
            verified_score=None,
            verified_metric=None,
            command=cmd_str,
        )

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    run_cmd = [cmd[0], "-nostats", "-progress", "pipe:1", *cmd[1:]]
    last_pct = -1
    total_us = int(media.duration * 1_000_000) if media.duration > 0 else 0
    is_tty = hasattr(progress_stream, "isatty") and progress_stream.isatty()
    label = f"Encoding {os.path.basename(output_path)}"
    use_reporter = progress is not None and progress.enabled

    if use_reporter and progress is not None:
        progress.info(f"Transcoding {os.path.basename(media.path)} -> {os.path.basename(output_path)}")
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
                            f"({cur_us / 1_000_000:.1f}/{media.duration:.1f}s)",
                        )
                    elif not quiet:
                        pct = min(100, int((cur_us * 100) / total_us))
                        if pct >= last_pct + 5 or (is_tty and pct != last_pct):
                            last_pct = pct
                            end = "\r" if is_tty else "\n"
                            progress_stream.write(f"Encoding {os.path.basename(output_path)}: {pct:3d}%{end}")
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
        raise RuntimeError(f"ffmpeg transcode failed: {msg}")

    out_bytes = os.path.getsize(output_path) if os.path.isfile(output_path) else 0
    savings = (
        ((media.size_bytes - out_bytes) / float(media.size_bytes)) * 100.0
        if media.size_bytes > 0 and out_bytes > 0
        else 0.0
    )

    verified_score: float | None = None
    verified_metric: str | None = None
    if verify and os.path.isfile(output_path):
        if use_reporter and progress is not None:
            progress.status(f"Verifying perceptual quality of {os.path.basename(output_path)}...")
        crop_vf = rec.crop.ffmpeg_filter if rec.crop else None
        subsample = 3 if media.video.fps >= 48.0 else 2
        verified_score, verified_metric = measure_perceptual_quality(
            media.path,
            output_path,
            analysis.active_width,
            analysis.active_height,
            media.video.fps,
            crop_vf=crop_vf,
            purify_vf=rec.purify_vf,
            align_fps=(rec.fps is not None),
            vmaf_bin=vmaf_bin,
            subsample=subsample,
            progress=progress,
        )

    return EncodeResult(
        input_path=media.path,
        output_path=output_path,
        skipped=False,
        input_bytes=media.size_bytes,
        output_bytes=out_bytes,
        savings_percent=round(savings, 1),
        verified_score=verified_score,
        verified_metric=verified_metric,
        command=cmd_str,
    )
