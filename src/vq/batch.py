# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Batch --apply target discovery, pre-flight writability checks, and atomic in-place overwrite."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import TextIO

from vq.analyze import AnalysisResult
from vq.encode import EncodeResult
from vq.metrics import measure_perceptual_quality
from vq.probe import MediaInfo, probe_video
from vq.progress import ProgressReporter
from vq.recommend import Recommendation, _build_vf_chain, build_ffmpeg_args

_TMP_PREFIX = ".videoquality."


def collect_apply_targets(
    sample_path: str,
    target_args: list[str],
    *,
    recursive: bool = False,
) -> list[str]:
    """Expand target file/directory arguments, matching sample's extension recursively if -r."""
    if not os.path.isfile(sample_path):
        raise FileNotFoundError(f"Sample file not found: {sample_path}")

    sample_ext = Path(sample_path).suffix.lower()
    raw_targets = target_args if target_args else [sample_path]

    collected: list[str] = []
    seen: set[str] = set()

    def _add(path: str) -> None:
        real = os.path.realpath(path)
        if real not in seen:
            seen.add(real)
            collected.append(path)

    for arg in raw_targets:
        if os.path.isdir(arg):
            if not recursive:
                raise ValueError(
                    f"Target is a directory (pass -r/--recursive to scan directories): {arg}"
                )
            for root, dirnames, filenames in os.walk(arg):
                dirnames.sort()
                filenames.sort()
                for fname in filenames:
                    if fname.startswith(_TMP_PREFIX):
                        continue
                    if Path(fname).suffix.lower() == sample_ext:
                        full = os.path.join(root, fname)
                        if os.path.isfile(full):
                            _add(full)
        else:
            _add(arg)

    if not collected:
        raise ValueError(
            f"No files matching extension '{sample_ext or '(none)'}' found in target arguments"
        )
    return collected


def preflight_check_writable(paths: list[str]) -> list[str]:
    """Verify every target file and its parent directory are readable/writable BEFORE heavy work.

    Returns a list of human-readable error strings (empty if all paths are writable).
    """
    errors: list[str] = []
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0

    for p in paths:
        if not os.path.exists(p):
            errors.append(f"{p}: file does not exist")
            continue
        if not os.path.isfile(p):
            errors.append(f"{p}: not a regular file")
            continue
        if not os.access(p, os.R_OK):
            errors.append(f"{p}: file is not readable")
            continue
        mode_writable = bool(os.stat(p).st_mode & 0o222)
        if not os.access(p, os.W_OK) or (is_root and not mode_writable):
            errors.append(f"{p}: file is not writable")
            continue

        parent = os.path.dirname(os.path.abspath(p)) or "."
        parent_mode_writable = bool(os.stat(parent).st_mode & 0o222)
        if not os.access(parent, os.W_OK | os.X_OK) or (is_root and not parent_mode_writable):
            errors.append(f"{p}: parent directory '{parent}' is not writable (required for atomic temp file)")
            continue

    return errors


def transcode_inplace_atomic(
    target_path: str,
    sample_analysis: AnalysisResult,
    rec: Recommendation,
    *,
    index: int = 1,
    total: int = 1,
    force: bool = False,
    dry_run: bool = False,
    verify: bool = False,
    vmaf_bin: str | None = None,
    progress: ProgressReporter | None = None,
    progress_stream: TextIO = sys.stderr,
) -> EncodeResult:
    """Re-encode target_path to a sibling temp file using sample's Recommendation, then atomically replace."""
    target_media: MediaInfo = probe_video(target_path)
    tv = target_media.video

    # Apply crop only if target matches sample's source dimensions; never upscale
    same_dims = (tv.width == sample_analysis.source_width and tv.height == sample_analysis.source_height)
    crop = rec.crop if same_dims else None
    active_w = crop.width if crop else tv.width
    active_h = crop.height if crop else tv.height

    if same_dims:
        out_w, out_h = rec.width, rec.height
    elif active_h > rec.height and active_h > 0:
        out_h = rec.height
        out_w = max(2, int(round(active_w * (out_h / float(active_h)))))
        out_w -= out_w % 2
    else:
        out_w, out_h = active_w, active_h

    # Only reduce FPS if target's FPS is actually above rec.fps
    target_fps = rec.fps if (rec.fps is not None and tv.fps > rec.fps * 1.05) else None
    audio_action = "none" if target_media.audio is None else rec.audio_action

    vf = _build_vf_chain(
        crop,
        active_w,
        active_h,
        out_w,
        out_h,
        target_fps,
        purify_vf=rec.purify_vf,
    )

    label = f"[{index}/{total}] {os.path.basename(target_path)}"

    # Build display command targeting target_path for dry-run / reporting
    display_cmd = build_ffmpeg_args(
        target_path,
        target_path,
        codec=rec.codec,
        encoder=rec.encoder,
        preset=rec.preset,
        crf=rec.crf,
        pix_fmt=rec.pix_fmt,
        vf=vf,
        audio_action=audio_action,
        audio_bitrate=rec.audio_bitrate,
        audio_channels=rec.audio_channels,
        audio_sample_rate=rec.audio_sample_rate,
        audio_af=rec.audio_af,
        audio_application=rec.audio_application,
        audio_vbr_quality=rec.audio_vbr_quality,
        maxrate=rec.maxrate,
        bufsize=rec.bufsize,
    )
    display_cmd_str = shlex.join(display_cmd)

    if (rec.action == "keep" and not force) or dry_run:
        if progress:
            reason = "dry-run" if dry_run else "already optimal (keep)"
            progress.status(f"{label}: skipped ({reason})")
        return EncodeResult(
            input_path=target_path,
            output_path=target_path,
            skipped=True,
            input_bytes=target_media.size_bytes,
            output_bytes=target_media.size_bytes,
            savings_percent=0.0,
            verified_score=None,
            verified_metric=None,
            command=display_cmd_str,
        )

    abs_target = os.path.abspath(target_path)
    parent_dir = os.path.dirname(abs_target) or "."
    ext = Path(abs_target).suffix or ".mp4"
    fd, tmp_path = tempfile.mkstemp(prefix=_TMP_PREFIX, suffix=ext, dir=parent_dir)
    os.close(fd)

    try:
        cmd = build_ffmpeg_args(
            target_path,
            tmp_path,
            codec=rec.codec,
            encoder=rec.encoder,
            preset=rec.preset,
            crf=rec.crf,
            pix_fmt=rec.pix_fmt,
            vf=vf,
            audio_action=audio_action,
            audio_bitrate=rec.audio_bitrate,
            audio_channels=rec.audio_channels,
            audio_sample_rate=rec.audio_sample_rate,
            audio_af=rec.audio_af,
            audio_application=rec.audio_application,
            audio_vbr_quality=rec.audio_vbr_quality,
            maxrate=rec.maxrate,
            bufsize=rec.bufsize,
        )
        run_cmd = [cmd[0], "-nostats", "-progress", "pipe:1", *cmd[1:]]
        total_us = int(target_media.duration * 1_000_000) if target_media.duration > 0 else 0

        if progress:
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
                if line.startswith("out_time_us=") and total_us > 0 and progress:
                    val_s = line.split("=", 1)[1]
                    if val_s.isdigit():
                        cur_us = int(val_s)
                        progress.bar(
                            label,
                            cur_us,
                            total_us,
                            f"({cur_us / 1_000_000:.1f}/{target_media.duration:.1f}s)",
                        )
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
            ret = proc.wait()

        if ret != 0:
            msg = stderr_text.strip().splitlines()[-1] if stderr_text.strip() else f"exit code {ret}"
            raise RuntimeError(f"ffmpeg transcode failed for {target_path}: {msg}")

        if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise RuntimeError(f"ffmpeg produced empty output for {target_path}")

        verified_score: float | None = None
        verified_metric: str | None = None
        if verify:
            if progress:
                progress.finish_bar()
                progress.status(f"{label}: verifying perceptual quality...")
            crop_vf = crop.ffmpeg_filter if crop else None
            subsample = 3 if tv.fps >= 48.0 else 2
            verified_score, verified_metric = measure_perceptual_quality(
                target_path,
                tmp_path,
                active_w,
                active_h,
                tv.fps,
                crop_vf=crop_vf,
                purify_vf=rec.purify_vf,
                align_fps=(target_fps is not None),
                vmaf_bin=vmaf_bin,
                subsample=subsample,
            )

        out_bytes = os.path.getsize(tmp_path)
        savings = (
            ((target_media.size_bytes - out_bytes) / float(target_media.size_bytes)) * 100.0
            if target_media.size_bytes > 0
            else 0.0
        )

        # Preserve original file permissions and atomically replace original
        try:
            shutil.copymode(target_path, tmp_path)
        except OSError:
            pass
        os.replace(tmp_path, target_path)
        tmp_path = ""  # replaced; do not delete in finally

        if progress:
            progress.bar(label, 1, 1, f"({savings:+.1f}% saved)")
            progress.finish_bar()

        return EncodeResult(
            input_path=target_path,
            output_path=target_path,
            skipped=False,
            input_bytes=target_media.size_bytes,
            output_bytes=out_bytes,
            savings_percent=round(savings, 1),
            verified_score=verified_score,
            verified_metric=verified_metric,
            command=display_cmd_str,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
