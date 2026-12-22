# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Optional perceptual audio quality verification via external Google ViSQOL CLI (zero mandatory deps)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vq.progress import ProgressReporter

_MOS_RE = re.compile(r"MOS-LQO\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def detect_visqol_backend(visqol_bin: str | None = None) -> tuple[str, str | None]:
    """Detect optional external ViSQOL CLI binary without requiring any extra dependencies.

    Returns ("visqol", resolved_path) if available, else ("unavailable", None).
    """
    candidates = [
        visqol_bin,
        os.environ.get("VISQOL_BIN"),
        shutil.which("visqol"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return ("visqol", cand)
    return ("unavailable", None)


def parse_visqol_mos(output: str) -> float | None:
    """Extract MOS-LQO (1.0 .. 5.0) score from ViSQOL CLI stdout/stderr."""
    matches = _MOS_RE.findall(output or "")
    if not matches:
        return None
    try:
        val = float(matches[-1])
        return round(max(1.0, min(5.0, val)), 3)
    except ValueError:
        return None


def measure_audio_quality(
    ref_path: str,
    dist_path: str,
    *,
    ref_stream_index: int = 0,
    speech_mode: bool = False,
    max_duration: float = 30.0,
    visqol_bin: str | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[float | None, str | None]:
    """Measure perceptual audio quality (ViSQOL MOS-LQO 1.0..5.0) if external visqol CLI is installed.

    Returns (score, "visqol_mos") when visqol succeeds, or (None, None) when unavailable.
    """
    backend, resolved = detect_visqol_backend(visqol_bin)
    if backend != "visqol" or not resolved:
        if progress:
            progress.info("ViSQOL CLI not found; skipping perceptual audio verification")
        return (None, None)

    target_sr = 16000 if speech_mode else 48000
    with tempfile.TemporaryDirectory(prefix="aq_visqol_") as tmpdir:
        ref_wav = os.path.join(tmpdir, "ref.wav")
        dist_wav = os.path.join(tmpdir, "dist.wav")

        for src, dst, stream_map in (
            (ref_path, ref_wav, f"0:{ref_stream_index}"),
            (dist_path, dist_wav, "0:a:0"),
        ):
            dec_cmd = [
                "ffmpeg", "-v", "error", "-y",
                "-t", f"{max_duration:.3f}",
                "-i", src,
                "-map", stream_map,
                "-vn", "-sn", "-dn",
                "-ac", "1",
                "-ar", str(target_sr),
                "-c:a", "pcm_s16le",
                dst,
            ]
            if progress:
                progress.cmd(dec_cmd)
            proc = subprocess.run(dec_cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not os.path.isfile(dst):
                return (None, None)

        vq_cmd = [
            resolved,
            "--reference_file", ref_wav,
            "--degraded_file", dist_wav,
        ]
        if speech_mode:
            vq_cmd.append("--use_speech_mode")
        if progress:
            progress.cmd(vq_cmd)
        proc = subprocess.run(vq_cmd, capture_output=True, text=True, check=False)
        score = parse_visqol_mos((proc.stdout or "") + "\n" + (proc.stderr or ""))
        if score is not None:
            return (score, "visqol_mos")
    return (None, None)
