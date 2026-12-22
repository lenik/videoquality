# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Perceptual video quality scoring via libvmaf, standalone Netflix vmaf CLI, or SSIM fallback."""

from __future__ import annotations

from functools import lru_cache
import json
import math
import os
import re
import shutil
import subprocess
import tempfile

_SSIM_ALL_RE = re.compile(r"All:([0-9]+\.[0-9]+)")
_VMAF_SCORE_RE = re.compile(r"VMAF score:\s*([0-9]+(?:\.[0-9]+)?)")


@lru_cache(maxsize=4)
def ffmpeg_has_libvmaf() -> bool:
    """Return True if the installed ffmpeg supports the libvmaf filter."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return " libvmaf " in proc.stdout


def find_vmaf_binary(explicit_path: str | None = None) -> str | None:
    """Locate standalone Netflix vmaf CLI binary if installed."""
    candidates: list[str | None] = [
        explicit_path,
        os.environ.get("VMAF_BIN"),
        shutil.which("vmaf"),
        "/usr/local/bin/vmaf",
        os.path.expanduser("~/.local/bin/vmaf"),
        "/tmp/vq-tools/vmaf",
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def detect_metric_backend(vmaf_bin: str | None = None) -> tuple[str, str | None]:
    """Return (backend_name, resolved_vmaf_bin): 'libvmaf', 'vmaf', or 'ssim'."""
    if ffmpeg_has_libvmaf():
        return ("libvmaf", None)
    found = find_vmaf_binary(vmaf_bin)
    if found:
        return ("vmaf", found)
    return ("ssim", None)


def ssim_to_vmaf_approx(ssim: float) -> float:
    """Map SSIM (0..1) to an approximate VMAF-like 0..100 score when VMAF is unavailable."""
    s = max(0.0, min(0.999999, float(ssim)))
    # Empirical monotonic mapping: SSIM 0.99 -> ~96, 0.98 -> ~93.5, 0.96 -> ~89, 0.92 -> ~80
    db = -10.0 * math.log10(max(1e-6, 1.0 - s))
    score = 100.0 * (1.0 - math.exp(-0.155 * db))
    return round(max(0.0, min(100.0, score)), 2)


def _vmaf_model_for_height(ref_h: int) -> str:
    # Prefer NEG (No Enhancement Gain) model so removing sharpening/ringing/noise is not penalized
    return "version=vmaf_4k_v0.6.1" if ref_h >= 2160 else "version=vmaf_v0.6.1neg"


def _compose_ref_vf(
    crop_vf: str | None,
    purify_vf: str | None,
    fps_s: str | None,
    extra: list[str],
) -> str:
    """Build reference filter chain (deblock runs before crop to preserve 8x8 DCT grid)."""
    parts: list[str] = []
    pre_crop: list[str] = []
    post_crop: list[str] = []
    if purify_vf:
        for flt in purify_vf.split(","):
            flt = flt.strip()
            if not flt:
                continue
            if flt.startswith("deblock"):
                pre_crop.append(flt)
            else:
                post_crop.append(flt)
    parts.extend(pre_crop)
    if crop_vf:
        parts.append(crop_vf)
    parts.extend(post_crop)
    if fps_s:
        parts.append(f"fps={fps_s}")
    parts.extend(extra)
    return ",".join(parts)


def measure_vmaf_libvmaf(
    ref_path: str,
    dist_path: str,
    ref_w: int,
    ref_h: int,
    ref_fps: float,
    *,
    crop_vf: str | None = None,
    purify_vf: str | None = None,
    align_fps: bool = False,
    subsample: int = 3,
    progress: object | None = None,
) -> float | None:
    """Measure VMAF via ffmpeg's built-in libvmaf filter."""
    fps_s = f"{ref_fps:.4f}".rstrip("0").rstrip(".") if align_fps else None
    ref_chain = _compose_ref_vf(crop_vf, purify_vf, fps_s, ["format=yuv420p", "setpts=PTS-STARTPTS"])
    dist_parts = [f"scale={ref_w}:{ref_h}:flags=bicubic"]
    if fps_s:
        dist_parts.append(f"fps={fps_s}")
    dist_parts.extend(["format=yuv420p", "setpts=PTS-STARTPTS"])
    dist_chain = ",".join(dist_parts)
    model = _vmaf_model_for_height(ref_h)
    threads = max(1, os.cpu_count() or 4)
    lavfi = (
        f"[0:v]{dist_chain}[dist];"
        f"[1:v]{ref_chain}[ref];"
        f"[dist][ref]libvmaf=model={model}:n_threads={threads}:n_subsample={max(1, subsample)}"
    )
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", dist_path, "-i", ref_path, "-an", "-sn", "-dn", "-lavfi", lavfi, "-f", "null", "-"]
    if progress is not None and hasattr(progress, "cmd"):
        progress.cmd(cmd)  # type: ignore[attr-defined]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    matches = _VMAF_SCORE_RE.findall(proc.stderr)
    return round(float(matches[-1]), 2) if matches else None


def measure_vmaf_cli(
    vmaf_bin: str,
    ref_path: str,
    dist_path: str,
    ref_w: int,
    ref_h: int,
    ref_fps: float,
    *,
    crop_vf: str | None = None,
    purify_vf: str | None = None,
    align_fps: bool = False,
    subsample: int = 3,
    progress: object | None = None,
) -> float | None:
    """Measure exact Netflix VMAF (NEG) via standalone vmaf CLI fed by two Y4M FIFOs."""
    fps_s = f"{ref_fps:.4f}".rstrip("0").rstrip(".") if align_fps else None
    ref_vf = _compose_ref_vf(crop_vf, purify_vf, fps_s, ["format=yuv420p"])
    dist_parts = [f"scale={ref_w}:{ref_h}:flags=bicubic"]
    if fps_s:
        dist_parts.append(f"fps={fps_s}")
    dist_parts.append("format=yuv420p")
    dist_vf = ",".join(dist_parts)
    model = _vmaf_model_for_height(ref_h)
    threads = max(1, os.cpu_count() or 4)

    with tempfile.TemporaryDirectory(prefix="vq_vmaf_") as td:
        ref_fifo = os.path.join(td, "ref.y4m")
        dist_fifo = os.path.join(td, "dist.y4m")
        out_json = os.path.join(td, "vmaf.json")
        os.mkfifo(ref_fifo)
        os.mkfifo(dist_fifo)

        ref_cmd = ["ffmpeg", "-v", "error", "-y", "-i", ref_path, "-an", "-sn", "-dn", "-vf", ref_vf, "-f", "yuv4mpegpipe", ref_fifo]
        dist_cmd = ["ffmpeg", "-v", "error", "-y", "-i", dist_path, "-an", "-sn", "-dn", "-vf", dist_vf, "-f", "yuv4mpegpipe", dist_fifo]
        vmaf_cmd = [
            vmaf_bin,
            "-r", ref_fifo,
            "-d", dist_fifo,
            "--model", model,
            "--threads", str(threads),
            "--subsample", str(max(1, subsample)),
            "--json",
            "-o", out_json,
            "--quiet",
        ]
        if progress is not None and hasattr(progress, "cmd"):
            progress.cmd(vmaf_cmd)  # type: ignore[attr-defined]
        p_ref = subprocess.Popen(
            ref_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        p_dist = subprocess.Popen(
            dist_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            p_vmaf = subprocess.run(
                vmaf_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            for p in (p_ref, p_dist):
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

        if p_vmaf.returncode != 0 or not os.path.isfile(out_json):
            return None
        try:
            with open(out_json, encoding="utf-8") as fh:
                data = json.load(fh)
            return round(float(data["pooled_metrics"]["vmaf"]["mean"]), 2)
        except (OSError, KeyError, ValueError, TypeError):
            return None


def measure_ssim_score(
    ref_path: str,
    dist_path: str,
    ref_w: int,
    ref_h: int,
    ref_fps: float,
    *,
    crop_vf: str | None = None,
    purify_vf: str | None = None,
    align_fps: bool = False,
    progress: object | None = None,
) -> float | None:
    """Measure end-to-end SSIM (upscaling distorted back to reference resolution) and map to 0..100."""
    fps_s = f"{ref_fps:.4f}".rstrip("0").rstrip(".") if align_fps else None
    ref_chain = _compose_ref_vf(crop_vf, purify_vf, fps_s, ["format=yuv420p", "setpts=PTS-STARTPTS"])
    dist_parts = [f"scale={ref_w}:{ref_h}:flags=bicubic"]
    if fps_s:
        dist_parts.append(f"fps={fps_s}")
    dist_parts.extend(["format=yuv420p", "setpts=PTS-STARTPTS"])
    lavfi = f"[0:v]{','.join(dist_parts)}[dist];[1:v]{ref_chain}[ref];[dist][ref]ssim"
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", dist_path, "-i", ref_path, "-an", "-sn", "-dn", "-lavfi", lavfi, "-f", "null", "-"]
    if progress is not None and hasattr(progress, "cmd"):
        progress.cmd(cmd)  # type: ignore[attr-defined]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    matches = _SSIM_ALL_RE.findall(proc.stderr)
    if not matches:
        return None
    return ssim_to_vmaf_approx(float(matches[-1]))


def measure_perceptual_quality(
    ref_path: str,
    dist_path: str,
    ref_w: int,
    ref_h: int,
    ref_fps: float,
    *,
    crop_vf: str | None = None,
    purify_vf: str | None = None,
    align_fps: bool = False,
    vmaf_bin: str | None = None,
    subsample: int = 3,
    progress: object | None = None,
) -> tuple[float | None, str]:
    """Measure end-to-end perceptual quality (0..100 VMAF-NEG or SSIM-mapped fallback).

    Returns (score, metric_name) where metric_name is 'vmaf_neg' or 'ssim_approx'.
    """
    backend, resolved_bin = detect_metric_backend(vmaf_bin)
    if backend == "libvmaf":
        score = measure_vmaf_libvmaf(
            ref_path, dist_path, ref_w, ref_h, ref_fps,
            crop_vf=crop_vf, purify_vf=purify_vf, align_fps=align_fps, subsample=subsample,
            progress=progress,
        )
        if score is not None:
            return (score, "vmaf_neg")
    elif backend == "vmaf" and resolved_bin:
        score = measure_vmaf_cli(
            resolved_bin, ref_path, dist_path, ref_w, ref_h, ref_fps,
            crop_vf=crop_vf, purify_vf=purify_vf, align_fps=align_fps, subsample=subsample,
            progress=progress,
        )
        if score is not None:
            return (score, "vmaf_neg")

    score = measure_ssim_score(
        ref_path, dist_path, ref_w, ref_h, ref_fps,
        crop_vf=crop_vf, purify_vf=purify_vf, align_fps=align_fps,
        progress=progress,
    )
    return (score, "ssim_approx")
