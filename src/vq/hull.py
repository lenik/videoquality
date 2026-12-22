# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Per-title VMAF convex-hull trial calibration and ffmpeg argument builders."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from typing import Any

from vq.analyze import AnalysisResult, CropBox, _even, pick_effective_resolution
from vq.metrics import detect_metric_backend, measure_perceptual_quality
from vq.probe import MediaInfo, select_sample_windows
from vq.progress import ProgressReporter

CODEC_SPECS: dict[str, dict[str, Any]] = {
    "h265": {
        "encoder": "libx265",
        "preset": "medium",
        "trial_preset": "superfast",
        "base_crf": 23,
        "min_crf": 14,
        "max_crf": 34,
        "efficiency": 0.65,
        "default_ext": ".mp4",
        "supports_vbv": True,
    },
    "h264": {
        "encoder": "libx264",
        "preset": "slow",
        "trial_preset": "superfast",
        "base_crf": 20,
        "min_crf": 14,
        "max_crf": 30,
        "efficiency": 1.00,
        "default_ext": ".mp4",
        "supports_vbv": True,
    },
    "av1": {
        "encoder": "libsvtav1",
        "preset": "6",
        "trial_preset": "8",
        "base_crf": 28,
        "min_crf": 18,
        "max_crf": 44,
        "efficiency": 0.55,
        "default_ext": ".mkv",
        "supports_vbv": False,
    },
    "vp9": {
        "encoder": "libvpx-vp9",
        "preset": "good",
        "trial_preset": "realtime",
        "base_crf": 30,
        "min_crf": 18,
        "max_crf": 44,
        "efficiency": 0.68,
        "default_ext": ".webm",
        "supports_vbv": True,
    },
}


def _build_vf_chain(
    crop: CropBox | None,
    active_w: int,
    active_h: int,
    target_w: int,
    target_h: int,
    target_fps: float | None,
    purify_vf: str | None = None,
) -> str | None:
    """Build ordered ffmpeg -vf chain: deblock -> crop -> denoise/deband -> scale -> fps."""
    filters: list[str] = []
    post_crop_purify: list[str] = []
    if purify_vf:
        for flt in purify_vf.split(","):
            flt = flt.strip()
            if not flt:
                continue
            # Deblock must run before crop so 8x8 DCT block boundaries stay aligned
            if flt.startswith("deblock"):
                filters.append(flt)
            else:
                post_crop_purify.append(flt)
    if crop is not None:
        filters.append(crop.ffmpeg_filter)
    filters.extend(post_crop_purify)
    if target_w != active_w or target_h != active_h:
        filters.append(f"scale={target_w}:{target_h}:flags=lanczos")
    if target_fps is not None:
        fps_str = f"{target_fps:.3f}".rstrip("0").rstrip(".")
        filters.append(f"fps={fps_str}")
    return ",".join(filters) if filters else None


def _codec_encode_args(
    codec: str,
    encoder: str,
    preset: str,
    crf: int,
    pix_fmt: str,
    *,
    maxrate: int | None = None,
    bufsize: int | None = None,
    quiet_encoder: bool = False,
) -> list[str]:
    args = ["-c:v", encoder, "-pix_fmt", pix_fmt]
    if codec == "h264":
        args.extend(["-preset", preset, "-crf", str(crf)])
    elif codec == "h265":
        args.extend(["-preset", preset, "-crf", str(crf), "-tag:v", "hvc1"])
        if quiet_encoder:
            args.extend(["-x265-params", "log-level=error"])
    elif codec == "av1":
        args.extend(["-preset", preset, "-crf", str(crf)])
    elif codec == "vp9":
        args.extend(["-b:v", "0", "-crf", str(crf), "-deadline", preset])

    if maxrate and bufsize and CODEC_SPECS[codec].get("supports_vbv"):
        args.extend(["-maxrate", f"{maxrate // 1000}k", "-bufsize", f"{bufsize // 1000}k"])
    return args


def build_ffmpeg_args(
    input_path: str,
    output_path: str,
    *,
    codec: str,
    encoder: str,
    preset: str,
    crf: int,
    pix_fmt: str,
    vf: str | None,
    audio_action: str,
    audio_bitrate: int,
    audio_channels: int | None = None,
    audio_sample_rate: int | None = None,
    audio_af: str | None = None,
    audio_application: str | None = None,
    audio_vbr_quality: int | None = None,
    maxrate: int | None = None,
    bufsize: int | None = None,
) -> list[str]:
    """Build the full ffmpeg argument list for transcoding."""
    cmd = ["ffmpeg", "-hide_banner", "-y", "-i", input_path]
    if vf:
        cmd.extend(["-vf", vf])
    cmd.extend(
        _codec_encode_args(
            codec,
            encoder,
            preset,
            crf,
            pix_fmt,
            maxrate=maxrate,
            bufsize=bufsize,
        )
    )

    if audio_action == "none":
        cmd.append("-an")
    elif audio_action == "copy":
        cmd.extend(["-c:a", "copy"])
    elif audio_action in ("aac", "libopus", "libmp3lame", "flac"):
        if audio_af:
            cmd.extend(["-af", audio_af])
        cmd.extend(["-c:a", audio_action])
        if audio_action == "libopus" and audio_application:
            cmd.extend(["-application", audio_application])
        if audio_action == "libmp3lame" and audio_vbr_quality is not None:
            cmd.extend(["-q:a", str(audio_vbr_quality)])
        elif audio_action != "flac" and audio_bitrate > 0:
            cmd.extend(["-b:a", f"{audio_bitrate // 1000}k"])
        if audio_channels is not None and audio_channels > 0:
            cmd.extend(["-ac", str(audio_channels)])
        if audio_sample_rate is not None and audio_sample_rate > 0:
            cmd.extend(["-ar", str(audio_sample_rate)])

    if output_path.lower().endswith(".mp4"):
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(output_path)
    return cmd


def _candidate_resolutions(
    analysis: AnalysisResult,
    tier: dict[str, float | int],
) -> list[tuple[int, int]]:
    """Build 1-2 plausible (width, height) candidates for convex-hull VMAF search."""
    active_w, active_h = analysis.active_width, analysis.active_height
    aspect = active_w / float(active_h)

    eff_w, eff_h = pick_effective_resolution(
        active_w,
        active_h,
        analysis.fft_width,
        analysis.fft_height,
        analysis.roundtrip_ssim,
        ssim_threshold=float(tier["res_ssim"]),
        roundtrip_p10_ssim=analysis.roundtrip_p10_ssim,
        p10_threshold=float(tier["p10_ssim"]),
    )

    candidates: list[tuple[int, int]] = []
    if eff_h < active_h:
        candidates.append((eff_w, eff_h))
        if (
            analysis.roundtrip_ssim.get(eff_h, 0.0) >= 0.994
            and analysis.roundtrip_p10_ssim.get(eff_h, 0.0) >= 0.980
        ):
            higher = sorted(h for h in analysis.roundtrip_ssim if h > eff_h and h < active_h)
            if higher:
                h2 = higher[0]
                candidates.append((min(active_w, _even(int(round(h2 * aspect)))), h2))
            else:
                candidates.append((active_w, active_h))
        else:
            candidates.append((active_w, active_h))
    else:
        candidates.append((active_w, active_h))

    seen: set[tuple[int, int]] = set()
    uniq: list[tuple[int, int]] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def _extract_lossless_refs(
    media: MediaInfo,
    crop: CropBox | None,
    purify_vf: str | None,
    target_fps: float | None,
    windows: list[tuple[float, float]],
    tmpdir: str,
    progress: ProgressReporter | None = None,
) -> list[tuple[str, float]]:
    """Extract purified lossless active-resolution reference clip(s)."""
    refs: list[tuple[str, float]] = []
    ref_vf = _build_vf_chain(
        crop,
        media.video.width,
        media.video.height,
        media.video.width,
        media.video.height,
        target_fps,
        purify_vf=purify_vf,
    )

    for idx, (start, length) in enumerate(windows):
        clip_len = min(length, 1.2)
        ref_path = os.path.join(tmpdir, f"ref_{idx}.mkv")
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{start:.3f}", "-t", f"{clip_len:.3f}",
            "-i", media.path,
        ]
        if ref_vf:
            cmd.extend(["-vf", ref_vf])
        cmd.extend([
            "-an", "-sn", "-dn",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0",
            "-pix_fmt", "yuv420p",
            ref_path,
        ])
        if progress:
            progress.cmd(cmd)
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and os.path.isfile(ref_path):
            refs.append((ref_path, clip_len))
    return refs


def _eval_candidate_crf(
    refs: list[tuple[str, float]],
    *,
    active_w: int,
    active_h: int,
    ref_fps: float,
    cand_w: int,
    cand_h: int,
    codec: str,
    encoder: str,
    trial_preset: str,
    crf: int,
    pix_fmt: str,
    tmpdir: str,
    probe_tag: str,
    vmaf_bin: str | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[float | None, int | None, str | None]:
    """Encode lossless refs at (cand_w, cand_h, crf) and score end-to-end against native ref."""
    t0 = time.perf_counter()
    ext = CODEC_SPECS[codec]["default_ext"]
    vf = _build_vf_chain(None, active_w, active_h, cand_w, cand_h, None)
    subsample = 4 if ref_fps >= 48.0 else (2 if ref_fps >= 20.0 else 1)

    scores: list[float] = []
    bitrates: list[float] = []
    metric_name: str | None = None

    for idx, (ref_path, clip_len) in enumerate(refs):
        enc_path = os.path.join(tmpdir, f"enc_{probe_tag}_{idx}{ext}")
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", ref_path, "-an", "-sn", "-dn"]
        if vf:
            cmd.extend(["-vf", vf])
        cmd.extend(
            _codec_encode_args(
                codec, encoder, trial_preset, crf, pix_fmt, quiet_encoder=True
            )
        )
        cmd.append(enc_path)
        if progress:
            progress.cmd(cmd)
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0 or not os.path.isfile(enc_path):
            continue

        enc_bytes = os.path.getsize(enc_path)
        if clip_len > 0:
            bitrates.append((enc_bytes * 8.0) / clip_len)

        score, m_name = measure_perceptual_quality(
            ref_path,
            enc_path,
            active_w,
            active_h,
            ref_fps,
            crop_vf=None,
            align_fps=False,
            vmaf_bin=vmaf_bin,
            subsample=subsample,
            progress=progress,
        )
        if score is not None:
            scores.append(score)
            metric_name = m_name

    if not scores or not bitrates:
        return (None, None, None)
    avg_score = round(sum(scores) / len(scores), 2)
    avg_bps = int(sum(bitrates) / len(bitrates))
    if progress:
        m_lbl = "VMAF-NEG" if metric_name == "vmaf_neg" else "SSIM-est"
        progress.detail(
            f"trial {cand_w}x{cand_h} crf={crf} -> {m_lbl} {avg_score:.2f}, "
            f"{avg_bps / 1_000_000:.2f} Mbps ({time.perf_counter() - t0:.1f}s)"
        )
    return (avg_score, avg_bps, metric_name)


def _search_crf_for_candidate(
    refs: list[tuple[str, float]],
    *,
    active_w: int,
    active_h: int,
    ref_fps: float,
    cand_w: int,
    cand_h: int,
    codec: str,
    encoder: str,
    initial_crf: int,
    target_vmaf: float,
    pix_fmt: str,
    tmpdir: str,
    vmaf_bin: str | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[int, float | None, int | None, str | None]:
    """Secant/binary search for the highest CRF achieving end-to-end score >= target_vmaf."""
    spec = CODEC_SPECS[codec]
    lo = int(spec["min_crf"])
    hi = int(spec["max_crf"])
    trial_preset = str(spec["trial_preset"])

    best_passing: tuple[int, float, int, str] | None = None
    best_overall: tuple[int, float, int, str] | None = None
    tested: dict[int, tuple[float | None, int | None, str | None]] = {}

    def _probe(crf: int) -> tuple[float | None, int | None, str | None]:
        nonlocal best_passing, best_overall
        if crf in tested:
            return tested[crf]
        res = _eval_candidate_crf(
            refs,
            active_w=active_w,
            active_h=active_h,
            ref_fps=ref_fps,
            cand_w=cand_w,
            cand_h=cand_h,
            codec=codec,
            encoder=encoder,
            trial_preset=trial_preset,
            crf=crf,
            pix_fmt=pix_fmt,
            tmpdir=tmpdir,
            probe_tag=f"{cand_w}x{cand_h}_c{crf}",
            vmaf_bin=vmaf_bin,
            progress=progress,
        )
        tested[crf] = res
        score, bps, m_name = res
        if score is not None and bps is not None and m_name is not None:
            if best_overall is None or score > best_overall[1]:
                best_overall = (crf, score, bps, m_name)
            if score >= target_vmaf - 0.25:
                if best_passing is None or crf > best_passing[0]:
                    best_passing = (crf, score, bps, m_name)
        return res

    crf1 = max(lo, min(hi, initial_crf))
    s1, b1, _ = _probe(crf1)
    if s1 is None or b1 is None:
        return (initial_crf, None, None, None)

    if not (target_vmaf <= s1 <= target_vmaf + 0.8):
        if s1 >= target_vmaf:
            step = 4 if (s1 - target_vmaf) >= 2.0 else 2
            crf2 = min(hi, crf1 + step)
        else:
            step = 5 if (target_vmaf - s1) >= 4.0 else 3
            crf2 = max(lo, crf1 - step)

        if crf2 != crf1:
            s2, b2, _ = _probe(crf2)
            if s2 is not None and b2 is not None and not (target_vmaf <= s2 <= target_vmaf + 0.8):
                if not (crf2 <= lo + 1 and s2 < target_vmaf - 3.0):
                    if abs(s2 - s1) >= 0.2:
                        slope = (s2 - s1) / float(crf2 - crf1)
                        est_crf = int(round(crf1 + ((target_vmaf + 0.3) - s1) / slope))
                    else:
                        est_crf = (crf1 + crf2) // 2
                    crf3 = max(lo, min(hi, est_crf))
                    if crf3 not in tested:
                        _probe(crf3)

    winner = best_passing if best_passing is not None else best_overall
    if winner is None:
        return (initial_crf, None, None, None)
    return winner


def convex_hull_calibrate(
    media: MediaInfo,
    analysis: AnalysisResult,
    *,
    tier: dict[str, float | int],
    target_vmaf: float,
    codec: str,
    encoder: str,
    initial_crf: int,
    purify_vf: str | None,
    target_fps: float | None,
    pix_fmt: str,
    vmaf_bin: str | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[int, int, int, float | None, int | None, str | None]:
    """Run per-title convex-hull search over candidate resolutions and CRF values."""
    candidates = _candidate_resolutions(analysis, tier)
    all_windows = select_sample_windows(media.duration, num_samples=3, sample_duration=1.2)
    if media.duration <= 12.0 or len(all_windows) == 1:
        trial_windows = [all_windows[len(all_windows) // 2]]
    else:
        trial_windows = [all_windows[0], all_windows[-1]]

    ref_fps = target_fps if target_fps is not None else media.video.fps
    label = f"Calibrating {os.path.basename(media.path)}"
    total_steps = len(candidates) + 1

    if progress:
        backend, resolved = detect_metric_backend(vmaf_bin)
        b_desc = f"{backend} ({resolved})" if resolved else backend
        cands_str = ", ".join(f"{w}x{h}" for w, h in candidates)
        progress.info(
            f"Convex-hull calibration: target={target_vmaf:.1f}, codec={codec} ({encoder}), "
            f"candidates=[{cands_str}], metric={b_desc}"
        )
        progress.bar(label, 0, total_steps, "(extracting lossless refs)")

    with tempfile.TemporaryDirectory(prefix="vq_hull_") as tmpdir:
        t_ref = time.perf_counter()
        refs = _extract_lossless_refs(
            media, analysis.crop, purify_vf, target_fps, trial_windows, tmpdir, progress=progress
        )
        if progress:
            progress.info(f"Extracted {len(refs)} lossless reference clip(s) ({time.perf_counter() - t_ref:.1f}s)")
        if not refs:
            if progress:
                progress.finish_bar()
            w, h = candidates[0]
            return (w, h, initial_crf, None, None, None)

        evaluated: list[tuple[int, int, int, float, int, str]] = []
        for idx, (cand_w, cand_h) in enumerate(candidates, start=1):
            if progress:
                progress.info(f"Searching CRF for candidate {cand_w}x{cand_h} (target {target_vmaf:.1f})...")
                progress.bar(label, idx, total_steps, f"({cand_w}x{cand_h} target VMAF {target_vmaf:.1f})")
            c_crf, c_score, c_bps, c_metric = _search_crf_for_candidate(
                refs,
                active_w=analysis.active_width,
                active_h=analysis.active_height,
                ref_fps=ref_fps,
                cand_w=cand_w,
                cand_h=cand_h,
                codec=codec,
                encoder=encoder,
                initial_crf=initial_crf,
                target_vmaf=target_vmaf,
                pix_fmt=pix_fmt,
                tmpdir=tmpdir,
                vmaf_bin=vmaf_bin,
                progress=progress,
            )
            if c_score is not None and c_bps is not None and c_metric is not None:
                evaluated.append((cand_w, cand_h, c_crf, c_score, c_bps, c_metric))

        passing = [e for e in evaluated if e[3] >= target_vmaf - 0.3]
        native = (analysis.active_width, analysis.active_height)
        if not passing and native not in candidates:
            if progress:
                progress.info(f"No lower candidate passed target; testing native {native[0]}x{native[1]}...")
                progress.bar(label, total_steps, total_steps, f"(native {native[0]}x{native[1]})")
            c_crf, c_score, c_bps, c_metric = _search_crf_for_candidate(
                refs,
                active_w=analysis.active_width,
                active_h=analysis.active_height,
                ref_fps=ref_fps,
                cand_w=native[0],
                cand_h=native[1],
                codec=codec,
                encoder=encoder,
                initial_crf=initial_crf,
                target_vmaf=target_vmaf,
                pix_fmt=pix_fmt,
                tmpdir=tmpdir,
                vmaf_bin=vmaf_bin,
                progress=progress,
            )
            if c_score is not None and c_bps is not None and c_metric is not None:
                evaluated.append((native[0], native[1], c_crf, c_score, c_bps, c_metric))
                if c_score >= target_vmaf - 0.3:
                    passing.append((native[0], native[1], c_crf, c_score, c_bps, c_metric))

    if progress:
        progress.bar(label, total_steps, total_steps, "(done)")
        progress.finish_bar()

    if not evaluated:
        w, h = candidates[0]
        return (w, h, initial_crf, None, None, None)

    winner = min(passing, key=lambda e: e[4]) if passing else max(evaluated, key=lambda e: e[3])
    if progress:
        progress.info(
            f"Selected {winner[0]}x{winner[1]} crf={winner[2]} "
            f"(score {winner[3]:.2f}, est {winner[4] / 1_000_000:.2f} Mbps)"
        )
    return winner
