# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Per-title VMAF convex-hull optimization, binary-search CRF calibration, and ffmpeg command builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import shlex
import subprocess
import tempfile
from typing import Any

from vq.analyze import AnalysisResult, CropBox, _even, pick_effective_resolution
from vq.health import calibrate_target_vmaf
from vq.metrics import measure_perceptual_quality
from vq.probe import MediaInfo, select_sample_windows
from vq.progress import ProgressReporter

QUALITY_TIERS: dict[str, dict[str, float | int]] = {
    "high": {
        "target_vmaf": 96.0,
        "res_ssim": 0.994,
        "p10_ssim": 0.975,
        "crf_delta": -3,
        "bpp_factor": 1.35,
    },
    "balanced": {
        "target_vmaf": 93.5,
        "res_ssim": 0.988,
        "p10_ssim": 0.955,
        "crf_delta": 0,
        "bpp_factor": 1.0,
    },
    "compact": {
        "target_vmaf": 89.0,
        "res_ssim": 0.978,
        "p10_ssim": 0.930,
        "crf_delta": 3,
        "bpp_factor": 0.72,
    },
}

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


@dataclass(frozen=True)
class Recommendation:
    action: str  # "reencode" or "keep"
    quality_tier: str
    base_vmaf: float
    target_vmaf: float
    source_health: float
    codec: str
    encoder: str
    preset: str
    crf: int
    pix_fmt: str
    crop: CropBox | None
    purify_vf: str | None
    width: int
    height: int
    fps: float | None  # None means preserve source fps
    maxrate: int | None
    bufsize: int | None
    audio_action: str  # "copy", "aac", "libopus", "none"
    audio_bitrate: int
    estimated_video_bitrate: int
    estimated_total_bitrate: int
    estimated_size_bytes: int
    savings_percent: float
    trial_calibrated: bool
    trial_score: float | None
    trial_metric: str | None  # "vmaf_neg" or "ssim_approx"
    reasons: list[str]
    ffmpeg_cmd: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["crop"] = self.crop.to_dict() if self.crop else None
        return data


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
    elif audio_action == "aac":
        cmd.extend(["-c:a", "aac", "-b:a", f"{audio_bitrate // 1000}k"])
    elif audio_action == "libopus":
        cmd.extend(["-c:a", "libopus", "-b:a", f"{audio_bitrate // 1000}k"])

    if output_path.lower().endswith(".mp4"):
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(output_path)
    return cmd


def _heuristic_crf(codec: str, quality_tier: str, content_type: str) -> int:
    spec = CODEC_SPECS[codec]
    tier = QUALITY_TIERS[quality_tier]
    crf = int(spec["base_crf"]) + int(tier["crf_delta"])
    if content_type in ("static", "screencast"):
        crf += 2
    elif content_type == "high_motion":
        crf -= 1
    elif content_type == "grainy":
        crf -= 1
    return max(int(spec["min_crf"]), min(int(spec["max_crf"]), crf))


def _estimate_video_bitrate_heuristic(
    width: int,
    height: int,
    fps: float,
    codec: str,
    quality_tier: str,
    analysis: AnalysisResult,
) -> int:
    """Estimate target video bitrate (bps) from resolution, fps, codec, and SI/TI."""
    spec = CODEC_SPECS[codec]
    tier = QUALITY_TIERS[quality_tier]

    bppf = 0.075 * float(spec["efficiency"]) * float(tier["bpp_factor"])
    spatial_mult = 0.68 + min(analysis.si, 120.0) / 120.0 * 0.72
    motion_mult = 0.65 + min(analysis.ti, 30.0) / 30.0 * 0.85
    noise_mult = 1.0 + min(analysis.noise_level, 8.0) * 0.04

    if analysis.content_type == "static":
        motion_mult = 0.25
    elif analysis.content_type == "screencast":
        motion_mult = 0.45

    bps = width * height * fps * bppf * spatial_mult * motion_mult * noise_mult
    return max(64_000, int(round(bps)))


def _choose_audio(media: MediaInfo, codec: str) -> tuple[str, int]:
    if media.audio is None:
        return ("none", 0)
    a = media.audio
    efficient_codecs = {"aac", "opus", "mp3", "vorbis"}
    max_efficient = 96_000 if a.channels <= 1 else (192_000 if a.channels <= 2 else 384_000)

    if codec == "vp9":
        if a.codec in ("opus", "vorbis") and (a.bitrate <= max_efficient or a.bitrate == 0):
            return ("copy", a.bitrate or 128_000)
        target = 64_000 if a.channels <= 1 else (96_000 if a.channels <= 2 else 192_000)
        return ("libopus", target)

    if a.codec in efficient_codecs and 0 < a.bitrate <= max_efficient:
        return ("copy", a.bitrate)

    target = 64_000 if a.channels <= 1 else (128_000 if a.channels <= 2 else 256_000)
    return ("aac", target)


def _compute_vbv(est_video_bps: int, codec: str, enable_vbv: bool) -> tuple[int | None, int | None]:
    if not enable_vbv or not CODEC_SPECS[codec].get("supports_vbv"):
        return (None, None)
    raw_max = max(est_video_bps * 1.6, 300_000)
    # Round up to nearest 50 kbps
    maxrate = int(math.ceil(raw_max / 50_000.0) * 50_000)
    bufsize = maxrate * 2
    return (maxrate, bufsize)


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
        # If clearly upscaled (very high round-trip SSIM), compare with one step up; else compare with native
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
) -> list[tuple[str, float]]:
    """Extract purified lossless active-resolution reference clip(s).

    Applies Reference Purification (deblock/hqdn3d/gradfun) and verified FPS
    deduplication to the reference clip so VMAF-NEG scores clean signal
    preservation rather than rewarding preservation of mosaic or sensor noise.
    """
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
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0",
            "-pix_fmt", "yuv420p",
            ref_path,
        ])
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
) -> tuple[float | None, int | None, str | None]:
    """Encode lossless refs at (cand_w, cand_h, crf) and score end-to-end against native ref."""
    ext = CODEC_SPECS[codec]["default_ext"]
    # Ref is already cropped and deduplicated to ref_fps; only scale if candidate differs
    vf = _build_vf_chain(None, active_w, active_h, cand_w, cand_h, None)
    subsample = 4 if ref_fps >= 48.0 else (2 if ref_fps >= 20.0 else 1)

    scores: list[float] = []
    bitrates: list[float] = []
    metric_name: str | None = None

    for idx, (ref_path, clip_len) in enumerate(refs):
        enc_path = os.path.join(tmpdir, f"enc_{probe_tag}_{idx}{ext}")
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", ref_path, "-an"]
        if vf:
            cmd.extend(["-vf", vf])
        cmd.extend(
            _codec_encode_args(
                codec, encoder, trial_preset, crf, pix_fmt, quiet_encoder=True
            )
        )
        cmd.append(enc_path)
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
        )
        if score is not None:
            scores.append(score)
            metric_name = m_name

    if not scores or not bitrates:
        return (None, None, None)
    return (
        round(sum(scores) / len(scores), 2),
        int(sum(bitrates) / len(bitrates)),
        metric_name,
    )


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
) -> tuple[int, float | None, int | None, str | None]:
    """Binary search for the highest CRF achieving end-to-end score >= target_vmaf."""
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

    # Secant / binary search: converges to optimal CRF in 2-3 probes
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
                # Early bail-out if resolution itself cannot reach target even near min_crf
                if not (crf2 <= lo + 1 and s2 < target_vmaf - 3.0):
                    # Linear interpolation (secant step) toward target_vmaf + 0.3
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


def _convex_hull_calibrate(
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
    """Run per-title convex-hull search over candidate resolutions and CRF values.

    Returns (best_w, best_h, best_crf, best_score, best_bps, metric_name).
    """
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
        progress.bar(label, 0, total_steps, "(extracting lossless refs)")

    with tempfile.TemporaryDirectory(prefix="vq_hull_") as tmpdir:
        refs = _extract_lossless_refs(media, analysis.crop, purify_vf, target_fps, trial_windows, tmpdir)
        if not refs:
            if progress:
                progress.finish_bar()
            w, h = candidates[0]
            return (w, h, initial_crf, None, None, None)

        evaluated: list[tuple[int, int, int, float, int, str]] = []
        for idx, (cand_w, cand_h) in enumerate(candidates, start=1):
            if progress:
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
            )
            if c_score is not None and c_bps is not None and c_metric is not None:
                evaluated.append((cand_w, cand_h, c_crf, c_score, c_bps, c_metric))

        # If none of the lower candidates reached target_vmaf, also test native active resolution
        passing = [e for e in evaluated if e[3] >= target_vmaf - 0.3]
        native = (analysis.active_width, analysis.active_height)
        if not passing and native not in candidates:
            if progress:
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

    if passing:
        # Convex hull winner: lowest bitrate meeting target VMAF!
        return min(passing, key=lambda e: e[4])

    # Fallback: highest quality achieved
    return max(evaluated, key=lambda e: e[3])


def recommend_encoding(
    media: MediaInfo,
    analysis: AnalysisResult,
    *,
    quality_tier: str = "balanced",
    codec: str = "h265",
    preset: str | None = None,
    fast: bool = False,
    output_path: str | None = None,
    min_vmaf: float | None = None,
    vmaf_bin: str | None = None,
    enable_vbv: bool = True,
    enable_purify: bool = True,
    progress: ProgressReporter | None = None,
) -> Recommendation:
    """Compute optimal non-wasteful encoding parameters using health-calibrated VMAF convex hull."""
    if quality_tier not in QUALITY_TIERS:
        raise ValueError(f"Unsupported quality tier: {quality_tier}")
    if codec not in CODEC_SPECS:
        raise ValueError(f"Unsupported codec: {codec}")

    tier = QUALITY_TIERS[quality_tier]
    spec = CODEC_SPECS[codec]
    encoder = str(spec["encoder"])
    chosen_preset = preset or str(spec["preset"])

    base_vmaf = float(tier["target_vmaf"])
    health_score = analysis.health.health_score if analysis.health else 100.0
    if min_vmaf is not None:
        target_vmaf = float(min_vmaf)
    else:
        target_vmaf = calibrate_target_vmaf(base_vmaf, health_score)

    purify_vf = analysis.health.purify_vf if (enable_purify and analysis.health) else None

    # Pick initial effective resolution
    rec_w, rec_h = pick_effective_resolution(
        analysis.active_width,
        analysis.active_height,
        analysis.fft_width,
        analysis.fft_height,
        analysis.roundtrip_ssim,
        ssim_threshold=float(tier["res_ssim"]),
        roundtrip_p10_ssim=analysis.roundtrip_p10_ssim,
        p10_threshold=float(tier["p10_ssim"]),
    )

    # Decide FPS: only reduce if genuine duplicate cadence reduced effective FPS
    target_fps: float | None = None
    if analysis.duplicate_ratio >= 0.30 and analysis.effective_fps < analysis.nominal_fps * 0.92:
        target_fps = analysis.effective_fps

    # Pixel format: promote to 10-bit on h265/av1 for HDR, 10-bit source, or banding/noisy sources
    prefer_10bit = bool(analysis.health and analysis.health.prefer_10bit)
    if codec in ("h265", "av1") and (media.video.bit_depth >= 10 or media.video.is_hdr or prefer_10bit):
        pix_fmt = "yuv420p10le"
    else:
        pix_fmt = "yuv420p"

    crf = _heuristic_crf(codec, quality_tier, analysis.content_type)
    # Slightly relax heuristic CRF when source has significant artifacts/noise
    if health_score < 75.0:
        crf = min(int(spec["max_crf"]), crf + 2)
    trial_calibrated = False
    trial_score: float | None = None
    trial_metric: str | None = None
    est_video_bps: int | None = None

    if not fast and media.duration >= 0.5:
        rec_w, rec_h, crf, trial_score, est_video_bps, trial_metric = _convex_hull_calibrate(
            media,
            analysis,
            tier=tier,
            target_vmaf=target_vmaf,
            codec=codec,
            encoder=encoder,
            initial_crf=crf,
            purify_vf=purify_vf,
            target_fps=target_fps,
            pix_fmt=pix_fmt,
            vmaf_bin=vmaf_bin,
            progress=progress,
        )
        if trial_score is not None and est_video_bps is not None:
            trial_calibrated = True
            # Trial uses superfast preset; medium/slow presets typically save ~12-15% more bits at same CRF
            if codec in ("h265", "h264") and chosen_preset in ("medium", "slow", "slower", "veryslow"):
                est_video_bps = int(est_video_bps * 0.88)

    vf = _build_vf_chain(
        analysis.crop,
        analysis.active_width,
        analysis.active_height,
        rec_w,
        rec_h,
        target_fps,
        purify_vf=purify_vf,
    )

    eff_fps_num = target_fps if target_fps is not None else analysis.nominal_fps
    if est_video_bps is None:
        est_video_bps = _estimate_video_bitrate_heuristic(
            rec_w, rec_h, eff_fps_num, codec, quality_tier, analysis
        )

    maxrate, bufsize = _compute_vbv(est_video_bps, codec, enable_vbv)
    audio_action, audio_bps = _choose_audio(media, codec)
    est_total_bps = est_video_bps + audio_bps

    if media.duration > 0:
        est_size_bytes = int((est_total_bps * media.duration) / 8.0)
    else:
        est_size_bytes = media.size_bytes

    if media.size_bytes > 0:
        savings_pct = ((media.size_bytes - est_size_bytes) / float(media.size_bytes)) * 100.0
    else:
        savings_pct = 0.0

    reasons: list[str] = []
    structural_change = False

    if analysis.crop is not None:
        structural_change = True
        reasons.append(
            f"Crop black bars: {analysis.source_width}x{analysis.source_height} -> "
            f"{analysis.crop.width}x{analysis.crop.height}"
        )

    if purify_vf:
        reasons.append(
            f"Purify source defects (health {health_score:.0f}/100): {purify_vf}"
        )

    if target_vmaf < base_vmaf - 0.1 and min_vmaf is None:
        reasons.append(
            f"Calibrate target VMAF {base_vmaf:.1f} -> {target_vmaf:.1f} (avoid spending bits on source artifacts)"
        )

    if prefer_10bit and pix_fmt == "yuv420p10le" and media.video.bit_depth < 10:
        reasons.append("Promote to 10-bit (yuv420p10le) to prevent banding and improve compression efficiency")

    if rec_w < analysis.active_width or rec_h < analysis.active_height:
        structural_change = True
        reasons.append(
            f"Downscale to effective detail: {analysis.active_width}x{analysis.active_height} -> "
            f"{rec_w}x{rec_h}"
        )

    if target_fps is not None:
        structural_change = True
        reasons.append(
            f"Reduce frame rate: {analysis.nominal_fps:.2f} -> {target_fps:.2f} fps "
            f"({analysis.duplicate_ratio * 100:.0f}% duplicate frames)"
        )

    if savings_pct >= 10.0:
        reasons.append(f"Estimated size reduction: {savings_pct:.1f}%")

    if savings_pct < 0.0 and analysis.crop is None:
        action = "keep"
        reasons.append(
            "Re-encoding at target quality would increase file size; keeping source to avoid wasting bytes"
        )
    elif not structural_change and savings_pct < 10.0:
        action = "keep"
        reasons.append(
            "Source is already efficiently encoded; re-encoding saves <10% and risks generation loss"
        )
    else:
        action = "reencode"

    if output_path is None:
        stem, _ = os.path.splitext(media.path)
        output_path = f"{stem}.optimized{spec['default_ext']}"

    ff_args = build_ffmpeg_args(
        media.path,
        output_path,
        codec=codec,
        encoder=encoder,
        preset=chosen_preset,
        crf=crf,
        pix_fmt=pix_fmt,
        vf=vf,
        audio_action=audio_action,
        audio_bitrate=audio_bps,
        maxrate=maxrate,
        bufsize=bufsize,
    )

    return Recommendation(
        action=action,
        quality_tier=quality_tier,
        base_vmaf=base_vmaf,
        target_vmaf=target_vmaf,
        source_health=health_score,
        codec=codec,
        encoder=encoder,
        preset=chosen_preset,
        crf=crf,
        pix_fmt=pix_fmt,
        crop=analysis.crop,
        purify_vf=purify_vf,
        width=rec_w,
        height=rec_h,
        fps=target_fps,
        maxrate=maxrate,
        bufsize=bufsize,
        audio_action=audio_action,
        audio_bitrate=audio_bps,
        estimated_video_bitrate=est_video_bps,
        estimated_total_bitrate=est_total_bps,
        estimated_size_bytes=est_size_bytes,
        savings_percent=round(savings_pct, 1),
        trial_calibrated=trial_calibrated,
        trial_score=trial_score,
        trial_metric=trial_metric,
        reasons=reasons,
        ffmpeg_cmd=shlex.join(ff_args),
    )
