# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation runners for eval-vmaf: direct comparison, video benchmark, and A/B purify suite."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

from vq.analyze import analyze_video
from vq.encode import transcode_video
from vq.metrics import measure_perceptual_quality
from vq.probe import probe_video
from vq.progress import ProgressReporter
from vq.recommend import CODEC_SPECS, QUALITY_TIERS, recommend_encoding

DEFAULT_SUITE = (
    "bbb_1080p_10s.mp4",
    "bbb_fake_1080p.mp4",
    "bbb_fake_60fps.mp4",
    "bbb_letterbox.mp4",
    "worker_zone_15s.mp4",
    "talking_head_15s.mp4",
    "people_15s.mp4",
)

AB_SUITE = (
    ("CLEAN", "clean_master_720p.mp4"),
    ("MOSAIC", "dirty_mosaic.mp4"),
    ("SNOW", "dirty_snow.mp4"),
    ("BANDING", "dirty_banding.mp4"),
)


def run_compare_mode(
    ref_path: Path,
    dist_paths: list[Path],
    args: argparse.Namespace,
    vmaf_bin: str | None,
    progress: ProgressReporter,
) -> list[dict[str, Any]]:
    """Measure VMAF-NEG directly between a reference video and one or more distorted videos."""
    for p in [ref_path, *dist_paths]:
        if not p.is_file():
            sys.stderr.write(f"eval-vmaf: error: file not found: {p}\n")
            raise SystemExit(1)

    ref_media = probe_video(str(ref_path), progress=progress)
    ref_w = ref_media.video.width
    ref_h = ref_media.video.height
    ref_fps = ref_media.video.fps
    ref_kb = ref_media.size_bytes / 1024.0

    eval_w, eval_h = ref_w, ref_h
    if args.crop and args.crop.startswith("crop="):
        parts = args.crop.split("=", 1)[1].split(":")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            eval_w, eval_h = int(parts[0]), int(parts[1])

    if not args.json_output:
        print(
            f"Reference: {ref_path} ({ref_w}x{ref_h}@{ref_fps:.2f} fps, {ref_kb:.0f} KB)",
            flush=True,
        )
        header = (
            f"{'DISTORTED':<28} {'RES@FPS':<15} {'REF_KB':>8} {'DIST_KB':>8} "
            f"{'SAV%':>7} {'METRIC':<11} {'SCORE':>7} {'TIME':>6}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)

    rows: list[dict[str, Any]] = []
    for dist_path in dist_paths:
        t0 = time.perf_counter()
        dist_media = probe_video(str(dist_path), progress=progress)
        fps_diff = abs(dist_media.video.fps - ref_fps) / max(ref_fps, 1.0)
        align_fps = bool(args.align_fps or fps_diff > 0.05)
        subsample = args.subsample if args.subsample is not None else (3 if ref_fps >= 48.0 else 2)

        progress.info(
            f"Scoring {dist_path.name} ({dist_media.video.width}x{dist_media.video.height}@"
            f"{dist_media.video.fps:.2f}) vs {ref_path.name} (subsample={subsample}, align_fps={align_fps})"
        )
        score, metric = measure_perceptual_quality(
            str(ref_path),
            str(dist_path),
            eval_w,
            eval_h,
            ref_fps,
            crop_vf=args.crop,
            purify_vf=args.purify,
            align_fps=align_fps,
            vmaf_bin=vmaf_bin,
            subsample=max(1, subsample),
            progress=progress,
        )
        dt = time.perf_counter() - t0
        dist_kb = dist_media.size_bytes / 1024.0
        sav = (
            ((ref_media.size_bytes - dist_media.size_bytes) / float(ref_media.size_bytes) * 100.0)
            if ref_media.size_bytes > 0
            else 0.0
        )
        dist_desc = f"{dist_media.video.width}x{dist_media.video.height}@{dist_media.video.fps:.0f}"
        score_s = f"{score:7.2f}" if score is not None else "   FAIL"

        if not args.json_output:
            print(
                f"{dist_path.name:<28} {dist_desc:<15} {ref_kb:8.0f} {dist_kb:8.0f} "
                f"{sav:+7.1f} {metric:<11} {score_s} {dt:5.1f}s",
                flush=True,
            )

        rows.append({
            "mode": "compare",
            "reference": str(ref_path),
            "distorted": str(dist_path),
            "ref_width": eval_w,
            "ref_height": eval_h,
            "ref_fps": ref_fps,
            "dist_width": dist_media.video.width,
            "dist_height": dist_media.video.height,
            "dist_fps": dist_media.video.fps,
            "ref_bytes": ref_media.size_bytes,
            "dist_bytes": dist_media.size_bytes,
            "savings_percent": round(sav, 2),
            "align_fps": align_fps,
            "subsample": max(1, subsample),
            "metric": metric,
            "score": score,
            "elapsed_sec": round(dt, 2),
        })
    return rows


def run_benchmark_suite(
    files: list[Path],
    args: argparse.Namespace,
    vmaf_bin: str | None,
    out_dir: Path,
    progress: ProgressReporter,
) -> list[dict[str, Any]]:
    """Run analyze -> recommend -> transcode -> VMAF-NEG verification on video files."""
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.stderr.write("eval-vmaf: error: missing video file(s):\n  " + "\n  ".join(missing) + "\n")
        raise SystemExit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.json_output:
        header = (
            f"{'FILE':<22} {'SRC':<15} {'REC':<15} {'ACT':<8} {'CRF':<4} "
            f"{'Q_SRC':>5} {'SRC_KB':>7} {'OUT_KB':>7} {'SAV%':>6} {'VMAF':>6} {'TIME':>6}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)

    rows: list[dict[str, Any]] = []
    for path in files:
        t0 = time.perf_counter()
        media = probe_video(str(path), progress=progress)
        analysis = analyze_video(
            media,
            num_samples=args.samples,
            sample_duration=args.sample_duration,
            enable_crop=not args.no_crop,
            enable_purify=not args.no_purify,
            progress=progress,
        )
        rec = recommend_encoding(
            media,
            analysis,
            quality_tier=args.quality,
            codec=args.codec,
            preset=args.preset,
            fast=args.fast,
            vmaf_bin=vmaf_bin,
            enable_purify=not args.no_purify,
            progress=progress,
        )
        t_an = time.perf_counter() - t0
        ext = CODEC_SPECS[args.codec]["default_ext"]
        out_path = out_dir / f"{args.quality}_{args.codec}_{path.stem}{ext}"
        enc = transcode_video(
            media,
            analysis,
            rec,
            str(out_path),
            force=args.force,
            quiet=True,
            verify=True,
            vmaf_bin=vmaf_bin,
            progress=progress,
        )
        dt = time.perf_counter() - t0

        src_desc = f"{media.video.width}x{media.video.height}@{media.video.fps:.0f}"
        rec_fps = rec.fps if rec.fps is not None else media.video.fps
        rec_desc = f"{rec.width}x{rec.height}@{rec_fps:.0f}"
        src_kb = media.size_bytes / 1024.0
        out_kb = enc.output_bytes / 1024.0 if not enc.skipped else src_kb
        sav = enc.savings_percent if not enc.skipped else 0.0
        vmaf_s = f"{enc.verified_score:6.2f}" if enc.verified_score is not None else "  KEEP"
        q_src = analysis.health.health_score if analysis.health else 100.0
        fake_c = analysis.health.fake_capacity if analysis.health else 0.0

        if not args.json_output:
            print(
                f"{path.name:<22} {src_desc:<15} {rec_desc:<15} {rec.action:<8} {rec.crf:<4} "
                f"{q_src:5.1f} {src_kb:7.0f} {out_kb:7.0f} {sav:6.1f} {vmaf_s} {dt:5.1f}s",
                flush=True,
            )
            print(
                f"   an={t_an:.1f}s SI={analysis.si:.1f} TI={analysis.ti:.1f} "
                f"dup={analysis.duplicate_ratio * 100:.0f}% fake={fake_c:.0f} "
                f"trial={rec.trial_score}({rec.trial_metric}) "
                f"tgt={rec.target_vmaf:.1f} pix={rec.pix_fmt} purify={rec.purify_vf}",
                flush=True,
            )

        rows.append({
            "file": path.name,
            "path": str(path),
            "analyze_sec": round(t_an, 2),
            "total_sec": round(dt, 2),
            "media": media.to_dict(),
            "analysis": analysis.to_dict(),
            "recommendation": rec.to_dict(),
            "encode": enc.to_dict(),
        })
    return rows


def run_ab_purify_suite(
    samples_dir: Path,
    args: argparse.Namespace,
    vmaf_bin: str | None,
    out_dir: Path,
    progress: ProgressReporter,
) -> list[dict[str, Any]]:
    """Run Naive vs Reference-Purified 4-defect A/B benchmark suite."""
    master = samples_dir / "clean_master_720p.mp4"
    missing = [str(samples_dir / fn) for _, fn in AB_SUITE if not (samples_dir / fn).is_file()]
    if missing:
        sys.stderr.write("eval-vmaf: error: missing A/B sample file(s):\n  " + "\n  ".join(missing) + "\n")
        sys.stderr.write("Run ./benchmark/fetch-samples.sh first or pass --samples-dir.\n")
        raise SystemExit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for label, fname in AB_SUITE:
        path = samples_dir / fname
        media = probe_video(str(path), progress=progress)
        analysis = analyze_video(
            media, num_samples=2, sample_duration=1.5, enable_crop=False, progress=progress
        )
        h = analysis.health
        if not args.json_output:
            print(f"\n=== {label}: {fname} ({media.size_bytes // 1024} KB) ===", flush=True)
            if h is not None:
                print(
                    f"  Health={h.health_score}/100 (sig={h.signal_health}) | "
                    f"blk={h.blockiness} rng={h.ringing} tmp={h.temporal_instability} "
                    f"fake={h.fake_capacity} bnd={h.banding_score} | "
                    f"10bit={h.prefer_10bit} | purify={h.purify_vf}",
                    flush=True,
                )

        rec_naive = recommend_encoding(
            media, analysis, quality_tier=args.quality, codec=args.codec, preset=args.preset,
            fast=args.fast, min_vmaf=float(QUALITY_TIERS[args.quality]["target_vmaf"]),
            enable_purify=False, vmaf_bin=vmaf_bin, progress=progress,
        )
        out_naive = out_dir / f"ab_{label.lower()}_naive.mp4"
        enc_naive = transcode_video(
            media, analysis, rec_naive, str(out_naive),
            force=True, quiet=True, verify=True, vmaf_bin=vmaf_bin, progress=progress,
        )
        vm_naive, _ = measure_perceptual_quality(
            str(master), str(out_naive), 1280, 720, 30.0,
            vmaf_bin=vmaf_bin, subsample=args.subsample or 2, progress=progress,
        )

        rec_smart = recommend_encoding(
            media, analysis, quality_tier=args.quality, codec=args.codec, preset=args.preset,
            fast=args.fast, enable_purify=True, vmaf_bin=vmaf_bin, progress=progress,
        )
        out_smart = out_dir / f"ab_{label.lower()}_smart.mp4"
        enc_smart = transcode_video(
            media, analysis, rec_smart, str(out_smart),
            force=True, quiet=True, verify=True, vmaf_bin=vmaf_bin, progress=progress,
        )
        vm_smart, _ = measure_perceptual_quality(
            str(master), str(out_smart), 1280, 720, 30.0,
            vmaf_bin=vmaf_bin, subsample=args.subsample or 2, progress=progress,
        )

        if not args.json_output:
            print(
                f"  [NAIVE] crf={rec_naive.crf:<2} ({rec_naive.pix_fmt:<11}) tgt={rec_naive.target_vmaf:4.1f} -> "
                f"{enc_naive.output_bytes // 1024:5d} KB ({enc_naive.savings_percent:+5.1f}%) | "
                f"vs_src={enc_naive.verified_score} | vs_CLEAN_MASTER={vm_naive}",
                flush=True,
            )
            print(
                f"  [SMART] crf={rec_smart.crf:<2} ({rec_smart.pix_fmt:<11}) tgt={rec_smart.target_vmaf:4.1f} -> "
                f"{enc_smart.output_bytes // 1024:5d} KB ({enc_smart.savings_percent:+5.1f}%) | "
                f"vs_pur={enc_smart.verified_score} | vs_CLEAN_MASTER={vm_smart}",
                flush=True,
            )

        rows.append({
            "label": label,
            "file": fname,
            "health": h.to_dict() if h else None,
            "naive": {
                "crf": rec_naive.crf,
                "bytes": enc_naive.output_bytes,
                "savings": enc_naive.savings_percent,
                "vs_src": enc_naive.verified_score,
                "vs_master": vm_naive,
            },
            "smart": {
                "crf": rec_smart.crf,
                "bytes": enc_smart.output_bytes,
                "savings": enc_smart.savings_percent,
                "vs_purified": enc_smart.verified_score,
                "vs_master": vm_smart,
            },
        })
    return rows
