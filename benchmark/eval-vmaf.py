#!/usr/bin/env python3
# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Repeatable analyze -> transcode -> VMAF-NEG evaluation harness for videoquality."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vq.analyze import analyze_video
from vq.encode import transcode_video
from vq.metrics import detect_metric_backend, measure_perceptual_quality
from vq.probe import probe_video
from vq.recommend import CODEC_SPECS, QUALITY_TIERS, recommend_encoding

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
SAMPLES_DIR = CACHE_DIR / "samples"
OUT_DIR = CACHE_DIR / "out"
DEFAULT_VMAF_BIN = CACHE_DIR / "tools" / "vmaf"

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


def _resolve_vmaf(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    if DEFAULT_VMAF_BIN.is_file() and os.access(DEFAULT_VMAF_BIN, os.X_OK):
        return str(DEFAULT_VMAF_BIN)
    return None


def run_standard_suite(args: argparse.Namespace, vmaf_bin: str | None) -> list[dict[str, Any]]:
    files = [Path(f) for f in args.files] if args.files else [SAMPLES_DIR / n for n in DEFAULT_SUITE]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.stderr.write("Missing sample file(s):\n  " + "\n  ".join(missing) + "\n")
        sys.stderr.write("Run ./benchmark/fetch-samples.sh first.\n")
        raise SystemExit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        f"{'FILE':<22} {'SRC':<15} {'REC':<15} {'ACT':<8} {'CRF':<4} "
        f"{'Q_SRC':>5} {'SRC_KB':>7} {'OUT_KB':>7} {'SAV%':>6} {'VMAF':>6} {'TIME':>6}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    rows: list[dict[str, Any]] = []
    for path in files:
        t0 = time.perf_counter()
        media = probe_video(str(path))
        analysis = analyze_video(media, num_samples=args.samples, sample_duration=2.0)
        rec = recommend_encoding(
            media,
            analysis,
            quality_tier=args.quality,
            codec=args.codec,
            preset=args.preset,
            fast=args.fast,
            vmaf_bin=vmaf_bin,
        )
        t_an = time.perf_counter() - t0
        out_path = OUT_DIR / f"{args.quality}_{args.codec}_{path.name}"
        enc = transcode_video(
            media,
            analysis,
            rec,
            str(out_path),
            force=args.force,
            quiet=True,
            verify=True,
            vmaf_bin=vmaf_bin,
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

        print(
            f"{path.name:<22} {src_desc:<15} {rec_desc:<15} {rec.action:<8} {rec.crf:<4} "
            f"{q_src:5.1f} {src_kb:7.0f} {out_kb:7.0f} {sav:6.1f} {vmaf_s} {dt:5.1f}s",
            flush=True,
        )
        print(
            f"   an={t_an:.1f}s SI={analysis.si:.1f} TI={analysis.ti:.1f} "
            f"dup={analysis.duplicate_ratio * 100:.0f}% trial={rec.trial_score}({rec.trial_metric}) "
            f"tgt={rec.target_vmaf:.1f} pix={rec.pix_fmt} purify={rec.purify_vf}",
            flush=True,
        )
        rows.append({
            "file": path.name,
            "analyze_sec": round(t_an, 2),
            "total_sec": round(dt, 2),
            "media": media.to_dict(),
            "analysis": analysis.to_dict(),
            "recommendation": rec.to_dict(),
            "encode": enc.to_dict(),
        })
    return rows


def run_ab_purify_suite(args: argparse.Namespace, vmaf_bin: str | None) -> list[dict[str, Any]]:
    master = SAMPLES_DIR / "clean_master_720p.mp4"
    missing = [str(SAMPLES_DIR / fn) for _, fn in AB_SUITE if not (SAMPLES_DIR / fn).is_file()]
    if missing:
        sys.stderr.write("Missing A/B sample file(s):\n  " + "\n  ".join(missing) + "\n")
        sys.stderr.write("Run ./benchmark/fetch-samples.sh first.\n")
        raise SystemExit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for label, fname in AB_SUITE:
        path = SAMPLES_DIR / fname
        media = probe_video(str(path))
        analysis = analyze_video(media, num_samples=2, sample_duration=1.5, enable_crop=False)
        h = analysis.health
        print(f"\n=== {label}: {fname} ({media.size_bytes // 1024} KB) ===", flush=True)
        if h is not None:
            print(
                f"  Health={h.health_score}/100 | blk={h.blockiness} rng={h.ringing} "
                f"tmp={h.temporal_instability} bnd={h.banding_score} | 10bit={h.prefer_10bit} | purify={h.purify_vf}",
                flush=True,
            )

        rec_naive = recommend_encoding(
            media, analysis, quality_tier=args.quality, codec=args.codec, preset=args.preset,
            fast=args.fast, min_vmaf=float(QUALITY_TIERS[args.quality]["target_vmaf"]),
            enable_purify=False, vmaf_bin=vmaf_bin,
        )
        out_naive = OUT_DIR / f"ab_{label.lower()}_naive.mp4"
        enc_naive = transcode_video(
            media, analysis, rec_naive, str(out_naive),
            force=True, quiet=True, verify=True, vmaf_bin=vmaf_bin,
        )
        vm_naive, _ = measure_perceptual_quality(
            str(master), str(out_naive), 1280, 720, 30.0, vmaf_bin=vmaf_bin, subsample=2
        )

        rec_smart = recommend_encoding(
            media, analysis, quality_tier=args.quality, codec=args.codec, preset=args.preset,
            fast=args.fast, enable_purify=True, vmaf_bin=vmaf_bin,
        )
        out_smart = OUT_DIR / f"ab_{label.lower()}_smart.mp4"
        enc_smart = transcode_video(
            media, analysis, rec_smart, str(out_smart),
            force=True, quiet=True, verify=True, vmaf_bin=vmaf_bin,
        )
        vm_smart, _ = measure_perceptual_quality(
            str(master), str(out_smart), 1280, 720, 30.0, vmaf_bin=vmaf_bin, subsample=2
        )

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
            "naive": {"crf": rec_naive.crf, "bytes": enc_naive.output_bytes, "savings": enc_naive.savings_percent, "vs_src": enc_naive.verified_score, "vs_master": vm_naive},
            "smart": {"crf": rec_smart.crf, "bytes": enc_smart.output_bytes, "savings": enc_smart.savings_percent, "vs_purified": enc_smart.verified_score, "vs_master": vm_smart},
        })
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Run repeatable videoquality analysis, transcode, and VMAF-NEG benchmarks."
    )
    parser.add_argument("files", nargs="*", help="optional explicit video files to evaluate")
    parser.add_argument("-q", "--quality", choices=tuple(QUALITY_TIERS.keys()), default="balanced")
    parser.add_argument("-c", "--codec", choices=tuple(CODEC_SPECS.keys()), default="h265")
    parser.add_argument("--preset", default="fast", help="encoder preset for benchmark runs (default: fast)")
    parser.add_argument("--samples", type=int, default=3, help="sample windows per video (default: 3)")
    parser.add_argument("--fast", action="store_true", help="skip trial VMAF calibration")
    parser.add_argument("--force", action="store_true", help="transcode even when action is keep")
    parser.add_argument("--ab-purify", action="store_true", help="run Naive vs Purified 4-defect A/B suite")
    parser.add_argument("--vmaf-bin", default=None, help="path to standalone Netflix vmaf binary")
    parser.add_argument("--json-out", default=None, help="write full benchmark report to JSON file")
    args = parser.parse_args(argv[1:])

    vmaf_bin = _resolve_vmaf(args.vmaf_bin)
    backend, resolved = detect_metric_backend(vmaf_bin)
    print(f"Metric backend: {backend}" + (f" ({resolved})" if resolved else ""), flush=True)

    rows = run_ab_purify_suite(args, vmaf_bin) if args.ab_purify else run_standard_suite(args, vmaf_bin)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
