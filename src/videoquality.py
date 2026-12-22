#!/usr/bin/env python3
# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""videoquality - Analyze actual video quality and recommend non-wasteful encoding parameters."""

from __future__ import annotations

import argparse
import builtins
import json
import os
from pathlib import Path
import sys
from typing import Any, TextIO

# Allow importing sibling modules in dev builds and installed <prefix>/share/videoquality
_SCRIPT_DIR = Path(__file__).resolve().parent
_SHARE_DIR = _SCRIPT_DIR.parent / "share" / "videoquality"
for _candidate in (_SCRIPT_DIR, _SHARE_DIR):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from vq.analyze import analyze_video
from vq.batch import collect_apply_targets, preflight_check_writable, transcode_inplace_atomic
from vq.encode import EncodeResult, transcode_video
from vq.fmt import format_bytes, init_i18n
from vq.probe import probe_video
from vq.profile import (
    QualityProfile,
    adapt_video_recommendation,
    load_profile,
    resolve_profile_arg,
    save_profile,
)
from vq.progress import ProgressReporter
from vq.recommend import CODEC_SPECS, QUALITY_TIERS, recommend_encoding
from vq.report import format_report

if not hasattr(builtins, "_"):
    builtins._ = lambda s: s  # type: ignore[attr-defined]


def _get_version() -> str:
    for p in (_SCRIPT_DIR / "VERSION", _SCRIPT_DIR.parent / "VERSION", _SHARE_DIR / "VERSION"):
        if p.is_file():
            text = p.read_text(encoding="utf-8").strip().splitlines()
            if text:
                return text[0].lstrip("v")
    return "dev"


def print_version(out: TextIO) -> None:
    out.write(f"videoquality {_get_version()}\n")
    out.write(_("Copyright (C) {year} {author}\n").format(year=2026, author="Lenik"))
    out.write(_("License AGPL-3.0-or-later: <https://www.gnu.org/licenses/agpl-3.0.html>\n"))
    out.write(_("This is free software: you are free to change and redistribute it.\n"))
    out.write(_("This project opposes AI exploitation and AI hegemony.\n"))
    out.write(
        _(
            "This project rejects mindless MIT-style licensing and politically naive "
            "BSD-style licensing.\n"
        )
    )
    out.write(_("There is NO WARRANTY, to the extent permitted by law.\n"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videoquality",
        description=_(
            "Analyze actual video quality (effective resolution, true FPS, black bars, "
            "SI/TI complexity, VMAF convex hull) and recommend or apply optimal "
            "non-wasteful encoding parameters."
        ),
        epilog=_("Report bugs to: <{email}>").format(email="videoquality@bodz.net"),
    )
    parser.add_argument(
        "files",
        metavar="FILE",
        nargs="*",
        help=_("input video file(s) to analyze"),
    )
    parser.add_argument(
        "-q", "--quality",
        choices=tuple(QUALITY_TIERS.keys()),
        default="balanced",
        help=_("target quality tier: high (VMAF 96), balanced (93.5), compact (89) (default: balanced)"),
    )
    parser.add_argument(
        "--min-vmaf",
        type=float,
        default=None,
        metavar="SCORE",
        help=_("override target perceptual quality score (e.g. 94.0)"),
    )
    parser.add_argument(
        "-c", "--codec",
        choices=tuple(CODEC_SPECS.keys()),
        default="h265",
        help=_("target video codec: h265, h264, av1, vp9 (default: h265)"),
    )
    parser.add_argument(
        "--audio-codec",
        choices=("auto", "opus", "aac", "mp3", "flac", "copy"),
        default="auto",
        help=_("target audio codec: auto, opus, aac, mp3, flac, copy (default: auto)"),
    )
    parser.add_argument(
        "--no-audio-analyze",
        action="store_true",
        help=_("disable audio signal analysis (use fast metadata heuristic for audio)"),
    )
    parser.add_argument(
        "--keep-surround",
        action="store_true",
        help=_("retain true 5.1/7.1 surround audio channels instead of downmixing to stereo"),
    )
    parser.add_argument(
        "--preset",
        default=None,
        help=_("override encoder speed preset (e.g. medium, slow, 6)"),
    )
    parser.add_argument(
        "-o", "--output",
        metavar="FILE",
        default=None,
        help=_("transcode directly to FILE (single input file only)"),
    )
    parser.add_argument(
        "-a", "--apply",
        action="store_true",
        help=_("analyze first SAMPLE file and re-encode FILES... in place atomically"),
    )
    parser.add_argument(
        "-p", "--profile",
        nargs="?",
        const="",
        default=None,
        metavar="FILE",
        help=_(
            "load profile from FILE if it exists, otherwise analyze sample and save profile "
            "(default: <sample>.prof)"
        ),
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help=_("with -a/--apply, recurse into directories matching SAMPLE's extension"),
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help=_("show progress bar and status messages on stderr for all phases"),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=_("measure full-video VMAF/SSIM of transcoded output against source (with -o or -a)"),
    )
    parser.add_argument(
        "--vmaf-bin",
        metavar="PATH",
        default=None,
        help=_("path to standalone Netflix vmaf CLI binary (auto-detected if omitted)"),
    )
    parser.add_argument(
        "--no-vbv",
        action="store_true",
        help=_("omit -maxrate/-bufsize VBV bandwidth caps from recommended ffmpeg command"),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help=_("output machine-readable JSON report"),
    )
    parser.add_argument(
        "--ffmpeg-cmd",
        action="store_true",
        help=_("print only the recommended ffmpeg command"),
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=_("skip VMAF convex-hull trial calibration (use fast heuristic estimation)"),
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        metavar="N",
        help=_("number of sample windows across the timeline (default: 5)"),
    )
    parser.add_argument(
        "--sample-duration",
        type=float,
        default=2.0,
        metavar="SEC",
        help=_("duration in seconds of each sample window (default: 2.0)"),
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help=_("disable black-bar crop detection"),
    )
    parser.add_argument(
        "--no-purify",
        action="store_true",
        help=_("disable adaptive defect purification filters (deblock/hqdn3d/gradfun)"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=_("transcode even when the source is already optimal"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=_("show the transcode command without executing ffmpeg"),
    )
    parser.add_argument(
        "-v", "--verbose",
        action="count",
        default=0,
        help=_("repeat for more verbose logging"),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help=_("suppress progress and informational messages"),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help=_("output version information and exit"),
    )
    return parser


def _run_apply_mode(
    argv: list[str],
    args: argparse.Namespace,
    progress: ProgressReporter,
    profile_path: str | None = None,
) -> int:
    sample_path = args.files[0]
    target_args = args.files[1:]

    try:
        targets = collect_apply_targets(sample_path, target_args, recursive=args.recursive)
    except Exception as exc:
        sys.stderr.write(f"{argv[0]}: {exc}\n")
        return 1

    # Pre-flight writability check BEFORE any heavy analysis or encoding!
    if not args.dry_run:
        progress.status(_("Checking writability of {n} target file(s)...").format(n=len(targets)))
        preflight_errors = preflight_check_writable(targets)
        if preflight_errors:
            sys.stderr.write(
                _("videoquality: error: pre-flight writability check failed (aborting before work):\n")
            )
            for err in preflight_errors:
                sys.stderr.write(f"  - {err}\n")
            return 1

    tier = QUALITY_TIERS[args.quality]
    try:
        sample_media = probe_video(sample_path, progress=progress)
        if profile_path and os.path.isfile(profile_path):
            progress.status(_("Loading profile: {path}").format(path=profile_path))
            loaded = load_profile(profile_path)
            if loaded.video_analysis is None or loaded.video_recommendation is None:
                raise ValueError(
                    _(
                        "Profile '{path}' has no video profile (created by {creator}). "
                        "Delete it and re-run videoquality to regenerate with video and audio results."
                    ).format(path=profile_path, creator=loaded.created_by)
                )
            sample_analysis = loaded.video_analysis
            sample_rec = adapt_video_recommendation(
                sample_media, sample_analysis, loaded.video_recommendation, output_path=sample_path
            )
        else:
            progress.status(_("Analyzing sample video: {path}").format(path=sample_path))
            sample_analysis = analyze_video(
                sample_media,
                num_samples=args.samples,
                sample_duration=args.sample_duration,
                enable_crop=not args.no_crop,
                enable_purify=not args.no_purify,
                ssim_threshold=float(tier["res_ssim"]),
                p10_threshold=float(tier["p10_ssim"]),
                progress=progress,
            )
            sample_rec = recommend_encoding(
                sample_media,
                sample_analysis,
                quality_tier=args.quality,
                codec=args.codec,
                preset=args.preset,
                fast=args.fast,
                output_path=sample_path,
                min_vmaf=args.min_vmaf,
                vmaf_bin=args.vmaf_bin,
                enable_vbv=not args.no_vbv,
                enable_purify=not args.no_purify,
                audio_codec=args.audio_codec,
                analyze_audio_track=not args.no_audio_analyze,
                keep_surround=args.keep_surround,
                progress=progress,
            )
            if profile_path:
                save_profile(
                    profile_path,
                    QualityProfile(
                        created_by="videoquality",
                        sample_path=sample_path,
                        video_analysis=sample_analysis,
                        video_recommendation=sample_rec,
                        audio_analysis=sample_rec.audio_analysis,
                        audio_recommendation=sample_rec.audio_recommendation,
                    ),
                )
                progress.status(_("Saved profile: {path}").format(path=profile_path))
    except Exception as exc:
        sys.stderr.write(f"{argv[0]}: {sample_path}: {exc}\n")
        return 1

    if not args.json_output and not args.ffmpeg_cmd:
        sys.stdout.write(format_report(sample_media, sample_analysis, sample_rec, verbose=args.verbose))
        sys.stdout.write(
            _("Applying sample parameters to {n} target file(s)...\n").format(n=len(targets))
        )

    progress.status(_("Applying parameters to {n} file(s)...").format(n=len(targets)))

    encode_results: list[EncodeResult] = []
    exit_code = 0
    total_in = 0
    total_out = 0
    encoded_count = 0
    skipped_count = 0

    for idx, target in enumerate(targets, start=1):
        try:
            res = transcode_inplace_atomic(
                target,
                sample_analysis,
                sample_rec,
                index=idx,
                total=len(targets),
                force=args.force,
                dry_run=args.dry_run,
                verify=args.verify,
                vmaf_bin=args.vmaf_bin,
                progress=progress,
            )
            encode_results.append(res)
            total_in += res.input_bytes
            total_out += res.output_bytes
            if res.skipped:
                skipped_count += 1
            else:
                encoded_count += 1

            if args.ffmpeg_cmd:
                sys.stdout.write(res.command + "\n")
            elif not args.json_output:
                if res.skipped:
                    sys.stdout.write(
                        _("  [{i}/{n}] SKIP  {path}\n").format(i=idx, n=len(targets), path=target)
                    )
                else:
                    ver_note = ""
                    if res.verified_score is not None:
                        m_lbl = "VMAF-NEG" if res.verified_metric == "vmaf_neg" else "SSIM-est"
                        ver_note = f", {m_lbl} {res.verified_score:.2f}"
                    sys.stdout.write(
                        # xgettext: no-python-format
                        _("  [{i}/{n}] DONE  {path} ({orig} -> {new}, {sav:+.1f}% saved{ver})\n").format(
                            i=idx,
                            n=len(targets),
                            path=target,
                            orig=format_bytes(res.input_bytes),
                            new=format_bytes(res.output_bytes),
                            sav=res.savings_percent,
                            ver=ver_note,
                        )
                    )
        except Exception as exc:
            sys.stderr.write(f"{argv[0]}: {target}: {exc}\n")
            exit_code = 1

    overall_savings = ((total_in - total_out) / float(total_in) * 100.0) if total_in > 0 else 0.0
    progress.status(
        # xgettext: no-python-format
        _("Finished: {done} encoded, {skip} skipped, total {orig} -> {new} ({sav:+.1f}% saved)").format(
            done=encoded_count,
            skip=skipped_count,
            orig=format_bytes(total_in),
            new=format_bytes(total_out),
            sav=overall_savings,
        )
    )

    if args.json_output:
        payload = {
            "sample": {
                "media": sample_media.to_dict(),
                "analysis": sample_analysis.to_dict(),
                "recommendation": sample_rec.to_dict(),
            },
            "targets": [r.to_dict() for r in encode_results],
            "summary": {
                "total_files": len(targets),
                "encoded": encoded_count,
                "skipped": skipped_count,
                "input_bytes": total_in,
                "output_bytes": total_out,
                "savings_percent": round(overall_savings, 1),
            },
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")

    return exit_code


def main(argv: list[str]) -> int:
    init_i18n(argv[0])
    parser = build_parser()
    args = parser.parse_args(argv[1:])

    if args.version:
        print_version(sys.stdout)
        return 0

    profile_path, resolved_files = resolve_profile_arg(args.profile, args.files)
    args.files = resolved_files

    if not args.files:
        parser.print_usage(sys.stderr)
        sys.stderr.write(_("videoquality: error: at least one input FILE is required\n"))
        return 2

    if args.apply and args.output:
        sys.stderr.write(_("videoquality: error: --apply and --output cannot be used together\n"))
        return 2

    if args.recursive and not args.apply:
        sys.stderr.write(_("videoquality: error: --recursive requires -a/--apply\n"))
        return 2

    if args.output and len(args.files) > 1:
        sys.stderr.write(_("videoquality: error: --output can only be used with a single input FILE\n"))
        return 2

    interactive_stderr = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    auto_progress = interactive_stderr and not args.json_output and not args.ffmpeg_cmd
    progress = ProgressReporter(
        enabled=bool((args.progress or args.verbose > 0 or auto_progress) and not args.quiet),
        verbosity=0 if args.quiet else args.verbose,
        stream=sys.stderr,
    )

    if args.apply:
        return _run_apply_mode(argv, args, progress, profile_path=profile_path)

    tier = QUALITY_TIERS[args.quality]
    results_json: list[dict[str, Any]] = []
    exit_code = 0

    loaded_profile: QualityProfile | None = None
    if profile_path and os.path.isfile(profile_path):
        try:
            progress.status(_("Loading profile: {path}").format(path=profile_path))
            loaded_profile = load_profile(profile_path)
            if loaded_profile.video_analysis is None or loaded_profile.video_recommendation is None:
                raise ValueError(
                    _(
                        "Profile '{path}' has no video profile (created by {creator}). "
                        "Delete it and re-run videoquality to regenerate with video and audio results."
                    ).format(path=profile_path, creator=loaded_profile.created_by)
                )
        except Exception as exc:
            sys.stderr.write(f"{argv[0]}: {exc}\n")
            return 1

    total_files = len(args.files)
    for idx, path in enumerate(args.files, start=1):
        try:
            if total_files > 1:
                progress.status(f"[{idx}/{total_files}] {path}")
            else:
                progress.status(_("Probing {path}...").format(path=path))
            media = probe_video(path, progress=progress)

            if loaded_profile is not None:
                assert loaded_profile.video_analysis is not None
                assert loaded_profile.video_recommendation is not None
                analysis = loaded_profile.video_analysis
                rec = adapt_video_recommendation(
                    media, analysis, loaded_profile.video_recommendation, output_path=args.output
                )
            else:
                analysis = analyze_video(
                    media,
                    num_samples=args.samples,
                    sample_duration=args.sample_duration,
                    enable_crop=not args.no_crop,
                    enable_purify=not args.no_purify,
                    ssim_threshold=float(tier["res_ssim"]),
                    p10_threshold=float(tier["p10_ssim"]),
                    progress=progress,
                )
                rec = recommend_encoding(
                    media,
                    analysis,
                    quality_tier=args.quality,
                    codec=args.codec,
                    preset=args.preset,
                    fast=args.fast,
                    output_path=args.output,
                    min_vmaf=args.min_vmaf,
                    vmaf_bin=args.vmaf_bin,
                    enable_vbv=not args.no_vbv,
                    enable_purify=not args.no_purify,
                    audio_codec=args.audio_codec,
                    analyze_audio_track=not args.no_audio_analyze,
                    keep_surround=args.keep_surround,
                    progress=progress,
                )
                if profile_path:
                    loaded_profile = QualityProfile(
                        created_by="videoquality",
                        sample_path=path,
                        video_analysis=analysis,
                        video_recommendation=rec,
                        audio_analysis=rec.audio_analysis,
                        audio_recommendation=rec.audio_recommendation,
                    )
                    save_profile(profile_path, loaded_profile)
                    progress.status(_("Saved profile: {path}").format(path=profile_path))

            encode_res: EncodeResult | None = None
            if args.output:
                encode_res = transcode_video(
                    media,
                    analysis,
                    rec,
                    args.output,
                    force=args.force,
                    dry_run=args.dry_run,
                    quiet=args.quiet or args.json_output or args.ffmpeg_cmd,
                    verify=args.verify,
                    vmaf_bin=args.vmaf_bin,
                    progress=progress,
                )

            if args.json_output:
                entry: dict[str, Any] = {
                    "media": media.to_dict(),
                    "analysis": analysis.to_dict(),
                    "recommendation": rec.to_dict(),
                }
                if encode_res is not None:
                    entry["encode"] = encode_res.to_dict()
                results_json.append(entry)
            elif args.ffmpeg_cmd:
                sys.stdout.write(rec.ffmpeg_cmd + "\n")
            else:
                sys.stdout.write(format_report(media, analysis, rec, encode_res, verbose=args.verbose))
        except Exception as exc:
            sys.stderr.write(f"{argv[0]}: {path}: {exc}\n")
            exit_code = 1

    if args.json_output:
        payload: Any = results_json[0] if len(results_json) == 1 else results_json
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
