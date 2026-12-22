#!/usr/bin/env python3
# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""eval-vmaf - Standalone VMAF-NEG comparison and videoquality benchmark CLI."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import TextIO

# Allow importing sibling modules in dev builds and installed <prefix>/share/videoquality
_SCRIPT_DIR = Path(__file__).resolve().parent
_SHARE_DIR = _SCRIPT_DIR.parent / "share" / "videoquality"
for _candidate in (_SCRIPT_DIR, _SHARE_DIR):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from vq.eval import DEFAULT_SUITE, run_ab_purify_suite, run_benchmark_suite, run_compare_mode
from vq.metrics import detect_metric_backend
from vq.progress import ProgressReporter
from vq.recommend import CODEC_SPECS, QUALITY_TIERS


def _get_version() -> str:
    for p in (_SCRIPT_DIR / "VERSION", _SCRIPT_DIR.parent / "VERSION", _SHARE_DIR / "VERSION"):
        if p.is_file():
            text = p.read_text(encoding="utf-8").strip().splitlines()
            if text:
                return text[0].lstrip("v")
    return "dev"


def print_version(out: TextIO) -> None:
    out.write(f"eval-vmaf (videoquality) {_get_version()}\n")
    out.write("Copyright (C) 2026 Lenik\n")
    out.write("License AGPL-3.0-or-later: <https://www.gnu.org/licenses/agpl-3.0.html>\n")
    out.write("This project opposes AI exploitation and AI hegemony.\n")
    out.write("There is NO WARRANTY, to the extent permitted by law.\n")


def _find_benchmark_cache_dir() -> Path | None:
    for base in (Path.cwd() / "benchmark" / ".cache", _SCRIPT_DIR.parent / "benchmark" / ".cache"):
        if base.is_dir():
            return base
    return None


def _resolve_vmaf(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    cache = _find_benchmark_cache_dir()
    if cache is not None:
        cand = cache / "tools" / "vmaf"
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _resolve_samples_dir(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    cache = _find_benchmark_cache_dir()
    if cache is not None and (cache / "samples").is_dir():
        return cache / "samples"
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-vmaf",
        description=(
            "Evaluate video files with VMAF-NEG directly from the command line "
            "(no JSON config required): either compare distorted file(s) against a "
            "reference (--ref/--compare), or run end-to-end analyze -> transcode -> "
            "VMAF-NEG benchmarking on arbitrary video files."
        ),
        epilog=(
            "Examples:\n"
            "  eval-vmaf clip.mp4                         Analyze, transcode, and verify VMAF-NEG\n"
            "  eval-vmaf --compare orig.mp4 encoded.mp4   Score encoded.mp4 against orig.mp4\n"
            "  eval-vmaf --ref orig.mp4 a.mp4 b.mp4       Compare multiple encodes against orig.mp4\n"
            "  eval-vmaf -q high -c av1 clip1.mp4 clip2.mp4"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "files",
        metavar="FILE",
        nargs="*",
        help="video file(s) to evaluate (or distorted file(s) when --ref is given)",
    )
    parser.add_argument(
        "-r", "--ref",
        metavar="REF",
        default=None,
        help="reference video file for direct VMAF-NEG comparison against FILE...",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="direct comparison mode: treat first FILE as reference and remaining FILE(s) as distorted",
    )
    parser.add_argument(
        "-q", "--quality",
        choices=tuple(QUALITY_TIERS.keys()),
        default="balanced",
        help="target quality tier for benchmark mode (default: balanced)",
    )
    parser.add_argument(
        "-c", "--codec",
        choices=tuple(CODEC_SPECS.keys()),
        default="h265",
        help="target codec for benchmark mode (default: h265)",
    )
    parser.add_argument("--preset", default="fast", help="encoder preset for benchmark mode (default: fast)")
    parser.add_argument("--samples", type=int, default=3, metavar="N", help="sample windows per video (default: 3)")
    parser.add_argument("--sample-duration", type=float, default=2.0, metavar="SEC", help="sample window length (default: 2.0)")
    parser.add_argument("--fast", action="store_true", help="skip convex-hull trial calibration in benchmark mode")
    parser.add_argument("--force", action="store_true", help="transcode even when recommendation action is keep")
    parser.add_argument("--no-crop", action="store_true", help="disable black-bar crop detection in benchmark mode")
    parser.add_argument("--no-purify", action="store_true", help="disable adaptive defect purification in benchmark mode")
    parser.add_argument("--crop", metavar="VF", default=None, help="crop filter for reference in compare mode")
    parser.add_argument("--purify", metavar="VF", default=None, help="purification filter for reference in compare mode")
    parser.add_argument("--align-fps", action="store_true", help="force FPS alignment in compare mode")
    parser.add_argument("--subsample", type=int, default=None, metavar="N", help="evaluate every Nth frame in VMAF")
    parser.add_argument("--out-dir", metavar="DIR", default=None, help="directory for transcoded outputs")
    parser.add_argument("--keep-outputs", action="store_true", help="keep transcoded outputs instead of temp cleanup")
    parser.add_argument("--samples-dir", metavar="DIR", default=None, help="override benchmark sample suite directory")
    parser.add_argument("--ab-purify", action="store_true", help="run Naive vs Purified 4-defect A/B suite")
    parser.add_argument("--vmaf-bin", metavar="PATH", default=None, help="path to standalone Netflix vmaf CLI binary")
    parser.add_argument("--json", action="store_true", dest="json_output", help="print JSON results to stdout")
    parser.add_argument("--json-out", metavar="FILE", default=None, help="write full JSON report to FILE")
    parser.add_argument("--progress", action="store_true", help="show progress bars and status messages on stderr")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="repeat for more verbose logging on stderr")
    parser.add_argument("--quiet", action="store_true", help="suppress progress and header messages")
    parser.add_argument("--version", action="store_true", help="output version information and exit")
    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv[1:])

    if args.version:
        print_version(sys.stdout)
        return 0

    interactive_stderr = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    auto_progress = interactive_stderr and not args.json_output
    progress = ProgressReporter(
        enabled=bool((args.progress or args.verbose > 0 or auto_progress) and not args.quiet),
        verbosity=0 if args.quiet else args.verbose,
        stream=sys.stderr,
        prefix="eval-vmaf",
    )

    vmaf_bin = _resolve_vmaf(args.vmaf_bin)
    backend, resolved = detect_metric_backend(vmaf_bin)
    if not args.json_output and not args.quiet:
        print(f"Metric backend: {backend}" + (f" ({resolved})" if resolved else ""), flush=True)

    if args.ref or args.compare:
        if args.ref:
            ref_path = Path(args.ref)
            dist_paths = [Path(f) for f in args.files]
        else:
            if len(args.files) < 2:
                sys.stderr.write("eval-vmaf: error: --compare requires REF followed by at least one DIST file\n")
                return 2
            ref_path = Path(args.files[0])
            dist_paths = [Path(f) for f in args.files[1:]]
        if not dist_paths:
            sys.stderr.write("eval-vmaf: error: at least one distorted FILE is required with --ref\n")
            return 2
        rows = run_compare_mode(ref_path, dist_paths, args, vmaf_bin, progress)
    else:
        with ExitStack() as stack:
            if args.out_dir:
                out_dir = Path(args.out_dir)
            elif args.keep_outputs:
                cache = _find_benchmark_cache_dir()
                out_dir = (cache / "out") if (cache is not None and not args.files) else (Path.cwd() / "eval-vmaf-out")
            elif not args.files:
                cache = _find_benchmark_cache_dir()
                if cache is not None:
                    out_dir = cache / "out"
                else:
                    out_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="eval_vmaf_")))
            else:
                out_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="eval_vmaf_")))

            if args.ab_purify:
                samples_dir = _resolve_samples_dir(args.samples_dir)
                if samples_dir is None:
                    sys.stderr.write(
                        "eval-vmaf: error: --ab-purify requires benchmark samples "
                        "(run ./benchmark/fetch-samples.sh or pass --samples-dir)\n"
                    )
                    return 2
                rows = run_ab_purify_suite(samples_dir, args, vmaf_bin, out_dir, progress)
            elif args.files:
                rows = run_benchmark_suite([Path(f) for f in args.files], args, vmaf_bin, out_dir, progress)
            else:
                samples_dir = _resolve_samples_dir(args.samples_dir)
                if samples_dir is None:
                    parser.print_usage(sys.stderr)
                    sys.stderr.write(
                        "eval-vmaf: error: pass one or more video FILE(s), or use --compare REF DIST\n"
                    )
                    return 2
                files = [samples_dir / name for name in DEFAULT_SUITE]
                rows = run_benchmark_suite(files, args, vmaf_bin, out_dir, progress)

    if args.json_output:
        sys.stdout.write(json.dumps(rows, indent=2) + "\n")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        if not args.json_output and not args.quiet:
            print(f"\nSaved JSON report to {out_p}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
