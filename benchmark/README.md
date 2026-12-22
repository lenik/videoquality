# videoquality Benchmarks & Reproducible VMAF Evaluation

This directory contains self-contained scripts to fetch real public sample
videos + the Netflix `vmaf` CLI, generate realistic degraded/wasteful test
cases, and run repeatable analyze → transcode → VMAF-NEG evaluations.

All downloaded media, tools, and temporary outputs live under
`benchmark/.cache/` (git-ignored).

See [`report.md`](report.md) for measured end-to-end VMAF-NEG results on
`videoquality 0.1.0`.

## Quick start

```bash
# 1. Fetch Netflix vmaf CLI + real sample videos and generate test variants
#    (honors http_proxy / https_proxy if set)
./benchmark/fetch-samples.sh

# 2. Run the full real-video VMAF evaluation suite
./benchmark/eval-vmaf.py

# 3. Run the 4-class defect A/B test (Naive vs Health-Calibrated + Reference Purification)
./benchmark/eval-vmaf.py --ab-purify
```

## Useful options

```bash
# Faster heuristic pass (skip VMAF convex-hull trial calibration)
./benchmark/eval-vmaf.py --fast

# Evaluate specific files or codec/quality tiers
./benchmark/eval-vmaf.py -q compact -c h265 --preset fast benchmark/.cache/samples/bbb_fake_1080p.mp4

# Export full machine-readable results to JSON
./benchmark/eval-vmaf.py --json-out benchmark/.cache/results.json
```
