#!/usr/bin/env bash
# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Fetch real public sample videos + Netflix vmaf CLI and generate reproducible
# wasteful/degraded test clips under benchmark/.cache/.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CACHE_DIR="$SCRIPT_DIR/.cache"
SAMPLES_DIR="$CACHE_DIR/samples"
TOOLS_DIR="$CACHE_DIR/tools"
FORCE=0

for arg in "$@"; do
    case "$arg" in
        -f|--force) FORCE=1 ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--force]

Downloads Netflix vmaf CLI (linux-x86_64/arm64) and public sample videos into
benchmark/.cache/, and builds derived wasteful/degraded clips for repeatable
VMAF evaluation. Honors http_proxy / https_proxy environment variables.
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

mkdir -p "$SAMPLES_DIR" "$TOOLS_DIR"

fetch_file() {
    local dst="$1"
    local url="$2"
    if [ "$FORCE" -eq 0 ] && [ -s "$dst" ]; then
        echo "[skip] $dst (already exists)"
        return 0
    fi
    echo "[fetch] $url -> $dst"
    curl -fsSL --retry 2 --connect-timeout 15 -o "$dst.part" "$url"
    mv -f "$dst.part" "$dst"
}

# 1. Standalone Netflix VMAF CLI (built-in vmaf_v0.6.1neg & vmaf_4k_v0.6.1 models)
if [ "$FORCE" -eq 1 ] || [ ! -x "$TOOLS_DIR/vmaf" ]; then
    arch=$(uname -m)
    case "$arch" in
        x86_64)  vmaf_asset="vmaf-linux-x86_64-gcc.zip" ;;
        aarch64) vmaf_asset="vmaf-linux-arm64-clang.zip" ;;
        *)
            echo "[warn] Unsupported arch $arch for prebuilt vmaf; skipping vmaf CLI download" >&2
            vmaf_asset=""
            ;;
    esac
    if [ -n "$vmaf_asset" ]; then
        vmaf_url="https://github.com/Netflix/vmaf/releases/download/v3.2.1/${vmaf_asset}"
        fetch_file "$TOOLS_DIR/vmaf.zip" "$vmaf_url"
        python3 - "$TOOLS_DIR/vmaf.zip" "$TOOLS_DIR" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    zf.extractall(sys.argv[2])
PY
        chmod +x "$TOOLS_DIR/vmaf"
        echo "[ok] vmaf version: $("$TOOLS_DIR/vmaf" --version)"
    fi
else
    echo "[skip] $TOOLS_DIR/vmaf (already exists)"
fi

# 2. Real public sample videos
fetch_file "$SAMPLES_DIR/bbb_1080p_10s.mp4" \
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/1080/Big_Buck_Bunny_1080_10s_10MB.mp4"
fetch_file "$SAMPLES_DIR/worker_zone.mp4" \
    "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/worker-zone-detection.mp4"
fetch_file "$SAMPLES_DIR/talking_head.mp4" \
    "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/head-pose-face-detection-female.mp4"
fetch_file "$SAMPLES_DIR/people_detection.mp4" \
    "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4"
fetch_file "$SAMPLES_DIR/car_detection.mp4" \
    "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4"

gen_clip() {
    local dst="$1"
    shift
    if [ "$FORCE" -eq 0 ] && [ -s "$dst" ]; then
        echo "[skip] $dst (already exists)"
        return 0
    fi
    echo "[gen]  $dst"
    ffmpeg -v error -y "$@" "$dst"
}

# 3. Trimmed 15s live-action clips for fast full-file VMAF verification
gen_clip "$SAMPLES_DIR/worker_zone_15s.mp4" -i "$SAMPLES_DIR/worker_zone.mp4" -t 15 -c copy
gen_clip "$SAMPLES_DIR/talking_head_15s.mp4" -i "$SAMPLES_DIR/talking_head.mp4" -t 15 -c copy
gen_clip "$SAMPLES_DIR/people_15s.mp4" -i "$SAMPLES_DIR/people_detection.mp4" -t 15 -c copy

# 4. Realistic wasteful variants derived from real Big Buck Bunny 1080p60 footage
gen_clip "$SAMPLES_DIR/bbb_fake_1080p.mp4" \
    -i "$SAMPLES_DIR/bbb_1080p_10s.mp4" -t 8 \
    -vf "scale=854:480:flags=lanczos,scale=1920:1080:flags=bilinear" \
    -c:v libx264 -preset fast -crf 16 -an

gen_clip "$SAMPLES_DIR/bbb_fake_60fps.mp4" \
    -i "$SAMPLES_DIR/bbb_1080p_10s.mp4" -t 8 \
    -vf "fps=24,fps=60" \
    -c:v libx264 -preset fast -crf 16 -an

gen_clip "$SAMPLES_DIR/bbb_letterbox.mp4" \
    -i "$SAMPLES_DIR/bbb_1080p_10s.mp4" -t 8 \
    -vf "crop=1920:800:0:140,pad=1920:1080:0:140:black" \
    -c:v libx264 -preset fast -crf 16 -an

# 5. Clean 720p master + 3 degraded clips for the Reference Purification A/B benchmark
gen_clip "$SAMPLES_DIR/clean_master_720p.mp4" \
    -ss 2.0 -t 4.0 -i "$SAMPLES_DIR/bbb_1080p_10s.mp4" \
    -vf "scale=1280:720:flags=lanczos,fps=30" \
    -c:v libx264 -preset fast -crf 16 -an

if [ "$FORCE" -eq 1 ] || [ ! -s "$SAMPLES_DIR/dirty_mosaic.mp4" ]; then
    echo "[gen]  $SAMPLES_DIR/dirty_mosaic.mp4"
    tmp_mpg="$SAMPLES_DIR/.tmp_mosaic.mpg"
    ffmpeg -v error -y -i "$SAMPLES_DIR/clean_master_720p.mp4" -c:v mpeg2video -qscale:v 28 -an "$tmp_mpg"
    ffmpeg -v error -y -i "$tmp_mpg" -c:v libx264 -preset fast -crf 16 -an "$SAMPLES_DIR/dirty_mosaic.mp4"
    rm -f "$tmp_mpg"
else
    echo "[skip] $SAMPLES_DIR/dirty_mosaic.mp4 (already exists)"
fi

gen_clip "$SAMPLES_DIR/dirty_snow.mp4" \
    -i "$SAMPLES_DIR/clean_master_720p.mp4" \
    -vf "noise=alls=20:allf=t+u" \
    -c:v libx264 -preset fast -crf 16 -an

gen_clip "$SAMPLES_DIR/dirty_banding.mp4" \
    -i "$SAMPLES_DIR/clean_master_720p.mp4" \
    -vf "geq=lum='floor(lum(X,Y)/12)*12':cb='cb(X,Y)':cr='cr(X,Y)'" \
    -c:v libx264 -preset fast -crf 16 -an

echo
echo "Samples ready in $SAMPLES_DIR:"
ls -lh "$SAMPLES_DIR"/*.mp4
