# videoquality

`videoquality` analyzes a video file's **actual visual content quality** using `ffprobe`, `ffmpeg`, and `numpy`, then automatically determines non-wasteful encoding parameters (crop, effective resolution, true frame rate, codec/CRF, bitrate, audio) — and can optionally transcode the video directly.

## What it measures

- **Black-bar crop detection**: consensus `ffmpeg cropdetect` across timeline sample windows.
- **Effective resolution**: combines 2D FFT spectral roll-off (`numpy.fft.rfft2`) with downscale/upscale round-trip mean & 10th-percentile block SSIM across standard heights (2160p → 240p) so localized detail (like faces or moving subjects) is preserved while fake upscales are caught.
- **True frame rate (FPS)**: `mpdecimate`-style 8x8 block-wise duplicate-frame cadence detection across sampled clips (e.g. 15/24/30 fps inside a 60 fps stream) without falsely penalizing smooth pans or static-background cameras.
- **ITU-T P.910 SI/TI & 4-class source health (`Q_src`)**: detects temporal instability (dark-light snow/flicker), unnatural high-frequency artifacts (8x8 DCT mosaic blockiness & edge ringing), fake capacity (crop/upscale/dup FPS), and 8-bit stair-step color banding.
- **Reference Purification + Health-Calibrated VMAF-NEG**: automatically builds an adaptive `deblock` / `hqdn3d` / `gradfun` purification chain applied to both the VMAF reference and encoder input, promotes noisy/banded 8-bit sources to 10-bit (`yuv420p10le`), relaxes target VMAF on degraded sources so bytes aren't wasted preserving compression mosaic or snow, and scores with `vmaf_v0.6.1neg` (or SSIM fallback).

## Usage

```bash
# Analyze a video and print recommendations + ffmpeg command
videoquality movie.mkv

# Fast heuristic mode (skip trial-encode calibration)
videoquality --fast clip.mp4

# Machine-readable JSON report
videoquality --json clip.mp4

# Print only the ready-to-run ffmpeg command
videoquality --ffmpeg-cmd -q compact -c av1 clip.mp4

# Analyze and transcode directly with progress bar
videoquality --progress clip.mp4 -o clip.optimized.mp4

# Analyze one sample and atomically re-encode matching files recursively in place
videoquality -a -r --progress sample.mp4 ./recordings/
```

### Key options

- `-q, --quality {high,balanced,compact}` — target quality tier (default: `balanced`)
- `-c, --codec {h265,h264,av1,vp9}` — target video codec (default: `h265`)
- `--audio-codec {auto,opus,aac,mp3,flac,copy}` — target audio codec for recreated video audio (default: `auto`)
- `--no-audio-analyze` — skip audio signal analysis and use fast metadata heuristic
- `--keep-surround` — retain true 5.1/7.1 surround channels instead of downmixing to stereo
- `--preset PRESET` — override encoder preset
- `-o, --output FILE` — transcode directly to `FILE` (single input)
- `-a, --apply` — analyze first `SAMPLE` file and atomically re-encode `FILES...` in place (checks all targets are writable before starting)
- `-p, --profile [FILE]` — save analysis/recommendation profile to `FILE` (default: `<sample>.prof`) if missing, or load and apply it directly if it exists (shared video+audio profile format with `audioquality`)
- `-r, --recursive` — with `-a/--apply`, recurse into directories matching `SAMPLE`'s extension
- `--progress` — show progress bar and status messages on stderr for all phases
- `--verify` — verify transcoded output quality with VMAF/SSIM
- `--no-purify` — disable adaptive source-defect purification filters
- `--json` — output JSON report
- `--ffmpeg-cmd` — output only the recommended `ffmpeg` command
- `--fast` — skip trial-encode CRF calibration
- `--samples N` / `--sample-duration SEC` — control timeline sampling
- `--no-crop` — disable black-bar crop detection
- `--force` / `--dry-run` — control transcoding behavior

## Standalone `audioquality` CLI

`audioquality` analyzes standalone audio files or audio tracks inside video files using Welch PSD spectral roll-off, channel correlation / dual-mono / silent-channel detection, dynamics, and content classification (`silence`, `speech`, `ambient`, `music`, `complex_music`) to automatically pick optimal codec, sample rate, channels, and bitrate without wasting bytes.

```bash
# Analyze an audio file or a video's audio track
audioquality recording.wav
audioquality -s 0 movie.mp4

# Transcode directly to optimal Opus (or remux video with -c:v copy if output is .mp4/.mkv/.webm)
audioquality recording.wav -o recording.opus
audioquality movie.mp4 -o movie_optimized.mp4

# Batch atomic in-place apply
audioquality -a -r --progress sample.wav ./recordings/
```

## Benchmarks

Reproducible sample fetching and VMAF-NEG evaluation scripts live under
`benchmark/` — see [`benchmark/README.md`](benchmark/README.md).

## Build and test

### Dependencies (Debian example)

```bash
sudo apt install meson ninja-build python3 python3-numpy ffmpeg gettext asciidoctor
```

### Configure, build, and test

```bash
meson setup /build
ninja -C /build
meson test -C /build
```

## License

Copyright (C) 2026 Lenik <videoquality@bodz.net>

Licensed under **AGPL-3.0-or-later**.  
This project explicitly opposes AI exploitation and AI hegemony, and rejects
mindless MIT-style licensing and politically naive BSD-style licensing.  
See `LICENSE` for the full text and supplemental project terms.
