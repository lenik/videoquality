# videoquality VMAF-NEG Benchmark Report

Measured end-to-end evaluation results produced by `eval-vmaf` ([`benchmark/eval-vmaf.py`](eval-vmaf.py)) on real public video samples and derived wasteful/degraded test clips.

## Test Environment

| Component | Version / Configuration |
| --- | --- |
| `videoquality` | `0.1.1` (commit `3ace760`) |
| `ffmpeg` | `7.1.6-0+deb13u1` (`libx265`, `-preset fast`) |
| VMAF backend | Standalone Netflix `vmaf` CLI v3.2.1 (`vmaf_v0.6.1neg`, `--threads 8`) |
| Quality tier / codec | `balanced` (base target VMAF-NEG `93.5`), `h265` (`libx265`) |
| CPU / OS | Intel Core i7-1160G7 (8 threads), Debian Linux 6.12 x86_64 |
| Date | 2026-12-22 |

### How to reproduce

```bash
./benchmark/fetch-samples.sh
eval-vmaf --json-out benchmark/.cache/standard.json
eval-vmaf --ab-purify --json-out benchmark/.cache/ab_purify.json
```

(Or directly on any arbitrary video file without JSON config: `eval-vmaf clip.mp4` / `eval-vmaf --compare ref.mp4 encoded.mp4`.)

---

## 1. Standard 7-Video Suite (`balanced` / `h265`)

Command: `./benchmark/eval-vmaf.py --json-out benchmark/.cache/standard.json` (3 sample windows per video, full-file VMAF-NEG verification on re-encoded outputs).

`Health (Q_src)` combines all 4 defect classes (temporal noise, blockiness/ringing, Class 3 fake capacity, and 8-bit banding); target VMAF relaxation uses signal cleanliness (`Signal`, Classes 1/2/4) so structurally stripped clips (cropped bars, deduplicated FPS) preserve crisp quality on their remaining active frames.

| File | Source | Recommended | Action | CRF | Health (`Q_src`) | Fake (Class 3) | Source KB | Output KB | Saved | Trial VMAF-NEG | Verified VMAF-NEG | Analyze | Total Time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bbb_1080p_10s.mp4` | `1920x1080@60` | `1920x1080@60` | `keep` | 17 | 98.9 | 0 | 10,239 | 10,239 | 0.0% | 93.57 | `KEEP` | 48.6s | 48.6s |
| `bbb_fake_1080p.mp4` | `1920x1080@60` | `1920x1080@60` | `reencode` | 16 | 72.2 | 56 | 14,613 | 9,480 | **35.1%** | 93.32 | **92.29** | 65.9s | 141.1s |
| `bbb_fake_60fps.mp4` | `1920x1080@60` | `1920x1080@24` | `reencode` | 17 | 67.9 | 61 | 16,220 | 12,853 | **20.8%** | 93.41 | **91.90** | 37.9s | 93.6s |
| `bbb_letterbox.mp4` | `1920x1080@60` | `1920x800@60` | `reencode` | 17 | 85.0 | 26 | 13,075 | 10,179 | **22.1%** | 93.46 | **92.58** | 53.5s | 133.2s |
| `worker_zone_15s.mp4` | `1920x1080@60` | `1920x1080@60` | `keep` | 16 | 49.8 | 83 | 2,487 | 2,487 | 0.0% | 93.43 | `KEEP` | 80.2s | 80.2s |
| `talking_head_15s.mp4` | `768x432@12` | `640x360@12` | `reencode` | 17 | 43.0 | 69 | 1,743 | 617 | **64.6%** | 92.59 | **93.44** | 15.1s | 20.5s |
| `people_15s.mp4` | `768x432@12` | `768x432@12` | `reencode` | 22 | 48.3 | 85 | 1,908 | 444 | **76.7%** | 93.40 | **94.12** | 13.8s | 17.9s |

### Observations

- **Honest 4-class `Health (Q_src)` scoring**:
  - True 1080p60 (`bbb_1080p_10s.mp4`) scores **`98.9`** (`fake = 0`).
  - Wasteful/fake-capacity sources now properly show degraded health: `bbb_fake_1080p.mp4` (`72.2`, `fake = 56`), `bbb_fake_60fps.mp4` (`67.9`, `fake = 61`), `bbb_letterbox.mp4` (`85.0`, `fake = 26`), and soft/duplicate low-detail clips (`43.0`–`49.8`).
- **2.2× faster end-to-end runtime vs `0.1.0`**:
  - Sparse Lanczos-2 tap-gather resampling, faster 4-frame `cropdetect` (`-an -sn -dn`), and bounded cadence proxy windows cut total 7-video suite time from **`1,166s` to `535s`** (`bbb_1080p_10s.mp4`: `151.0s -> 48.6s`, **3.1× faster**).
- **Anti-bloat keep guard**: Both already-efficient sources (`bbb_1080p_10s.mp4` and `worker_zone_15s.mp4`) are correctly marked `keep`, avoiding pointless generation loss and file bloat.
- **Structural waste detection & mod-8 crop alignment**:
  - `bbb_fake_60fps.mp4` (`24`-in-`60` cadence): detected `61%` duplicate frames and reduced output frame rate `60 -> 24 fps`, saving **20.8%** at **91.90** verified VMAF-NEG.
  - `bbb_letterbox.mp4`: detected mod-8 aligned black-bar crop `crop=1920:800:0:140`, saving **22.1%** at **92.58** verified VMAF-NEG.
  - `talking_head_15s.mp4`: combined downscaling (`768x432 -> 640x360`) with mild deblocking (`deblock=filter=weak:block=8`), saving **64.6%** while hitting **93.44** verified VMAF-NEG.
  - `people_15s.mp4`: saved **76.7%** (`1,908 KB -> 444 KB`) at **94.12** verified VMAF-NEG.
- **Total bytes across the 5 re-encoded clips**: `47,559 KB -> 33,573 KB` (**-29.4%** overall) with all verified VMAF-NEG scores between `91.90` and `94.12`.

---

## 2. Reference Purification & Health-Calibrated VMAF A/B Suite (`--ab-purify`)

Command: `./benchmark/eval-vmaf.py --ab-purify --json-out benchmark/.cache/ab_purify.json` (`clean_master_720p.mp4` + 3 degraded variants derived from the same 4s 720p30 master, comparing **Naive** fixed VMAF 93.5 with no purification vs. **Smart** 4-class health calibration + Reference Purification).

| Variant | Source KB | Health (`Q_src`) | Detected Defects & Purification | Mode | CRF | Pix Fmt | Target VMAF | Output KB | Saved | VMAF vs Ref | VMAF vs Clean Master |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `CLEAN` (`clean_master_720p.mp4`) | 4,396 | 98.6 | None (`blk=0.0, rng=0.7, tmp=3.7, fake=0.0, bnd=0.0`) | Naive | 19 | `yuv420p` | 93.5 | 2,262 | +48.5% | 92.96 | 92.96 |
| `CLEAN` (`clean_master_720p.mp4`) | 4,396 | 98.6 | `purify=None` | **Smart** | 19 | `yuv420p` | 93.5 | **2,262** | **+48.5%** | 92.96 | **92.96** |
| `MOSAIC` (`dirty_mosaic.mp4`) | 2,169 | 53.9 | `blk=100.0, rng=14.0` → `deblock=filter=strong:block=8:alpha=0.12:beta=0.06` | Naive | 19 | `yuv420p` | 93.5 | 2,156 | +0.6% | 92.78 | 52.26 |
| `MOSAIC` (`dirty_mosaic.mp4`) | 2,169 | 53.9 | Health-calibrated target `93.5 -> 88.5` | **Smart** | 23 | `yuv420p` | 88.5 | **1,515** | **+30.2%** | 88.01 | **50.78** |
| `SNOW` (`dirty_snow.mp4`) | 37,831 | 87.0 | `tmp=37.2` → `hqdn3d=1.5:1.2:4.0:3.0` + 10-bit | Naive | 18 | `yuv420p10le` | 93.5 | 21,243 | +43.8% | 91.22 | 88.71 |
| `SNOW` (`dirty_snow.mp4`) | 37,831 | 87.0 | Reference-purified + 10-bit | **Smart** | 18 | `yuv420p10le` | 93.5 | **20,403** | **+46.1%** | 91.20 | **88.94** |
| `BANDING` (`dirty_banding.mp4`) | 9,809 | 94.2 | Textured animated frames (`bnd=0.0`, no smooth sky gradients) | Naive | 18 | `yuv420p` | 93.5 | 4,688 | +52.2% | 92.25 | 89.15 |
| `BANDING` (`dirty_banding.mp4`) | 9,809 | 94.2 | Conservatively leaves textured frames unfiltered | **Smart** | 18 | `yuv420p` | 93.5 | **4,686** | **+52.2%** | 92.25 | **89.15** |

### Key Takeaways

1. **Zero penalty on clean sources**: On `CLEAN` (`Q_src = 98.6`), Smart disables all purification filters and matches Naive identically (`2,262 KB`, `92.96` VMAF-NEG).
2. **Heavy MPEG-2 mosaic (`MOSAIC`)**: Naive spent almost the entire original file size (`2,156 KB`, only `+0.6%` savings) faithfully re-encoding 8×8 DCT block boundaries. Smart detected `blk = 100.0`, applied strong pre-crop `deblock`, and relaxed the VMAF target to `88.5`, cutting output size to **`1,515 KB` (`+30.2%` saved — 29.7% smaller than Naive)**.
3. **Temporal snow / sensor noise (`SNOW`)**: Smart detected `tmp = 37.17`, enabled `hqdn3d` Reference Purification + 10-bit (`yuv420p10le`), and achieved **both** a smaller file (`20,403 KB` vs `21,243 KB`, `-840 KB`) **and** higher VMAF-NEG against the clean ground-truth master (`88.94` vs `88.71`, `+0.23`).
4. **Conservative banding trigger (`BANDING`)**: On heavily textured Big Buck Bunny frames (which lack large 32×32 smooth gradient regions), the banding detector stays off to avoid softening genuine texture; dedicated smooth-gradient 8-bit stair-step detection + `gradfun` + 10-bit promotion is verified separately in `tests/test_videoquality.py`.
