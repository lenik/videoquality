from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

import eval_vmaf
import videoquality
from vq.analyze import (
    AnalysisResult,
    align_crop_box,
    analyze_frame_cadence,
    analyze_video,
    compute_ssim,
    compute_ssim_stats,
    estimate_fft_effective_resolution,
    evaluate_roundtrip_ssim_detailed,
    pick_effective_resolution,
    resample_luma,
    snap_fps,
)
from vq.batch import collect_apply_targets, preflight_check_writable
from vq.health import (
    analyze_source_health,
    calibrate_target_vmaf,
    measure_banding,
    measure_blockiness,
    measure_fake_capacity,
    measure_temporal_instability,
)
from vq.metrics import ssim_to_vmaf_approx
from vq.probe import MediaInfo, VideoStreamInfo, parse_fraction, probe_video, select_sample_windows
from vq.progress import ProgressReporter
from vq.recommend import recommend_encoding

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class PureUnitTests(unittest.TestCase):
    def test_parse_fraction(self) -> None:
        self.assertAlmostEqual(parse_fraction("30000/1001"), 29.97003, places=4)
        self.assertEqual(parse_fraction("60/1"), 60.0)
        self.assertEqual(parse_fraction("0/0"), 0.0)
        self.assertEqual(parse_fraction("N/A"), 0.0)

    def test_select_sample_windows(self) -> None:
        short = select_sample_windows(1.2, num_samples=5, sample_duration=2.0)
        self.assertEqual(short, [(0.0, 1.2)])

        long_win = select_sample_windows(600.0, num_samples=5, sample_duration=2.0)
        self.assertEqual(len(long_win), 5)
        self.assertGreaterEqual(long_win[0][0], 30.0)
        self.assertLessEqual(long_win[-1][0] + long_win[-1][1], 570.0)

    def test_ssim_identity_and_degradation(self) -> None:
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        img = 128.0 + 60.0 * np.sin(xx / 10.0) * np.cos(yy / 10.0)
        mean_id, p10_id = compute_ssim_stats(img, img)
        self.assertAlmostEqual(mean_id, 1.0, places=5)
        self.assertAlmostEqual(p10_id, 1.0, places=5)
        rng = np.random.default_rng(42)
        noisy = np.clip(img + rng.normal(0, 30, size=img.shape), 0, 255).astype(np.float32)
        self.assertLess(compute_ssim(img, noisy), 0.7)

    def test_ssim_to_vmaf_approx_monotonic(self) -> None:
        self.assertGreater(ssim_to_vmaf_approx(0.99), 94.0)
        self.assertGreater(ssim_to_vmaf_approx(0.98), ssim_to_vmaf_approx(0.95))
        self.assertLess(ssim_to_vmaf_approx(0.90), 85.0)

    def test_fft_and_roundtrip_upscaled_vs_sharp(self) -> None:
        yy, xx = np.mgrid[0:360, 0:640].astype(np.float32)
        base_360 = (
            128.0
            + 50.0 * np.sin(xx / 8.0) * np.cos(yy / 8.0)
            + 30.0 * np.sin((xx + yy) / 4.0)
        )
        base_360 = np.clip(base_360, 0.0, 255.0)
        upscaled_1080 = resample_luma(base_360, 1080, 1920)

        fft_w, fft_h = estimate_fft_effective_resolution([upscaled_1080])
        self.assertLess(fft_h, 720, f"Expected upscaled 360p FFT height < 720, got {fft_h}")

        rt_mean, rt_p10 = evaluate_roundtrip_ssim_detailed([upscaled_1080], 1920, 1080)
        _, eff_h = pick_effective_resolution(
            1920, 1080, fft_w, fft_h, rt_mean,
            ssim_threshold=0.988, roundtrip_p10_ssim=rt_p10, p10_threshold=0.955,
        )
        self.assertLessEqual(eff_h, 540, f"Expected upscaled 360p effective height <= 540, got {eff_h}")

        # Sharp native 720p frame with fine 2px grid
        sharp_720 = np.zeros((720, 1280), dtype=np.float32)
        sharp_720[::2, :] = 220.0
        sharp_720[:, ::2] = np.maximum(sharp_720[:, ::2], 180.0)
        s_fft_w, s_fft_h = estimate_fft_effective_resolution([sharp_720])
        s_rt, s_p10 = evaluate_roundtrip_ssim_detailed([sharp_720], 1280, 720)
        _, s_eff_h = pick_effective_resolution(
            1280, 720, s_fft_w, s_fft_h, s_rt,
            ssim_threshold=0.988, roundtrip_p10_ssim=s_p10, p10_threshold=0.955,
        )
        self.assertEqual(s_eff_h, 720)

    def test_frame_cadence_detection(self) -> None:
        rng = np.random.default_rng(123)
        unique_frames = [
            rng.integers(0, 256, size=(64, 64), dtype=np.uint8) for _ in range(15)
        ]
        # 15 fps content duplicated 4x into 60 fps
        clip_60_from_15 = [f for f in unique_frames for _ in range(4)]
        measured, eff, dup_ratio, _, ti = analyze_frame_cadence([clip_60_from_15], nominal_fps=60.0)
        self.assertGreater(dup_ratio, 0.7)
        self.assertEqual(eff, 15.0, f"Expected 15fps, got measured={measured}, eff={eff}")
        self.assertGreater(ti, 0.0)

        # 30 fps content duplicated 2x into 60 fps
        clip_60_from_30 = [f for f in unique_frames for _ in range(2)]
        _, eff30, dup30, _, _ = analyze_frame_cadence([clip_60_from_30], nominal_fps=60.0)
        self.assertGreater(dup30, 0.45)
        self.assertEqual(eff30, 30.0)

        # Talking-head / surveillance: static background + small moving 16x16 patch every frame -> NOT duplicate!
        bg = np.full((64, 64), 100, dtype=np.uint8)
        localized_motion = []
        for idx in range(20):
            f = bg.copy()
            f[24:40, 24:40] = (idx * 25) % 255
            localized_motion.append(f)
        _, eff_loc, dup_loc, _, _ = analyze_frame_cadence([localized_motion], nominal_fps=30.0)
        self.assertEqual(dup_loc, 0.0)
        self.assertEqual(eff_loc, 30.0)

        # Static clip
        static_clip = [unique_frames[0]] * 30
        _, eff_static, dup_static, motion_static, _ = analyze_frame_cadence([static_clip], nominal_fps=30.0)
        self.assertEqual(dup_static, 1.0)
        self.assertEqual(motion_static, 0.0)
        self.assertLessEqual(eff_static, 10.0)

    def test_snap_fps(self) -> None:
        self.assertEqual(snap_fps(15.0, 60.0), 15.0)
        self.assertEqual(snap_fps(30.0, 60.0), 30.0)
        self.assertEqual(snap_fps(29.8, 30.0), 30.0)
        self.assertEqual(snap_fps(23.5, 60.0), 24.0)
        self.assertEqual(snap_fps(23.5, 59.94), 23.976)

    def test_align_crop_box_mod8(self) -> None:
        # 1338x800 at x=42 inside 1422x800 -> rounds down to mod-8 width 1336x800
        box = align_crop_box(1422, 800, 42, 0, 42 + 1338, 800)
        self.assertIsNotNone(box)
        assert box is not None
        self.assertEqual((box.width, box.height, box.x, box.y), (1336, 800, 42, 0))
        self.assertEqual(box.width % 8, 0)
        self.assertEqual(box.height % 8, 0)
        self.assertEqual(box.x % 2, 0)
        self.assertEqual(box.y % 2, 0)

        # Both dimensions non-mod-8 -> symmetric even offset trim
        box2 = align_crop_box(1920, 1080, 100, 140, 100 + 1342, 140 + 798)
        self.assertIsNotNone(box2)
        assert box2 is not None
        self.assertEqual((box2.width, box2.height, box2.x, box2.y), (1336, 792, 102, 142))

        # Full-frame (no real bars) stays None instead of spuriously trimming to mod-8
        self.assertIsNone(align_crop_box(1338, 800, 0, 0, 1338, 800))

    def test_source_health_four_defect_classes(self) -> None:
        rng = np.random.default_rng(99)
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        clean = np.clip(40.0 + xx * 0.25 + yy * 0.15, 0, 255).astype(np.uint8)

        # Clean image: low blockiness, low banding, high health
        self.assertLess(measure_blockiness([clean]), 10.0)
        self.assertLess(measure_banding([clean]), 10.0)

        # Class 2: Heavy 8x8 mosaic blockiness
        blocky = clean.copy()
        for by in range(0, 256, 8):
            for bx in range(0, 256, 8):
                blocky[by : by + 8, bx : bx + 8] = int(
                    np.clip(float(clean[by : by + 8, bx : bx + 8].mean()) + rng.integers(-12, 13), 0, 255)
                )
        self.assertGreater(measure_blockiness([blocky]), 50.0)

        # Class 1: Temporal noise / snow in flat static regions
        noisy_clip = [
            np.clip(clean.astype(np.float32) + rng.normal(0, 10.0, size=clean.shape), 0, 255).astype(np.uint8)
            for _ in range(8)
        ]
        self.assertGreater(measure_temporal_instability([noisy_clip], spatial_noise=6.0), 40.0)

        # Class 4: 8-bit stair-step color banding with +/-1 codec dither
        banded = np.clip(
            np.floor(clean.astype(np.float32) / 8.0) * 8.0 + rng.integers(-1, 2, size=clean.shape),
            0, 255,
        ).astype(np.uint8)
        self.assertGreater(measure_banding([banded]), 40.0)

        # Adaptive purification + 10-bit promotion + target VMAF calibration
        h_dirty = analyze_source_health([blocky], [noisy_clip], spatial_noise=6.0, enable_purify=True)
        self.assertLess(h_dirty.health_score, 75.0)
        self.assertEqual(h_dirty.fake_capacity, 0.0)
        self.assertTrue(h_dirty.prefer_10bit)
        self.assertIsNotNone(h_dirty.purify_vf)
        assert h_dirty.purify_vf is not None
        self.assertIn("deblock", h_dirty.purify_vf)
        self.assertIn("hqdn3d", h_dirty.purify_vf)
        self.assertEqual(calibrate_target_vmaf(93.5, 95.0), 93.5)
        self.assertLess(calibrate_target_vmaf(93.5, 55.0), 90.0)

        # Class 3: Fake capacity (upscaled resolution, duplicate FPS, black bars)
        self.assertEqual(
            measure_fake_capacity((1920, 1080), (1920, 1080), (1920, 1080), duplicate_ratio=0.05),
            0.0,
        )
        fake_upscale = measure_fake_capacity((1920, 1080), (1920, 1080), (1280, 720), duplicate_ratio=0.0)
        self.assertGreater(fake_upscale, 50.0)
        fake_fps = measure_fake_capacity((1920, 1080), (1920, 1080), (1920, 1080), duplicate_ratio=0.60)
        self.assertAlmostEqual(fake_fps, 60.0, places=1)
        fake_bars = measure_fake_capacity((1920, 1080), (1920, 800), (1920, 800), duplicate_ratio=0.0)
        self.assertGreater(fake_bars, 20.0)

        # Overall health_score drops for fake capacity while signal_health stays clean
        h_fake = analyze_source_health(
            [clean],
            [],
            spatial_noise=0.5,
            source_size=(1920, 1080),
            active_size=(1920, 1080),
            effective_size=(1280, 720),
            duplicate_ratio=0.0,
        )
        self.assertGreater(h_fake.fake_capacity, 50.0)
        self.assertGreater(h_fake.signal_health, 95.0)
        self.assertLess(h_fake.health_score, 75.0)

    def test_keep_guard_when_already_optimal(self) -> None:
        media = MediaInfo(
            path="tiny.mp4",
            format_name="mp4",
            duration=10.0,
            size_bytes=120_000,
            total_bitrate=96_000,
            video=VideoStreamInfo(
                index=0, codec="hevc", width=1280, height=720, sar="1:1", dar="16:9",
                r_fps=30.0, avg_fps=30.0, fps=30.0, pix_fmt="yuv420p", bit_depth=8,
                bitrate=96_000, color_space="", color_transfer="", color_primaries="",
                color_range="", rotation=0, is_hdr=False,
            ),
            audio=None,
        )
        analysis = AnalysisResult(
            source_width=1280, source_height=720, active_width=1280, active_height=720,
            crop=None, fft_width=1280, fft_height=720,
            roundtrip_ssim={720: 1.0, 540: 0.94},
            roundtrip_p10_ssim={720: 1.0, 540: 0.88},
            effective_width=1280, effective_height=720, nominal_fps=30.0,
            measured_unique_fps=30.0, effective_fps=30.0, duplicate_ratio=0.0,
            si=45.0, ti=10.0, spatial_complexity=40.0, temporal_motion=30.0,
            noise_level=1.0, content_type="standard", samples_used=3,
        )
        rec = recommend_encoding(media, analysis, quality_tier="balanced", codec="h265", fast=True)
        self.assertEqual(rec.action, "keep")
        self.assertIsNotNone(rec.maxrate)
        self.assertIn("-maxrate", rec.ffmpeg_cmd)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not installed")
class SyntheticVideoIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="vq_test_")
        self.dir = self.tmp.name

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run_ffmpeg(self, args: list[str]) -> None:
        proc = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], capture_output=True, text=True)
        if proc.returncode != 0:
            self.fail(f"ffmpeg failed: {proc.stderr}")

    def test_upscaled_blurry_1080p_from_360p(self) -> None:
        src = os.path.join(self.dir, "upscaled_1080p.mp4")
        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2",
            "-vf", "scale=1920:1080:flags=bilinear,gblur=sigma=2.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            src,
        ])
        media = probe_video(src)
        self.assertEqual((media.video.width, media.video.height), (1920, 1080))
        analysis = analyze_video(media, num_samples=2, sample_duration=1.0, enable_crop=False)
        self.assertLessEqual(
            analysis.effective_height,
            720,
            f"Expected upscaled blurry 1080p to downscale <= 720p, got {analysis.effective_height}p",
        )

    def test_duplicated_60fps_from_15fps(self) -> None:
        src = os.path.join(self.dir, "dup_60fps.mp4")
        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15:duration=3",
            "-vf", "fps=60",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            src,
        ])
        media = probe_video(src)
        self.assertAlmostEqual(media.video.fps, 60.0, places=1)
        analysis = analyze_video(media, num_samples=2, sample_duration=1.5, enable_crop=False)
        self.assertGreater(analysis.duplicate_ratio, 0.6)
        self.assertLessEqual(analysis.effective_fps, 20.0)

    def test_letterbox_crop_detection(self) -> None:
        src = os.path.join(self.dir, "letterbox.mp4")
        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=2",
            "-vf", "pad=640:480:0:60:black",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            src,
        ])
        media = probe_video(src)
        analysis = analyze_video(media, num_samples=2, sample_duration=1.0, enable_crop=True)
        self.assertIsNotNone(analysis.crop)
        assert analysis.crop is not None
        self.assertLessEqual(abs(analysis.crop.height - 360), 4)
        self.assertEqual(analysis.crop.width, 640)

    def test_cli_json_and_transcode(self) -> None:
        src = os.path.join(self.dir, "clip.mp4")
        out = os.path.join(self.dir, "clip.opt.mp4")
        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
            src,
        ])

        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = videoquality.main(["videoquality", "--fast", "--samples", "2", "--json", src])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("si", payload["analysis"])
        self.assertIn("ti", payload["analysis"])
        self.assertIn("target_vmaf", payload["recommendation"])
        self.assertIn("ffmpeg_cmd", payload["recommendation"])

        buf2 = io.StringIO()
        with mock.patch("sys.stdout", buf2):
            rc2 = videoquality.main([
                "videoquality", "--fast", "--samples", "2",
                "-c", "h264", "--preset", "ultrafast", "--force", "--quiet",
                "-o", out, src,
            ])
        self.assertEqual(rc2, 0)
        self.assertTrue(os.path.isfile(out))
        out_media = probe_video(out)
        self.assertGreater(out_media.size_bytes, 0)
        self.assertEqual(out_media.video.codec, "h264")

    def test_collect_apply_targets_and_preflight(self) -> None:
        root = os.path.join(self.dir, "tree")
        sub = os.path.join(root, "nested")
        os.makedirs(sub, exist_ok=True)

        sample = os.path.join(self.dir, "sample.mp4")
        f1 = os.path.join(root, "a.mp4")
        f2 = os.path.join(sub, "b.MP4")
        ignored_ext = os.path.join(sub, "c.mkv")
        ignored_tmp = os.path.join(sub, ".videoquality.123.mp4")
        for p in (sample, f1, f2, ignored_ext, ignored_tmp):
            with open(p, "wb") as fh:
                fh.write(b"dummy")

        # Without -r, directory argument must fail
        with self.assertRaises(ValueError):
            collect_apply_targets(sample, [root], recursive=False)

        # With -r, match extension case-insensitively and skip temp/other extensions
        targets = collect_apply_targets(sample, [root], recursive=True)
        self.assertEqual(targets, [f1, f2])

        # Read-only target fails pre-flight BEFORE probing/analyzing sample
        os.chmod(f2, 0o444)
        try:
            errs = preflight_check_writable(targets)
            self.assertEqual(len(errs), 1)
            self.assertIn("b.MP4", errs[0])

            err_buf = io.StringIO()
            with mock.patch("videoquality.probe_video") as mock_probe, mock.patch("sys.stderr", err_buf):
                rc = videoquality.main(["videoquality", "-a", "-r", sample, root])
            self.assertEqual(rc, 1)
            mock_probe.assert_not_called()
            self.assertIn("pre-flight writability check failed", err_buf.getvalue())
        finally:
            os.chmod(f2, 0o644)

    def test_apply_recursive_atomic_and_progress(self) -> None:
        batch_dir = os.path.join(self.dir, "batch")
        sub_dir = os.path.join(batch_dir, "sub")
        os.makedirs(sub_dir, exist_ok=True)

        sample = os.path.join(self.dir, "sample_apply.mp4")
        t1 = os.path.join(batch_dir, "clip1.mp4")
        t2 = os.path.join(sub_dir, "clip2.MP4")
        untouched = os.path.join(sub_dir, "other.mkv")

        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
            "-pix_fmt", "yuv420p", sample,
        ])
        for dst in (t1, t2):
            with open(sample, "rb") as src_fh, open(dst, "wb") as dst_fh:
                dst_fh.write(src_fh.read())
        with open(untouched, "wb") as fh:
            fh.write(b"untouched-mkv")

        orig_ino1 = os.stat(t1).st_ino
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
            rc = videoquality.main([
                "videoquality", "-a", "-r", "--progress", "--json",
                "--fast", "--samples", "2",
                "-c", "h264", "--preset", "ultrafast", "--force",
                sample, batch_dir,
            ])

        self.assertEqual(rc, 0, msg=err_buf.getvalue())
        # JSON stdout must stay clean even with --progress
        data = json.loads(out_buf.getvalue())
        self.assertEqual(data["summary"]["total_files"], 2)
        self.assertEqual(data["summary"]["encoded"], 2)
        self.assertEqual(len(data["targets"]), 2)

        # Progress bar + status messages emitted on stderr
        stderr_text = err_buf.getvalue()
        self.assertIn("[videoquality]", stderr_text)
        self.assertIn("%", stderr_text)
        self.assertIn("[#", stderr_text)

        # Atomic replace produced a new inode and valid videos, with no leftover tmp files
        self.assertNotEqual(os.stat(t1).st_ino, orig_ino1)
        for dst in (t1, t2):
            m = probe_video(dst)
            self.assertGreater(m.size_bytes, 0)
            self.assertEqual(m.video.codec, "h264")
        with open(untouched, "rb") as fh:
            self.assertEqual(fh.read(), b"untouched-mkv")
        for root_dir, _, fnames in os.walk(batch_dir):
            for fn in fnames:
                self.assertFalse(fn.startswith(".videoquality."), f"leftover temp file: {root_dir}/{fn}")

    def test_progress_reporter_formatting(self) -> None:
        buf = io.StringIO()
        rep = ProgressReporter(enabled=True, verbosity=3, stream=buf, bar_width=10)
        rep.status("hello")
        rep.info("phase one")
        rep.detail("trial 1")
        rep.cmd(["ffmpeg", "-i", "a.mp4"])
        rep.bar("work", 5, 10, "(half)")
        rep.bar("work", 10, 10, "(done)")
        rep.finish_bar("all done")
        out = buf.getvalue()
        self.assertIn("[videoquality] hello", out)
        self.assertIn("phase one", out)
        self.assertIn("trial 1", out)
        self.assertIn("$ ffmpeg -i a.mp4", out)
        self.assertIn("[#####-----]  50% work (half)", out)
        self.assertIn("[##########] 100% work (done)", out)
        self.assertIn("[videoquality] all done", out)

    def test_verbose_cli_emits_live_stderr(self) -> None:
        src = os.path.join(self.dir, "verb.mp4")
        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
            src,
        ])
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
            rc = videoquality.main(["videoquality", "-vvv", "--fast", "--samples", "2", src])
        self.assertEqual(rc, 0)
        err = err_buf.getvalue()
        self.assertIn("$ ffprobe", err)
        self.assertIn("$ ffmpeg", err)
        self.assertIn("Round-trip SSIM:", err)
        self.assertIn("Health:", err)

    def test_eval_vmaf_cmdline_compare_and_benchmark(self) -> None:
        ref = os.path.join(self.dir, "ref.mp4")
        dist = os.path.join(self.dir, "dist.mp4")
        self._run_ffmpeg([
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
            ref,
        ])
        self._run_ffmpeg([
            "-i", ref,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            dist,
        ])

        # Direct --compare mode without any JSON config
        cmp_buf = io.StringIO()
        with mock.patch("sys.stdout", cmp_buf):
            rc1 = eval_vmaf.main(["eval-vmaf", "--compare", "--json", "--quiet", ref, dist])
        self.assertEqual(rc1, 0)
        cmp_rows = json.loads(cmp_buf.getvalue())
        self.assertEqual(len(cmp_rows), 1)
        self.assertEqual(cmp_rows[0]["mode"], "compare")
        self.assertIsNotNone(cmp_rows[0]["score"])
        self.assertGreater(cmp_rows[0]["score"], 50.0)

        # End-to-end single-file benchmark mode without any JSON config
        bench_buf = io.StringIO()
        with mock.patch("sys.stdout", bench_buf):
            rc2 = eval_vmaf.main([
                "eval-vmaf", "--fast", "--samples", "2",
                "-c", "h264", "--preset", "ultrafast", "--force", "--json", "--quiet",
                ref,
            ])
        self.assertEqual(rc2, 0)
        bench_rows = json.loads(bench_buf.getvalue())
        self.assertEqual(len(bench_rows), 1)
        self.assertEqual(bench_rows[0]["file"], "ref.mp4")
        self.assertFalse(bench_rows[0]["encode"]["skipped"])
        self.assertIsNotNone(bench_rows[0]["encode"]["verified_score"])


if __name__ == "__main__":
    unittest.main()
