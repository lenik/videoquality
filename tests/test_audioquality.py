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

import audioquality
import videoquality
from aq.analyze import (
    analyze_audio,
    analyze_audio_pcm,
    analyze_channels,
    analyze_spectrum,
    estimate_effective_bit_depth,
    snap_sample_rate,
)
from aq.metrics import detect_visqol_backend, measure_audio_quality, parse_visqol_mos
from aq.probe import AudioMediaInfo, AudioTrackInfo, probe_audio
from aq.recommend import recommend_audio_encoding
from vq.profile import default_profile_path, load_profile, resolve_profile_arg

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class AudioPureUnitTests(unittest.TestCase):
    def test_analyze_channels_modes(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        sig_a = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
        sig_b = 0.4 * np.sin(2.0 * np.pi * 660.0 * t + 1.1)

        # Dual-mono fake stereo
        dual_mono = np.stack([sig_a, sig_a], axis=1)
        eff_ch, mode, af, corr, sm_db, _ = analyze_channels(dual_mono)
        self.assertEqual(eff_ch, 1)
        self.assertEqual(mode, "dual_mono")
        self.assertIsNone(af)
        self.assertGreater(corr, 0.999)
        self.assertLess(sm_db, -40.0)

        # True stereo
        true_stereo = np.stack([sig_a, sig_b], axis=1)
        eff_ch, mode, af, corr, sm_db, _ = analyze_channels(true_stereo)
        self.assertEqual(eff_ch, 2)
        self.assertEqual(mode, "true_stereo")
        self.assertIsNone(af)
        self.assertLess(abs(corr), 0.2)

        # One silent channel
        one_dead = np.stack([sig_a, np.zeros_like(sig_a)], axis=1)
        eff_ch, mode, af, _, _, _ = analyze_channels(one_dead)
        self.assertEqual(eff_ch, 1)
        self.assertEqual(mode, "one_channel_silent")
        self.assertEqual(af, "pan=mono|c0=c0")

        # Fake 5.1 surround (only L/R active)
        fake_51 = np.zeros((sr, 6), dtype=np.float32)
        fake_51[:, 0] = sig_a
        fake_51[:, 1] = sig_b
        eff_ch, mode, _, _, _, _ = analyze_channels(fake_51)
        self.assertEqual(eff_ch, 2)
        self.assertEqual(mode, "fake_surround_stereo")

        # Pure silence
        silent = np.zeros((sr, 2), dtype=np.float32)
        eff_ch, mode, _, _, _, _ = analyze_channels(silent)
        self.assertEqual(eff_ch, 1)
        self.assertEqual(mode, "silent")

    def test_analyze_spectrum_bandwidth_and_brickwall(self) -> None:
        # 48 kHz signal with energy only up to 3.4 kHz (telephone/speech band)
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        voice = (
            0.3 * np.sin(2.0 * np.pi * 400.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 2600.0 * t)
            + 0.1 * np.sin(2.0 * np.pi * 3400.0 * t)
        ).astype(np.float32)
        bw, eff_sr, brickwall, _, _, speech_ratio, hf_ratio = analyze_spectrum(voice, sr)
        self.assertLessEqual(bw, 4500)
        self.assertLessEqual(eff_sr, 16000)
        self.assertTrue(brickwall)
        self.assertGreater(speech_ratio, 0.85)
        self.assertLess(hf_ratio, 0.02)

        # Full-bandwidth 48 kHz broadband signal up to 20 kHz
        rng = np.random.default_rng(7)
        broadband = (rng.normal(0.0, 0.2, size=sr * 2)).astype(np.float32)
        bw_full, eff_sr_full, brick_full, _, flatness, _, hf_full = analyze_spectrum(broadband, sr)
        self.assertGreaterEqual(bw_full, 20000)
        self.assertEqual(eff_sr_full, 48000)
        self.assertFalse(brick_full)
        self.assertGreater(flatness, 0.4)
        self.assertGreater(hf_full, 0.3)

    def test_snap_sample_rate_never_upsamples(self) -> None:
        self.assertEqual(snap_sample_rate(3500, 48000), 8000)
        self.assertEqual(snap_sample_rate(7000, 48000), 16000)
        self.assertEqual(snap_sample_rate(19000, 44100), 44100)
        self.assertEqual(snap_sample_rate(20000, 96000), 48000)
        self.assertEqual(snap_sample_rate(12000, 22050), 22050)

    def test_effective_bit_depth_padded_24bit(self) -> None:
        rng = np.random.default_rng(99)
        ints16 = rng.integers(-30000, 30000, size=(8192, 2), dtype=np.int16)
        padded = (ints16.astype(np.float32) / 32768.0)
        self.assertEqual(estimate_effective_bit_depth(padded, 24), 16)

        true24 = padded + rng.uniform(-1e-4, 1e-4, size=padded.shape).astype(np.float32)
        self.assertEqual(estimate_effective_bit_depth(true24, 24), 24)

    def test_analyze_pcm_and_recommend_bloated_wav_vs_optimal_opus(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        # Speech-like signal with pauses in dual-mono 48 kHz
        env = np.where((t % 0.5) < 0.35, 1.0, 0.0).astype(np.float32)
        voice = env * (
            0.35 * np.sin(2.0 * np.pi * 350.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 1100.0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
        )
        pcm = np.stack([voice, voice], axis=1).astype(np.float32)

        analysis = analyze_audio_pcm(
            [pcm],
            sample_rate=48000,
            source_channels=2,
            nominal_bit_depth=16,
            is_lossless=True,
        )
        self.assertEqual(analysis.content_type, "speech")
        self.assertEqual(analysis.effective_channels, 1)
        self.assertEqual(analysis.channel_mode, "dual_mono")
        self.assertLessEqual(analysis.effective_sample_rate, 16000)
        self.assertGreater(analysis.health.fake_capacity, 40.0)

        wav_media = AudioMediaInfo(
            path="/tmp/speech.wav",
            format_name="wav",
            duration=60.0,
            size_bytes=int(48000 * 2 * 2 * 60),
            total_bitrate=1_536_000,
            has_video=False,
            audio_stream_count=1,
            audio=AudioTrackInfo(
                index=0,
                audio_index=0,
                codec="pcm_s16le",
                profile="",
                channels=2,
                channel_layout="stereo",
                sample_rate=48000,
                sample_fmt="s16",
                bit_depth=16,
                bitrate=1_536_000,
                duration=60.0,
                is_lossless=True,
                language="",
                title="",
            ),
        )
        rec = recommend_audio_encoding(wav_media, analysis, quality_tier="balanced", codec="auto")
        self.assertEqual(rec.action, "reencode")
        self.assertEqual(rec.codec, "opus")
        self.assertEqual(rec.channels, 1)
        self.assertLessEqual(rec.sample_rate, 16000)
        self.assertLessEqual(rec.bitrate, 48_000)
        self.assertEqual(rec.application, "voip")
        self.assertGreater(rec.savings_percent, 90.0)

        # Already optimal mono 16kHz 24kbps opus -> keep
        opus_media = AudioMediaInfo(
            path="/tmp/speech.opus",
            format_name="ogg",
            duration=60.0,
            size_bytes=int((24_000 * 60) / 8),
            total_bitrate=24_000,
            has_video=False,
            audio_stream_count=1,
            audio=AudioTrackInfo(
                index=0,
                audio_index=0,
                codec="opus",
                profile="",
                channels=1,
                channel_layout="mono",
                sample_rate=16000,
                sample_fmt="fltp",
                bit_depth=0,
                bitrate=24_000,
                duration=60.0,
                is_lossless=False,
                language="",
                title="",
            ),
        )
        mono_analysis = analyze_audio_pcm(
            [voice[:, np.newaxis].astype(np.float32)],
            sample_rate=16000,
            source_channels=1,
            is_lossless=False,
        )
        rec_keep = recommend_audio_encoding(opus_media, mono_analysis, quality_tier="balanced", codec="auto")
        self.assertEqual(rec_keep.action, "keep")
        self.assertEqual(rec_keep.encoder, "copy")

    def test_four_dimension_matrix_and_mp3_vbr_and_visqol(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / sr
        rng = np.random.default_rng(11)
        # True stereo speech-band audio
        env = np.where((t % 0.5) < 0.35, 1.0, 0.0).astype(np.float32)
        sig_l = env * (0.3 * np.sin(2.0 * np.pi * 450.0 * t) + 0.2 * np.sin(2.0 * np.pi * 1400.0 * t))
        sig_r = env * (0.3 * np.sin(2.0 * np.pi * 550.0 * t + 0.7) + 0.2 * np.sin(2.0 * np.pi * 1900.0 * t))
        speech_stereo = analyze_audio_pcm(
            [np.stack([sig_l, sig_r], axis=1).astype(np.float32)],
            sample_rate=sr,
            source_channels=2,
            is_lossless=False,
        )
        self.assertEqual(speech_stereo.content_type, "speech")
        self.assertEqual(speech_stereo.effective_channels, 2)

        def _make_media(codec: str, channels: int, bitrate: int, has_video: bool = True) -> AudioMediaInfo:
            return AudioMediaInfo(
                path="/tmp/test.mp4",
                format_name="mov,mp4",
                duration=60.0,
                size_bytes=int((bitrate * 60) / 8),
                total_bitrate=bitrate,
                has_video=has_video,
                audio_stream_count=1,
                audio=AudioTrackInfo(
                    index=1 if has_video else 0,
                    audio_index=0,
                    codec=codec,
                    profile="",
                    channels=channels,
                    channel_layout="5.1" if channels == 6 else ("stereo" if channels == 2 else "mono"),
                    sample_rate=48000,
                    sample_fmt="fltp",
                    bit_depth=0,
                    bitrate=bitrate,
                    duration=60.0,
                    is_lossless=False,
                    language="",
                    title="",
                ),
            )

        # Rule 1: Opus in MP4 (h265) MUST transcode to AAC for browser/Safari compatibility
        rec_mp4_opus = recommend_audio_encoding(
            _make_media("opus", 2, 96_000),
            speech_stereo,
            quality_tier="balanced",
            codec="auto",
            video_codec="h265",
        )
        self.assertEqual(rec_mp4_opus.action, "reencode")
        self.assertEqual(rec_mp4_opus.codec, "aac")

        # Rule 2: True 5.1 surround downmixes to 2ch by default, retained with keep_surround=True
        true_51_pcm = rng.normal(0.0, 0.15, size=(sr, 6)).astype(np.float32)
        analysis_51 = analyze_audio_pcm([true_51_pcm], sample_rate=sr, source_channels=6)
        self.assertEqual(analysis_51.effective_channels, 6)
        rec_51_default = recommend_audio_encoding(
            _make_media("aac", 6, 384_000),
            analysis_51,
            quality_tier="balanced",
            video_codec="h265",
        )
        self.assertEqual(rec_51_default.action, "reencode")
        self.assertEqual(rec_51_default.channels, 2)

        rec_51_keep = recommend_audio_encoding(
            _make_media("aac", 6, 384_000),
            analysis_51,
            quality_tier="balanced",
            video_codec="h265",
            keep_surround=True,
        )
        self.assertEqual(rec_51_keep.channels, 6)

        # Rule 3: 128k stereo AAC speech -> keep in balanced/high, compress in compact
        aac_128 = _make_media("aac", 2, 128_000)
        rec_bal = recommend_audio_encoding(aac_128, speech_stereo, quality_tier="balanced", video_codec="h265")
        self.assertEqual(rec_bal.action, "keep")
        self.assertEqual(rec_bal.encoder, "copy")

        rec_high = recommend_audio_encoding(aac_128, speech_stereo, quality_tier="high", video_codec="h265")
        self.assertEqual(rec_high.action, "keep")

        rec_compact = recommend_audio_encoding(aac_128, speech_stereo, quality_tier="compact", video_codec="h265")
        self.assertEqual(rec_compact.action, "reencode")
        self.assertLessEqual(rec_compact.bitrate, 96_000)

        # Rule 4: 192k AAC with 300k screencast video (audio share 39% > 20%) -> compress to <= 96k
        aac_192 = _make_media("aac", 2, 192_000)
        rec_imb_speech = recommend_audio_encoding(
            aac_192,
            speech_stereo,
            quality_tier="high",
            video_codec="h265",
            video_bitrate_bps=300_000,
            video_content_type="screencast",
        )
        self.assertEqual(rec_imb_speech.action, "reencode")
        self.assertLessEqual(rec_imb_speech.bitrate, 96_000)

        # Broadband music 192k AAC with 300k video -> compress to <= 128k
        music_stereo = analyze_audio_pcm(
            [rng.normal(0.0, 0.2, size=(sr, 2)).astype(np.float32)],
            sample_rate=sr,
            source_channels=2,
        )
        rec_imb_music = recommend_audio_encoding(
            aac_192,
            music_stereo,
            quality_tier="high",
            video_codec="h265",
            video_bitrate_bps=300_000,
            video_content_type="normal",
        )
        self.assertEqual(rec_imb_music.action, "reencode")
        self.assertLessEqual(rec_imb_music.bitrate, 128_000)

        # MP3 VBR (-q:a)
        rec_mp3 = recommend_audio_encoding(
            _make_media("pcm_s16le", 2, 1_536_000, has_video=False),
            music_stereo,
            quality_tier="balanced",
            codec="mp3",
            output_path="/tmp/out.mp3",
        )
        self.assertEqual(rec_mp3.encoder, "libmp3lame")
        self.assertEqual(rec_mp3.vbr_quality, 4)
        self.assertIn("-q:a 4", rec_mp3.ffmpeg_cmd)
        self.assertNotIn("-b:a", rec_mp3.ffmpeg_cmd)

        # Optional ViSQOL parser and unavailable fallback
        self.assertEqual(parse_visqol_mos("ViSQOL v3\nMOS-LQO: 4.5321\n"), 4.532)
        self.assertIsNone(parse_visqol_mos("no score here"))
        with mock.patch("shutil.which", return_value=None), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VISQOL_BIN", None)
            self.assertEqual(detect_visqol_backend(None), ("unavailable", None))
            self.assertEqual(measure_audio_quality("/nonexistent", "/nonexistent"), (None, None))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe required for integration tests")
class AudioFFmpegIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="aq_test_")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _run(self, cmd: list[str]) -> None:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            self.fail(f"Command failed: {' '.join(cmd)}\n{proc.stderr}")

    def test_standalone_audioquality_bloated_wav_to_opus(self) -> None:
        wav_path = os.path.join(self.tmpdir, "voice_bloated.wav")
        out_path = os.path.join(self.tmpdir, "voice_opt.opus")
        # Create a 4s 48kHz stereo dual-mono speech-band WAV
        self._run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "sine=frequency=600:sample_rate=48000:duration=4",
            "-af", "aformat=channel_layouts=stereo",
            "-c:a", "pcm_s16le",
            wav_path,
        ])

        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = audioquality.main(["audioquality", "--json", wav_path, "-o", out_path])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["analysis"]["channel_mode"], "dual_mono")
        self.assertEqual(payload["analysis"]["effective_channels"], 1)
        self.assertEqual(payload["recommendation"]["action"], "reencode")
        self.assertEqual(payload["recommendation"]["codec"], "opus")
        self.assertEqual(payload["recommendation"]["channels"], 1)
        self.assertFalse(payload["encode"]["skipped"])
        self.assertTrue(os.path.isfile(out_path))
        self.assertLess(os.path.getsize(out_path), os.path.getsize(wav_path) * 0.25)

        probed_out = probe_audio(out_path)
        self.assertEqual(probed_out.audio.codec, "opus")
        self.assertEqual(probed_out.audio.channels, 1)

    def test_standalone_audioquality_video_audio_remux(self) -> None:
        vid_path = os.path.join(self.tmpdir, "clip.mkv")
        out_vid = os.path.join(self.tmpdir, "clip_fixed.mp4")
        self._run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=48000:duration=3",
            "-af", "aformat=channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-c:a", "pcm_s16le",
            vid_path,
        ])

        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = audioquality.main(["audioquality", "--json", vid_path, "-o", out_vid])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["media"]["has_video"])
        self.assertEqual(payload["recommendation"]["codec"], "aac")
        self.assertEqual(payload["recommendation"]["channels"], 1)
        self.assertIn("-c:v copy", payload["recommendation"]["ffmpeg_cmd"])
        self.assertTrue(os.path.isfile(out_vid))

        probed_out = probe_audio(out_vid)
        self.assertTrue(probed_out.has_video)
        self.assertEqual(probed_out.audio.codec, "aac")
        self.assertEqual(probed_out.audio.channels, 1)

    def test_videoquality_integrates_audio_analysis(self) -> None:
        vid_path = os.path.join(self.tmpdir, "video_with_bloated_audio.mkv")
        out_vid = os.path.join(self.tmpdir, "video_opt.mp4")
        self._run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000:duration=3",
            "-af", "aformat=channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
            "-c:a", "pcm_s16le",
            vid_path,
        ])

        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = videoquality.main([
                "videoquality", "--fast", "--json", "--force",
                vid_path, "-o", out_vid,
            ])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        rec = payload["recommendation"]
        self.assertIsNotNone(rec["audio_analysis"])
        self.assertIsNotNone(rec["audio_recommendation"])
        self.assertEqual(rec["audio_analysis"]["channel_mode"], "dual_mono")
        self.assertEqual(rec["audio_channels"], 1)
        self.assertIn("-ac 1", rec["ffmpeg_cmd"])
        self.assertTrue(os.path.isfile(out_vid))

        probed_out = probe_audio(out_vid)
        self.assertEqual(probed_out.audio.channels, 1)
        self.assertEqual(probed_out.audio.codec, "aac")

    def test_profile_save_load_and_cross_tool_behavior(self) -> None:
        # Pure resolver checks
        self.assertEqual(resolve_profile_arg(None, ["a.mp4"]), (None, ["a.mp4"]))
        self.assertEqual(resolve_profile_arg("", ["a.mp4"]), ("a.mp4.prof", ["a.mp4"]))
        self.assertEqual(resolve_profile_arg("a.mp4", []), ("a.mp4.prof", ["a.mp4"]))
        self.assertEqual(resolve_profile_arg("custom.prof", ["a.mp4"]), ("custom.prof", ["a.mp4"]))

        vid_path = os.path.join(self.tmpdir, "sample.mkv")
        out_vid = os.path.join(self.tmpdir, "out.mp4")
        out_aud = os.path.join(self.tmpdir, "out.opus")
        prof_path = default_profile_path(vid_path)
        self._run([
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000:duration=2",
            "-af", "aformat=channel_layouts=stereo",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16",
            "-c:a", "pcm_s16le",
            vid_path,
        ])

        # 1. videoquality -p (default <sample>.prof) creates unified video+audio profile
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = videoquality.main(["videoquality", "--fast", "--json", "-p", vid_path])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.isfile(prof_path))
        prof = load_profile(prof_path)
        self.assertEqual(prof.created_by, "videoquality")
        self.assertIsNotNone(prof.video_analysis)
        self.assertIsNotNone(prof.video_recommendation)
        self.assertIsNotNone(prof.audio_analysis)
        self.assertIsNotNone(prof.audio_recommendation)

        # 2. videoquality -p <prof> loads directly without calling analyze_video
        buf2 = io.StringIO()
        with mock.patch("videoquality.analyze_video", side_effect=AssertionError("should not analyze")), \
             mock.patch("sys.stdout", buf2):
            rc2 = videoquality.main([
                "videoquality", "--json", "--force", "-p", prof_path, vid_path, "-o", out_vid,
            ])
        self.assertEqual(rc2, 0)
        self.assertTrue(os.path.isfile(out_vid))

        # 3. audioquality -p <prof> reuses the audio section from videoquality's profile
        buf3 = io.StringIO()
        with mock.patch("audioquality.analyze_audio", side_effect=AssertionError("should not analyze")), \
             mock.patch("sys.stdout", buf3):
            rc3 = audioquality.main([
                "audioquality", "--json", "--force", "-p", prof_path, vid_path, "-o", out_aud,
            ])
        self.assertEqual(rc3, 0)
        self.assertTrue(os.path.isfile(out_aud))

        # 4. audioquality-only profile rejected cleanly by videoquality with helpful guidance
        audio_only_prof = os.path.join(self.tmpdir, "audio_only.prof")
        buf4 = io.StringIO()
        with mock.patch("sys.stdout", buf4):
            rc4 = audioquality.main(["audioquality", "--json", "-p", audio_only_prof, vid_path])
        self.assertEqual(rc4, 0)
        self.assertTrue(os.path.isfile(audio_only_prof))

        err_buf = io.StringIO()
        with mock.patch("sys.stderr", err_buf):
            rc5 = videoquality.main(["videoquality", "-p", audio_only_prof, vid_path])
        self.assertEqual(rc5, 1)
        self.assertIn("Delete it and re-run videoquality", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
