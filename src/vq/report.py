# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Human-readable report formatter for videoquality CLI."""

from __future__ import annotations

import builtins

from vq.analyze import AnalysisResult
from vq.encode import EncodeResult
from vq.fmt import format_bitrate, format_bytes, format_duration
from vq.probe import MediaInfo
from vq.recommend import Recommendation

if not hasattr(builtins, "_"):
    builtins._ = lambda s: s  # type: ignore[attr-defined]


def format_report(
    media: MediaInfo,
    analysis: AnalysisResult,
    rec: Recommendation,
    encode_res: EncodeResult | None = None,
    verbose: int = 0,
) -> str:
    v = media.video
    lines: list[str] = []
    lines.append(f"=== {media.path} ===")
    lines.append(
        _("Source:   {w}x{h} @ {fps:.2f} fps | {codec} ({pix}, {bits}-bit) | {br} | {size} | {dur}").format(
            w=v.width,
            h=v.height,
            fps=v.fps,
            codec=v.codec,
            pix=v.pix_fmt,
            bits=v.bit_depth,
            br=format_bitrate(media.total_bitrate),
            size=format_bytes(media.size_bytes),
            dur=format_duration(media.duration),
        )
    )
    if media.audio:
        a = media.audio
        if rec.audio_analysis is not None:
            aa = rec.audio_analysis
            lines.append(
                _(
                    "Audio:    {codec} {ch}ch {sr} Hz | {br} | "
                    "effective {ech}ch ({mode}) ~{bw} Hz -> {esr} Hz ({actype})"
                ).format(
                    codec=a.codec,
                    ch=a.channels,
                    sr=a.sample_rate,
                    br=format_bitrate(a.bitrate),
                    ech=aa.effective_channels,
                    mode=aa.channel_mode,
                    bw=aa.effective_bandwidth_hz,
                    esr=aa.effective_sample_rate,
                    actype=aa.content_type,
                )
            )
        else:
            lines.append(
                _("Audio:    {codec} {ch}ch {sr} Hz | {br}").format(
                    codec=a.codec,
                    ch=a.channels,
                    sr=a.sample_rate,
                    br=format_bitrate(a.bitrate),
                )
            )

    crop_desc = (
        f"{analysis.crop.ffmpeg_filter} ({analysis.active_width}x{analysis.active_height})"
        if analysis.crop
        else _("none")
    )
    lines.append(
        # xgettext: no-python-format
        _("Measured: effective {ew}x{eh} (FFT ~{fw}x{fh}) | true FPS {efps:.2f} ({dup:.0f}% dup) | crop: {crop}").format(
            ew=analysis.effective_width,
            eh=analysis.effective_height,
            fw=analysis.fft_width,
            fh=analysis.fft_height,
            efps=analysis.effective_fps,
            dup=analysis.duplicate_ratio * 100.0,
            crop=crop_desc,
        )
    )
    lines.append(
        _("Content:  {ctype} | SI {si:.1f} | TI {ti:.1f} | noise {no:.2f}").format(
            ctype=analysis.content_type,
            si=analysis.si,
            ti=analysis.ti,
            no=analysis.noise_level,
        )
    )
    if analysis.health is not None:
        h = analysis.health
        purify_desc = h.purify_vf if h.purify_vf else _("none")
        lines.append(
            _(
                "Health:   {q:.0f}/100 | blockiness {blk:.0f} | ringing {rng:.0f} | "
                "flicker/snow {tmp:.0f} | fake {fk:.0f} | banding {bnd:.0f} | purify: {pf}"
            ).format(
                q=h.health_score,
                blk=h.blockiness,
                rng=h.ringing,
                tmp=h.temporal_instability,
                fk=h.fake_capacity,
                bnd=h.banding_score,
                pf=purify_desc,
            )
        )

    if verbose > 0 and analysis.roundtrip_ssim:
        ssim_str = ", ".join(
            f"{h}p={score:.4f}(p10={analysis.roundtrip_p10_ssim.get(h, score):.4f})"
            for h, score in sorted(analysis.roundtrip_ssim.items(), reverse=True)
        )
        lines.append(_("SSIM:     {scores}").format(scores=ssim_str))

    fps_str = f"{rec.fps:.2f} fps" if rec.fps is not None else _("keep ({fps:.2f} fps)").format(fps=v.fps)
    if rec.trial_calibrated and rec.trial_score is not None:
        m_label = "VMAF-NEG" if rec.trial_metric == "vmaf_neg" else "SSIM-est"
        cal_note = f" (trial {m_label} {rec.trial_score:.2f} / target {rec.target_vmaf:.1f})"
    else:
        cal_note = _(" (heuristic)")

    lines.append(
        _("Action:   {action} [{tier}] -> {w}x{h} @ {fps} | {enc} ({pix}) preset={preset} crf={crf}{cal}").format(
            action=rec.action.upper(),
            tier=rec.quality_tier,
            w=rec.width,
            h=rec.height,
            fps=fps_str,
            enc=rec.encoder,
            pix=rec.pix_fmt,
            preset=rec.preset,
            crf=rec.crf,
            cal=cal_note,
        )
    )
    vbv_note = f" (maxrate {format_bitrate(rec.maxrate)})" if rec.maxrate else ""
    if rec.audio_action in ("copy", "none"):
        audio_summary = rec.audio_action
    else:
        a_parts = [rec.audio_action]
        if rec.audio_action == "libmp3lame" and rec.audio_vbr_quality is not None:
            a_parts.append(f"q={rec.audio_vbr_quality}")
        elif rec.audio_action != "flac" and rec.audio_bitrate > 0:
            a_parts.append(f"{rec.audio_bitrate // 1000}k")
        if rec.audio_channels:
            a_parts.append(f"{rec.audio_channels}ch")
        if rec.audio_sample_rate:
            a_parts.append(f"{rec.audio_sample_rate}Hz")
        audio_summary = " ".join(a_parts)
    lines.append(
        _("Estimate: {br}{vbv} (~{size}, {sav:+.1f}% vs source) | audio: {audio}").format(
            br=format_bitrate(rec.estimated_total_bitrate),
            vbv=vbv_note,
            size=format_bytes(rec.estimated_size_bytes),
            sav=-rec.savings_percent,
            audio=audio_summary,
        )
    )
    for reason in rec.reasons:
        lines.append(f"  - {reason}")
    lines.append(f"Command:  {rec.ffmpeg_cmd}")

    if encode_res is not None:
        if encode_res.skipped:
            lines.append(_("Encode:   skipped ({path})").format(path=encode_res.output_path))
        else:
            ver_note = ""
            if encode_res.verified_score is not None:
                m_lbl = "VMAF-NEG" if encode_res.verified_metric == "vmaf_neg" else "SSIM-est"
                ver_note = f", verified {m_lbl} {encode_res.verified_score:.2f}"
            lines.append(
                # xgettext: no-python-format
                _("Encoded:  {path} ({size}, {sav:.1f}% saved{ver})").format(
                    path=encode_res.output_path,
                    size=format_bytes(encode_res.output_bytes),
                    sav=encode_res.savings_percent,
                    ver=ver_note,
                )
            )
    return "\n".join(lines) + "\n"
