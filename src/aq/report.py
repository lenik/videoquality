# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Human-readable report formatter for audioquality CLI."""

from __future__ import annotations

import builtins

from aq.analyze import AudioAnalysisResult
from aq.encode import AudioEncodeResult
from aq.probe import AudioMediaInfo
from aq.recommend import AudioRecommendation


def _format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _format_bitrate(bps: int) -> str:
    if bps <= 0:
        return "N/A"
    if bps >= 1_000_000:
        return f"{bps / 1_000_000:.2f} Mbps"
    return f"{bps / 1_000:.0f} kbps"


def _format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "0s"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"

if not hasattr(builtins, "_"):
    builtins._ = lambda s: s  # type: ignore[attr-defined]


def format_audio_report(
    media: AudioMediaInfo,
    analysis: AudioAnalysisResult,
    rec: AudioRecommendation,
    encode_res: AudioEncodeResult | None = None,
    verbose: int = 0,
) -> str:
    a = media.audio
    lines: list[str] = []
    stream_note = f" [stream #{a.audio_index}]" if media.audio_stream_count > 1 else ""
    lines.append(f"=== {media.path}{stream_note} ===")

    bits_note = f", {a.bit_depth}-bit" if a.bit_depth > 0 and a.is_lossless else ""
    src_kind = "video+audio" if media.has_video else "audio"
    lines.append(
        _("Source:   {codec} ({ch}ch {layout}, {sr} Hz{bits}) | {br} | {size} ({kind}) | {dur}").format(
            codec=a.codec,
            ch=a.channels,
            layout=a.channel_layout,
            sr=a.sample_rate,
            bits=bits_note,
            br=_format_bitrate(a.bitrate),
            size=_format_bytes(media.size_bytes),
            kind=src_kind,
            dur=_format_duration(a.duration or media.duration),
        )
    )

    lines.append(
        _("Measured: bandwidth ~{bw} Hz -> {esr} Hz | channels {ech}ch ({mode}) | corr {corr:.3f} (S/M {sm:.1f} dB)").format(
            bw=analysis.effective_bandwidth_hz,
            esr=analysis.effective_sample_rate,
            ech=analysis.effective_channels,
            mode=analysis.channel_mode,
            corr=analysis.stereo_correlation,
            sm=analysis.side_mid_db,
        )
    )

    lines.append(
        _("Content:  {ctype} | RMS {rms:.1f} dBFS | peak {pk:.1f} dBFS | DR {dr:.1f} dB | active {act:.0f}%").format(
            ctype=analysis.content_type,
            rms=analysis.rms_dbfs,
            pk=analysis.peak_dbfs,
            dr=analysis.dynamic_range_db,
            act=analysis.active_ratio * 100.0,
        )
    )

    h = analysis.health
    issues_desc = ", ".join(h.issues) if h.issues else _("none")
    lines.append(
        _("Health:   {q:.0f}/100 | signal {sig:.0f} | fake {fk:.0f} | floor {fl:.1f} dBFS | issues: {iss}").format(
            q=h.health_score,
            sig=h.signal_health,
            fk=h.fake_capacity,
            fl=h.noise_floor_dbfs,
            iss=issues_desc,
        )
    )

    if verbose > 0:
        lines.append(
            _("Spectrum: centroid {cen:.0f} Hz | flatness {flt:.3f} | speech-band {sp:.0f}% | HF>6k {hf:.0f}% | crest {cr:.1f} dB").format(
                cen=analysis.spectral_centroid_hz,
                flt=analysis.spectral_flatness,
                sp=analysis.speech_band_ratio * 100.0,
                hf=analysis.hf_energy_ratio * 100.0,
                cr=analysis.crest_factor_db,
            )
        )

    if rec.action == "keep":
        action_detail = _("copy ({codec} {ch}ch {sr} Hz)").format(
            codec=a.codec,
            ch=a.channels,
            sr=a.sample_rate,
        )
    else:
        if rec.vbr_quality is not None:
            br_str = f"VBR q={rec.vbr_quality} (~{_format_bitrate(rec.estimated_bitrate)})"
        elif rec.bitrate > 0:
            br_str = _format_bitrate(rec.bitrate)
        else:
            br_str = _("lossless")
        app_note = f" app={rec.application}" if rec.application else ""
        af_note = f" af={rec.af}" if rec.af else ""
        action_detail = f"{rec.encoder} {br_str} | {rec.channels}ch @ {rec.sample_rate} Hz{app_note}{af_note}"

    lines.append(
        _("Action:   {action} [{tier}] -> {detail}").format(
            action=rec.action.upper(),
            tier=rec.quality_tier,
            detail=action_detail,
        )
    )
    lines.append(
        _("Estimate: {br} (~{size}, {sav:+.1f}% vs source audio)").format(
            br=_format_bitrate(rec.estimated_bitrate),
            size=_format_bytes(rec.estimated_size_bytes),
            sav=-rec.savings_percent,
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
                ver_note = f", verified ViSQOL MOS {encode_res.verified_score:.2f}"
            lines.append(
                # xgettext: no-python-format
                _("Encoded:  {path} ({size}, {sav:.1f}% saved{ver})").format(
                    path=encode_res.output_path,
                    size=_format_bytes(encode_res.output_bytes),
                    sav=encode_res.savings_percent,
                    ver=ver_note,
                )
            )

    return "\n".join(lines) + "\n"
