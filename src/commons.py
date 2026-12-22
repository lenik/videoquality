#!/usr/bin/env python3
# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared helpers (i18n and formatting) for videoquality."""

from __future__ import annotations

import gettext
import locale
import os
from pathlib import Path

TEXT_DOMAIN = "videoquality"


def init_i18n(argv0: str) -> gettext.NullTranslations:
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass

    localedir = os.environ.get("VIDEOQUALITY_LOCALEDIR")
    if not localedir and "/" in argv0:
        build_po = Path(argv0).resolve().parent / "po"
        if build_po.is_dir():
            localedir = str(build_po)

    trans = gettext.translation(TEXT_DOMAIN, localedir=localedir, fallback=True)
    trans.install()
    return trans


def format_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def format_bitrate(bps: int) -> str:
    if bps <= 0:
        return "N/A"
    if bps >= 1_000_000:
        return f"{bps / 1_000_000:.2f} Mbps"
    return f"{bps / 1_000:.0f} kbps"


def format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "0s"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"
