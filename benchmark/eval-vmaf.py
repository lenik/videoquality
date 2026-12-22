#!/usr/bin/env python3
# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Wrapper delegating to the installable src/eval_vmaf.py CLI."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from eval_vmaf import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
