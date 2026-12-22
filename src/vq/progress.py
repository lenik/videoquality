# Copyright (C) 2026 Lenik <videoquality@bodz.net>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Progress bar and status reporting on stderr."""

from __future__ import annotations

import shlex
import sys
import time
from typing import TextIO


class ProgressReporter:
    """Renders progress bars, status, and verbose diagnostics to stderr without polluting stdout."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        verbosity: int = 0,
        stream: TextIO = sys.stderr,
        bar_width: int = 24,
        prefix: str = "videoquality",
    ) -> None:
        self.verbosity = max(0, int(verbosity))
        self.enabled = bool(enabled or self.verbosity > 0)
        self.stream = stream
        self.bar_width = max(10, bar_width)
        self.prefix = prefix
        self.is_tty = hasattr(stream, "isatty") and stream.isatty()
        self._bar_active = False
        self._last_pct = -1
        self._last_label = ""
        self._t0 = time.perf_counter()

    def _clear_line(self) -> None:
        if self._bar_active:
            if self.is_tty:
                self.stream.write("\r\033[K")
            else:
                self.stream.write("\n")
            self.stream.flush()
            self._bar_active = False

    def _elapsed_tag(self) -> str:
        return f"+{time.perf_counter() - self._t0:5.1f}s"

    def status(self, message: str) -> None:
        """Emit a status line."""
        if not self.enabled:
            return
        self._clear_line()
        self.stream.write(f"[{self.prefix}] {message}\n")
        self.stream.flush()

    def info(self, message: str) -> None:
        """Emit phase-level progress/timing message at -v or higher."""
        if self.verbosity < 1:
            return
        self._clear_line()
        self.stream.write(f"[{self.prefix} {self._elapsed_tag()}] {message}\n")
        self.stream.flush()

    def detail(self, message: str) -> None:
        """Emit detailed measurement/trial message at -vv or higher."""
        if self.verbosity < 2:
            return
        self._clear_line()
        self.stream.write(f"[{self.prefix} {self._elapsed_tag()}]   {message}\n")
        self.stream.flush()

    def cmd(self, argv: list[str]) -> None:
        """Emit external command line at -vvv or higher."""
        if self.verbosity < 3:
            return
        self._clear_line()
        self.stream.write(f"[{self.prefix} {self._elapsed_tag()}] $ {shlex.join(argv)}\n")
        self.stream.flush()

    def bar(self, label: str, current: float, total: float, extra: str = "") -> None:
        """Update an inline progress bar for current / total."""
        if not self.enabled:
            return
        frac = 1.0 if total <= 0 else max(0.0, min(1.0, float(current) / float(total)))
        pct = int(round(frac * 100.0))

        # Avoid flooding non-TTY logs: print on label change, 10% steps, or 100%
        if not self.is_tty:
            if label == self._last_label and pct < 100 and (pct - self._last_pct) < 10:
                return

        self._last_label = label
        self._last_pct = pct

        filled = int(round(frac * self.bar_width))
        visual = "#" * filled + "-" * (self.bar_width - filled)
        suffix = f" {extra}" if extra else ""
        line = f"[{visual}] {pct:3d}% {label}{suffix}"

        if self.is_tty:
            self.stream.write(f"\r\033[K{line}")
            self._bar_active = True
        else:
            self.stream.write(f"{line}\n")
            self._bar_active = False
        self.stream.flush()

    def finish_bar(self, summary: str | None = None) -> None:
        """Finalize any active bar and optionally print a completion summary."""
        if not self.enabled:
            return
        if self._bar_active and self.is_tty:
            self.stream.write("\n")
            self._bar_active = False
            self.stream.flush()
        self._last_pct = -1
        self._last_label = ""
        if summary:
            self.status(summary)
