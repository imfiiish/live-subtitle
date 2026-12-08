"""Terminal rendering plus optional SRT / plain-text outputs."""

from __future__ import annotations

import shutil
import sys
import threading
import unicodedata
from pathlib import Path

RESET = "\033[0m"
DIM = "\033[2m"
CYAN = "\033[36m"
BOLD = "\033[1m"


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def fit_tail(text: str, width: int) -> str:
    """Truncate from the left, keeping the newest (right-most) words."""
    if display_width(text) <= width:
        return text
    kept: list[str] = []
    used = 0
    for ch in reversed(text):
        cw = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        if used + cw > width - 1:
            break
        kept.append(ch)
        used += cw
    return "…" + "".join(reversed(kept))


def fmt_clock(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60)
    return f"{int(m):02d}:{s:04.1f}"


def fmt_srt(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class Renderer:
    """Draws committed lines above a single, overwritten 'live' line."""

    def __init__(
        self,
        srt_path: str | Path | None = None,
        txt_path: str | Path | None = None,
        color: bool | None = None,
        plain: bool = False,
    ) -> None:
        self.tty = sys.stdout.isatty()
        self.plain = plain or not self.tty
        self.color = self.tty if color is None else (color and self.tty)
        self._lock = threading.Lock()
        self._live = ""
        self._live_shown = False
        self._srt_entries = 0
        self._srt = None
        self._txt = None
        if srt_path:
            self._srt = open(srt_path, "w", encoding="utf-8")
        if txt_path:
            self._txt = open(txt_path, "w", encoding="utf-8")

    # ------------------------------------------------------------------ output
    def _c(self, code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if self.color else text

    def _clear_live(self) -> None:
        if not self.plain and self._live_shown:
            sys.stdout.write("\r\033[K")
            self._live_shown = False

    def _draw_live(self) -> None:
        if self.plain or not self._live:
            return
        width = max(20, shutil.get_terminal_size((100, 20)).columns - 4)
        sys.stdout.write(self._c(DIM, "  ▸ " + fit_tail(self._live, width)))
        sys.stdout.flush()
        self._live_shown = True

    def partial(self, text: str) -> None:
        with self._lock:
            if self.plain:
                return
            self._live = text
            self._clear_live()
            self._draw_live()
            sys.stdout.flush()

    def final(self, text: str, start: float, end: float, show_clock: bool = True) -> None:
        if not text:
            return
        with self._lock:
            if self.plain:
                print(text, flush=True)
            else:
                self._clear_live()
                if show_clock and self.color:
                    head = self._c(CYAN, f"[{fmt_clock(start)}]")
                    print(f"{head} {text}", flush=True)
                elif show_clock:
                    print(f"[{fmt_clock(start)}] {text}", flush=True)
                else:
                    print(text, flush=True)
                self._live = ""
                self._live_shown = False
            if self._txt is not None:
                self._txt.write(text + "\n")
                self._txt.flush()
            if self._srt is not None:
                self._srt_entries += 1
                self._srt.write(
                    f"{self._srt_entries}\n{fmt_srt(start)} --> {fmt_srt(end)}\n{text}\n\n"
                )
                self._srt.flush()

    def status(self, text: str) -> None:
        if self.plain:
            print(text, file=sys.stderr, flush=True)
            return
        with self._lock:
            self._clear_live()
            sys.stdout.write(self._c(DIM, text) + "\n")
            sys.stdout.flush()

    def close(self) -> None:
        with self._lock:
            self._clear_live()
            if not self.plain:
                sys.stdout.write("\n")
                sys.stdout.flush()
            for fh in (self._srt, self._txt):
                if fh is not None:
                    fh.close()
            self._srt = self._txt = None
