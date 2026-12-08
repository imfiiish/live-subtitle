"""Background decoding thread.

One decoder thread owns the OpenVINO pipeline (it is not re-entrant). Partials
are best-effort and use a latest-wins slot, finals are queued in order so no
utterance is ever dropped.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable

import numpy as np

from .asr import Transcriber
from .i18n import Messages

OnResult = Callable[[str, int, str], None]  # kind ("partial"|"final"), utterance id, text


class DecodeWorker(threading.Thread):
    def __init__(self, transcriber: Transcriber, on_result: OnResult, ui: Messages) -> None:
        super().__init__(name="decoder", daemon=True)
        self._asr = transcriber
        self._on_result = on_result
        self._ui = ui
        self._cond = threading.Condition()
        self._partial: tuple[int, np.ndarray] | None = None
        self._finals: deque[tuple[int, np.ndarray]] = deque()
        self._done: set[int] = set()
        self._running = False
        self._stop = False

    # ------------------------------------------------------------- public API
    def submit_partial(self, uid: int, audio: np.ndarray) -> None:
        with self._cond:
            if uid in self._done:
                return
            self._partial = (uid, audio)
            self._cond.notify()

    def submit_final(self, uid: int, audio: np.ndarray) -> None:
        with self._cond:
            self._finals.append((uid, audio))
            if self._partial is not None and self._partial[0] <= uid:
                self._partial = None
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()

    def is_busy(self) -> bool:
        with self._cond:
            return self._partial is not None or bool(self._finals)

    def pending(self) -> bool:
        """True while a request is queued *or* currently being decoded."""
        with self._cond:
            return self._partial is not None or bool(self._finals) or self._running

    # ------------------------------------------------------------------- loop
    def run(self) -> None:
        while True:
            with self._cond:
                while not self._stop and not self._finals and self._partial is None:
                    self._cond.wait()
                if self._stop and not self._finals and self._partial is None:
                    return
                if self._finals:
                    kind, (uid, audio) = "final", self._finals.popleft()
                    if self._partial is not None and self._partial[0] <= uid:
                        self._partial = None
                else:
                    kind, (uid, audio) = "partial", self._partial
                    self._partial = None
                if kind == "final":
                    self._done.add(uid)
                self._running = True

            try:
                text = self._asr.transcribe(audio)
            except Exception as exc:  # keep the subtitle loop alive
                text = ""
                print("\n" + self._ui("decode_error", error=f"{type(exc).__name__}: {exc}"), flush=True)
            if kind == "partial" or text:
                self._on_result(kind, uid, text)
            with self._cond:
                self._running = False
                self._cond.notify_all()
