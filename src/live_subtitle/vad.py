"""Voice activity detection and utterance segmentation.

Whisper is a non-streaming model, so we cut the audio stream into utterances
with a VAD and decode each of them.

Default VAD is Silero VAD (ONNX, run with OpenVINO on the CPU): it takes well
under a millisecond per 32 ms frame and reliably rejects music, noise and
keyboard clicks, which plain energy thresholds happily transcribe as
hallucinated speech. ``EnergyVad`` is kept as a dependency-free fallback.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
SILERO_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)


def _rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)) + 1e-12))


def _db(frame: np.ndarray) -> float:
    return 20.0 * np.log10(_rms(frame) + 1e-9)


class EnergyVad:
    """Adaptive-threshold RMS gate. 20 ms frames, no extra dependencies."""

    name = "energy"
    window = 320

    def __init__(self) -> None:
        self._noise: deque[float] = deque(maxlen=300)  # 6 s of history
        self.trigger_db = 9.0
        self.min_threshold_db = -58.0
        self.max_threshold_db = -24.0

    def threshold(self) -> float:
        if not self._noise:
            return self.min_threshold_db
        p20 = float(np.percentile(np.fromiter(self._noise, float), 20))
        return min(max(p20 + self.trigger_db, self.min_threshold_db), self.max_threshold_db)

    def reset(self) -> None:
        self._noise.clear()

    def __call__(self, frame: np.ndarray) -> tuple[bool, bool]:
        """Returns ``(is_speech, is_quiet)``."""
        db = _db(frame)
        thresh = self.threshold()
        if db < thresh:
            self._noise.append(db)
        return db > thresh + 3.0, db < thresh


class SileroVad:
    """Silero VAD v5 exported to ONNX, executed by OpenVINO."""

    name = "silero"
    window = 512  # 32 ms at 16 kHz (v5 feeds window + 64 context samples)

    def __init__(self, model_path: str | Path, device: str = "CPU", sr: int = SAMPLE_RATE) -> None:
        import openvino as ov

        self.sr = sr
        core = ov.Core()
        self._compiled = core.compile_model(core.read_model(str(model_path)), device)
        self._state = np.zeros((2, 1, 128), np.float32)
        self._ctx = np.zeros(64, np.float32)

    @staticmethod
    def download(path: Path) -> Path:
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        import urllib.request

        urllib.request.urlretrieve(SILERO_URL, path)
        return path

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._ctx = np.zeros(64, np.float32)

    def __call__(self, frame: np.ndarray) -> tuple[bool, bool]:
        x = np.concatenate((self._ctx, frame.astype(np.float32, copy=False)))[None, :]
        self._ctx = frame[-64:].astype(np.float32, copy=True)
        out = self._compiled([x, self._state, np.array(self.sr, np.int64)])
        self._state = out[1]
        p = float(out[0][0, 0])
        return p >= 0.5, p <= 0.35


@dataclass
class Utterance:
    index: int
    audio: np.ndarray
    start: float  # seconds since capture start
    end: float
    forced: bool = False  # cut at max length instead of a detected pause


@dataclass
class Segmenter:
    sr: int = SAMPLE_RATE
    vad: SileroVad | EnergyVad | None = None
    preroll_ms: int = 240
    hangover_ms: int = 600  # trailing silence that closes an utterance
    min_speech_ms: int = 240  # shorter bursts are discarded as noise
    max_utterance_ms: int = 14_000

    in_speech: bool = field(default=False, init=False)
    _index: int = field(default=0, init=False)
    _samples: int = field(default=0, init=False)
    _leftover: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32), init=False)
    _pre: deque = field(default_factory=deque, init=False)
    _frames: list = field(default_factory=list, init=False)
    _silence_frames: int = field(default=0, init=False)
    _speech_frames: int = field(default=0, init=False)
    _onset_run: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.vad is None:
            self.vad = EnergyVad()
        self.frame = int(self.vad.window)
        self.frame_ms = self.frame * 1000 / self.sr
        self._onset_frames = 1 if self.vad.name == "energy" else 2
        self._hangover = max(1, int(self.hangover_ms // self.frame_ms))
        self._min_speech = max(1, int(self.min_speech_ms // self.frame_ms))
        self._max_frames = max(1, int(self.max_utterance_ms // self.frame_ms))
        self._pre = deque(maxlen=max(1, int(self.preroll_ms // self.frame_ms)))
        self._linear_floor = 10 ** (-52 / 20.0)

    # ---------------------------------------------------------------- helpers
    def current_audio(self, max_seconds: float | None = None) -> np.ndarray:
        """Audio buffered for the in-progress utterance (preroll + speech)."""
        if not self._frames:
            return np.zeros(0, np.float32)
        audio = np.concatenate(self._frames)
        if max_seconds is not None:
            max_len = int(max_seconds * self.sr)
            if len(audio) > max_len:
                audio = audio[-max_len:]
        return audio

    @property
    def elapsed(self) -> float:
        return self._samples / self.sr

    def _close(self, forced: bool) -> Utterance:
        if not forced:
            # Drop the trailing silence that closed the utterance: Whisper
            # likes to hallucinate on long tails of near-silence.
            while len(self._frames) > self._min_speech and _rms(self._frames[-1]) < self._linear_floor:
                self._frames.pop()
        audio = np.concatenate(self._frames) if self._frames else np.zeros(0, np.float32)
        end = self._samples / self.sr
        utt = Utterance(
            index=self._index,
            audio=audio,
            start=max(0.0, end - len(audio) / self.sr),
            end=end,
            forced=forced,
        )
        self._index += 1
        self._frames = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._onset_run = 0
        self.in_speech = False
        self._pre.clear()
        return utt

    # ------------------------------------------------------------------- feed
    def push(self, block: np.ndarray) -> list[tuple[str, Utterance | None]]:
        """Feed samples; returns ``("start"|"end", Utterance|None)`` events."""
        events: list[tuple[str, Utterance | None]] = []
        buf = np.concatenate((self._leftover, block.astype(np.float32, copy=False)))
        n_frames = len(buf) // self.frame
        for i in range(n_frames):
            ev = self._step(buf[i * self.frame : (i + 1) * self.frame])
            if ev is not None:
                events.append(ev)
        self._leftover = buf[n_frames * self.frame :].copy()
        return events

    def flush(self) -> Utterance | None:
        """Close a pending utterance at end of stream."""
        if not self.in_speech or not self._frames:
            return None
        return self._close(forced=False)

    def _step(self, frame: np.ndarray) -> tuple[str, Utterance | None] | None:
        self._samples += self.frame
        is_speech, is_quiet = self.vad(frame)

        if not self.in_speech:
            self._pre.append(frame)
            self._onset_run = self._onset_run + 1 if is_speech else 0
            if self._onset_run >= self._onset_frames:
                self.in_speech = True
                self._frames = list(self._pre)
                self._pre.clear()
                self._silence_frames = 0
                self._speech_frames = self._onset_run
                self._onset_run = 0
                return ("start", None)
            return None

        self._frames.append(frame)
        if is_speech or not is_quiet:
            self._speech_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        if self._silence_frames >= self._hangover:
            if self._speech_frames < self._min_speech:
                self._frames = []
                self.in_speech = False
                self._silence_frames = 0
                self._speech_frames = 0
                self._onset_run = 0
                return None
            return ("end", self._close(forced=False))

        if len(self._frames) >= self._max_frames:
            utt = self._close(forced=True)
            # keep capturing right away; a word at the cut may be lost
            self.in_speech = True
            self._frames = [frame]
            self._speech_frames = 1
            return ("end", utt)

        return None
