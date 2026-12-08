"""live-subtitle: real-time subtitles with Whisper on the Intel NPU."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import audio as audio_mod
from .asr import (
    MODELS,
    SAMPLE_RATE,
    Transcriber,
    download_model,
    pick_model,
    resolve_model_dir,
)
from .i18n import Messages, detect_speech_lang
from .render import Renderer
from .vad import EnergyVad, Segmenter, SileroVad
from .worker import DecodeWorker


def _prescan(argv: list[str], flag: str) -> str | None:
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def _build_parser(ui: Messages) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="live-subtitle",
        description=(
            "实时字幕：PipeWire 采集 → Whisper → Intel NPU（OpenVINO GenAI）。"
            if ui.lang == "zh"
            else "Real-time subtitles: PipeWire capture -> Whisper -> Intel NPU (OpenVINO GenAI)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ui-lang", default="auto", help=ui("arg.ui_lang"))
    p.add_argument("-m", "--model", default="auto",
                   help=ui("arg.model", aliases="/".join(MODELS)))
    p.add_argument("-d", "--device", default="NPU", help=ui("arg.device"))
    p.add_argument("-l", "--lang", default=None, help=ui("arg.lang"))
    p.add_argument("-s", "--source", default="system", help=ui("arg.source"))
    p.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    p.add_argument("-f", "--file", default=None, help=ui("arg.file"))
    p.add_argument("--realtime", action="store_true", help=ui("arg.realtime"))
    p.add_argument("--srt", default=None, help=ui("arg.srt"))
    p.add_argument("--txt", default=None, help=ui("arg.txt"))
    p.add_argument("--no-partial", action="store_true", help=ui("arg.no_partial"))
    p.add_argument("--partial-interval", type=float, default=0.7, help=ui("arg.partial_interval"))
    p.add_argument("--partial-min", type=float, default=0.9, help=ui("arg.partial_min"))
    p.add_argument("--partial-window", type=float, default=12.0, help=ui("arg.partial_window"))
    p.add_argument("--vad", default="silero", choices=["silero", "energy"], help=ui("arg.vad"))
    p.add_argument("--vad-model", default=None, help=ui("arg.vad_model"))
    p.add_argument("--vad-device", default="CPU", help=ui("arg.vad_device"))
    # English speakers pause at commas more than Chinese ones; a longer hangover
    # keeps sentences in one subtitle line.
    p.add_argument("--hangover", type=int, default=None, help=ui("arg.hangover"))
    p.add_argument("--max-utterance", type=int, default=14000, help=ui("arg.max_utterance"))
    p.add_argument("--beams", type=int, default=1, help=ui("arg.beams"))
    p.add_argument("--models-dir", default=os.environ.get("LIVE_SUBTITLE_MODELS", "models"),
                   help=ui("arg.models_dir"))
    p.add_argument("--cache", default=".ov_cache", help=ui("arg.cache"))
    p.add_argument("--stats", action="store_true", help=ui("arg.stats"))
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--list-sources", action="store_true", help=ui("arg.list_sources"))
    return p


def _load_wav(path: str) -> np.ndarray:
    import soundfile as sf

    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:  # missing file, unsupported codec, ...
        raise RuntimeError(f"{path}: {exc}") from exc
    mono = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        n = int(round(len(mono) * SAMPLE_RATE / sr))
        mono = np.interp(
            np.linspace(0.0, len(mono) - 1, n, dtype=np.float64),
            np.arange(len(mono), dtype=np.float64),
            mono,
        ).astype(np.float32)
    return mono


class Session:
    def __init__(
        self,
        args: argparse.Namespace,
        transcriber: Transcriber,
        renderer: Renderer,
        vad: SileroVad | EnergyVad,
        ui: Messages,
    ) -> None:
        self.args = args
        self.asr = transcriber
        self.renderer = renderer
        self.ui = ui
        self.segmenter = Segmenter(
            sr=SAMPLE_RATE,
            vad=vad,
            hangover_ms=args.hangover,
            max_utterance_ms=args.max_utterance,
        )
        self.worker = DecodeWorker(transcriber, self._on_result, ui)
        self._lock = threading.Lock()
        self._spans: dict[int, tuple[float, float]] = {}
        self._finalized: set[int] = set()
        self._next_uid = 0
        self._uid: int | None = None
        self._last_partial_len = 0
        self._rtf_sum = 0.0
        self._rtf_count = 0

    # ---------------------------------------------------------------- results
    def _on_result(self, kind: str, uid: int, text: str) -> None:
        if kind == "partial":
            with self._lock:
                stale = uid in self._finalized
            if text and not stale:
                self.renderer.partial(text)
            return
        with self._lock:
            span = self._spans.pop(uid, None)
        if span is None:
            return
        self.renderer.final(text, span[0], span[1])
        if self.args.stats and self.asr.audio_seconds > 0:
            rtf = self.asr.last_seconds / self.asr.audio_seconds
            self._rtf_sum += rtf
            self._rtf_count += 1
            self.renderer.status(
                self.ui(
                    "stats",
                    device=self.asr.device,
                    decode=self.asr.last_seconds,
                    audio=self.asr.audio_seconds,
                    rtf=rtf,
                    avg=self._rtf_sum / self._rtf_count,
                )
            )

    # -------------------------------------------------------------- segmenter
    def _new_uid(self) -> int:
        self._next_uid += 1
        self._uid = self._next_uid
        self._last_partial_len = 0
        return self._uid

    def _finish(self, utt) -> None:
        uid = self._uid
        if uid is None:
            return
        with self._lock:
            self._spans[uid] = (utt.start, utt.end)
            self._finalized.add(uid)
        self.worker.submit_final(uid, utt.audio)
        self._uid = None if not self.segmenter.in_speech else self._new_uid()

    def _maybe_partial(self) -> None:
        if self.args.no_partial or not self.segmenter.in_speech or self._uid is None:
            return
        audio = self.segmenter.current_audio(max_seconds=self.args.partial_window)
        if len(audio) < int(self.args.partial_min * SAMPLE_RATE):
            return
        step = int(self.args.partial_interval * SAMPLE_RATE)
        if len(audio) - self._last_partial_len < step:
            return
        self._last_partial_len = len(audio)
        self.worker.submit_partial(self._uid, audio)

    def feed(self, block: np.ndarray) -> None:
        for kind, utt in self.segmenter.push(block):
            if kind == "start":
                self._new_uid()
            elif utt is not None:
                self._finish(utt)
        self._maybe_partial()

    # -------------------------------------------------------------------- run
    def run_capture(self, source: str, stop: threading.Event) -> None:
        cap = audio_mod.AudioCapture(source)
        try:
            while not stop.is_set():
                block = cap.get(timeout=0.25)
                if block is not None and block.size:
                    self.feed(block)
        finally:
            cap.stop()

    def run_file(self, path: str, realtime: bool, stop: threading.Event) -> None:
        pcm = _load_wav(path)
        chunk = int(0.04 * SAMPLE_RATE)
        t0 = time.perf_counter()
        for i in range(0, len(pcm), chunk):
            if stop.is_set():
                break
            self.feed(pcm[i : i + chunk])
            if realtime:
                target = (i + chunk) / SAMPLE_RATE
                delay = target - (time.perf_counter() - t0)
                if delay > 0:
                    time.sleep(delay)

    def close(self) -> None:
        utt = self.segmenter.flush()
        if utt is not None:
            self._finish(utt)
        deadline = time.time() + 300
        while time.time() < deadline:
            if not self.worker.pending():
                break
            time.sleep(0.05)
        time.sleep(0.05)
        self.worker.stop()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ui = Messages(_prescan(argv, "--ui-lang"))
    args = _build_parser(ui).parse_args(argv)
    ui = Messages(args.ui_lang)

    if args.list_sources:
        print(f"{ui('label.sink')} :", audio_mod.default_sink())
        print(f"{ui('label.mic')} :", audio_mod.default_source())
        print(f"{ui('label.sources')}:")
        for name in audio_mod.list_sources():
            print("  -", name)
        return 0

    language = args.lang if args.lang is not None else detect_speech_lang()
    model = pick_model(args.model, language)
    if args.hangover is None:
        args.hangover = 800 if language.lower().startswith("en") else 600

    renderer = Renderer(
        srt_path=args.srt,
        txt_path=args.txt,
        plain=None if sys.stdout.isatty() else True,
        color=False if args.no_color else None,
    )
    models_root = Path(args.models_dir).expanduser()
    model_dir = resolve_model_dir(model, models_root)
    cache_dir = Path(args.cache)
    first_compile = not (cache_dir.exists() and any(cache_dir.glob("**/*.blob")))

    renderer.status(f"{ui('label.model')}: {model_dir}")
    renderer.status(
        f"{ui('label.device')}: {args.device}   lang: {language}   task: {args.task}"
        f"   hangover: {args.hangover}ms"
    )
    if not any(model_dir.glob("openvino_encoder_model.xml")):
        renderer.status(ui("downloading"))
    model_dir = download_model(model, models_root)
    if first_compile and args.device.upper().startswith("NPU"):
        renderer.status(ui("first_compile"))

    try:
        transcriber = Transcriber(
            model_dir,
            device=args.device,
            cache_dir=cache_dir,
            language=language,
            task=args.task,
            num_beams=args.beams,
        )
    except Exception as exc:
        renderer.status(ui("load_failed", device=args.device, error=exc))
        renderer.close()
        return 1
    renderer.status(ui("loaded", seconds=transcriber.load_seconds))
    if transcriber.language_ignored:
        renderer.status(ui("monolingual", model=model_dir.name))

    vad: SileroVad | EnergyVad
    if args.vad == "silero":
        vad_path = Path(args.vad_model) if args.vad_model else Path(args.models_dir) / "silero_vad.onnx"
        try:
            vad = SileroVad(SileroVad.download(vad_path), device=args.vad_device)
            renderer.status(
                f"{ui('label.vad')}: " + ui("vad.silero", path=vad_path, device=args.vad_device)
            )
        except Exception as exc:
            renderer.status(ui("vad.fallback", error=exc))
            vad = EnergyVad()
    else:
        vad = EnergyVad()
        renderer.status(f"{ui('label.vad')}: " + ui("vad.energy"))

    session = Session(args, transcriber, renderer, vad, ui)
    session.worker.start()

    if args.file:
        if not Path(args.file).expanduser().exists():
            renderer.status(f"{ui('label.file')}: {args.file} — not found")
            renderer.close()
            return 1
        source_desc = f"{ui('label.file')}: {args.file}"
    else:
        try:
            source = audio_mod.resolve_source(args.source)
        except RuntimeError as exc:
            renderer.status(str(exc))
            renderer.close()
            return 1
        source_desc = f"{ui('label.source')}: {source}"
    renderer.status(f"{source_desc}\n")

    stop = threading.Event()

    def _handler(signum, frame):  # noqa: ARG001
        stop.set()

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)

    try:
        if args.file:
            session.run_file(args.file, args.realtime, stop)
        else:
            session.run_capture(source, stop)
    except (RuntimeError, OSError) as exc:
        renderer.status(str(exc))
        return 1
    finally:
        session.close()
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
