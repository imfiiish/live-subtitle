"""Audio capture from PipeWire/PulseAudio via ``parec``.

The capture process writes raw ``float32le`` mono 16 kHz samples to stdout, so no
resampling or format conversion is needed in Python.
"""

from __future__ import annotations

import queue
import subprocess
import sys
import threading

import numpy as np

SAMPLE_RATE = 16_000


def _pactl(*args: str) -> str:
    try:
        out = subprocess.run(["pactl", *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def list_sources() -> list[str]:
    """All capture-capable nodes (including monitor sources)."""
    out = _pactl("list", "short", "sources")
    return [line.split("\t")[1] for line in out.splitlines() if len(line.split("\t")) > 1]


def default_sink() -> str:
    return _pactl("get-default-sink")


def default_source() -> str:
    return _pactl("get-default-source")


def resolve_source(spec: str | None) -> str:
    """Map a friendly name to a PipeWire node name.

    ``system``/``monitor``  -> monitor of the default sink (what you hear)
    ``mic``/``default``/None -> default input device
    anything else            -> used verbatim
    """
    spec = (spec or "system").strip()
    low = spec.lower()
    if low in ("system", "monitor", "output", "sink"):
        sink = default_sink()
        if not sink:
            raise RuntimeError("cannot read default sink from pactl")
        return f"{sink}.monitor"
    if low in ("mic", "microphone", "input", "default", "source"):
        src = default_source()
        if not src:
            raise RuntimeError("cannot read default source from pactl")
        return src
    return spec


class AudioCapture:
    """Spawns ``parec`` and exposes a queue of 16 kHz mono float32 blocks."""

    def __init__(self, source: str, block_ms: int = 40, latency_ms: int = 60) -> None:
        self.source = source
        self._block_bytes = int(SAMPLE_RATE * block_ms / 1000) * 4
        cmd = [
            "parec",
            f"--device={source}",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--format=float32le",
            f"--latency-msec={latency_ms}",
            "--raw",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.blocks: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._proc.stdout is not None
        fd_read = self._proc.stdout.read
        pending = b""
        while not self._stop.is_set():
            chunk = fd_read(self._block_bytes)
            if not chunk:
                break
            pending += chunk
            usable = len(pending) - (len(pending) % 4)
            if usable < self._block_bytes:
                continue
            data, pending = pending[:usable], pending[usable:]
            samples = np.frombuffer(data, dtype="<f4")
            try:
                self.blocks.put_nowait(samples.copy())
            except queue.Full:
                pass  # consumer is behind: drop the block instead of blocking

    def get(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self.blocks.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._proc.returncode not in (0, -15, None):
            err = (self._proc.stderr.read() or b"").decode(errors="replace").strip()
            if err:
                print(f"parec failed: {err}", file=sys.stderr)
