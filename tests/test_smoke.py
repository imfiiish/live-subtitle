"""Smoke tests that do not need the Whisper model: ``python -m unittest``."""

from __future__ import annotations

import unittest

import numpy as np

from live_subtitle.asr import clean_text, is_multilingual, pick_model, polish_english
from live_subtitle.vad import EnergyVad, Segmenter
from live_subtitle.i18n import Messages
from live_subtitle.render import fmt_clock, fmt_srt


def _bursts(sr: int = 16000) -> np.ndarray:
    """Two 1 s 'speech' bursts (tone) separated by 1 s of silence."""
    rng = np.random.default_rng(0)
    t = np.arange(sr) / sr
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    silence = (rng.standard_normal(sr) * 1e-4).astype(np.float32)
    return np.concatenate([speech, silence, speech, silence])


class VadTest(unittest.TestCase):
    def test_energy_vad_splits_two_bursts(self) -> None:
        seg = Segmenter(vad=EnergyVad(), hangover_ms=300, min_speech_ms=100)
        audio = _bursts()
        events = []
        for i in range(0, len(audio), 640):
            events += seg.push(audio[i : i + 640])
        utt = seg.flush()
        if utt is not None:
            events.append(("end", utt))
        ends = [u for kind, u in events if kind == "end"]
        self.assertGreaterEqual(len(ends), 2, f"expected 2 utterances, got {len(ends)}")
        for u in ends:
            self.assertGreater(u.end - u.start, 0.6)
            self.assertLess(u.end - u.start, 2.0)

    def test_timestamps_are_monotonic(self) -> None:
        seg = Segmenter(vad=EnergyVad(), hangover_ms=300, min_speech_ms=100)
        audio = _bursts()
        seen = []
        for i in range(0, len(audio), 1024):
            for kind, u in seg.push(audio[i : i + 1024]):
                if u is not None:
                    seen.append((u.start, u.end))
        last = 0.0
        for start, end in seen:
            self.assertGreaterEqual(start, 0.0)
            self.assertGreater(end, start)
            self.assertGreaterEqual(start, last)
            last = end


class TextTest(unittest.TestCase):
    def test_collapse_repetition_loop(self) -> None:
        text = "这是两者的" + "同时的" * 40
        self.assertEqual(clean_text(text), "这是两者的同时的")

    def test_keeps_normal_text(self) -> None:
        for text in (
            "他创立深渊教团以后,为了自己对深渊的信仰而做了许多事。",
            "Ask not what your country can do for you.",
            "哈哈哈",
        ):
            self.assertEqual(clean_text(text), text)

    def test_drops_bracket_noise(self) -> None:
        self.assertEqual(clean_text("[BLANK_AUDIO]"), "")
        self.assertEqual(clean_text("（音乐）"), "")


class EnglishTest(unittest.TestCase):
    def test_polish(self) -> None:
        self.assertEqual(
            polish_english("  and so , my fellow Americans ."),
            "And so, my fellow Americans.",
        )
        self.assertEqual(polish_english("Ask not what you can do."), "Ask not what you can do.")

    def test_clean_text_english_vs_chinese(self) -> None:
        self.assertEqual(clean_text("  hello  world ", "en"), "Hello world")
        self.assertEqual(clean_text("你好世界", "zh"), "你好世界")

    def test_pick_model(self) -> None:
        self.assertEqual(pick_model("auto", "en"), "en")
        self.assertEqual(pick_model("auto", "zh"), "turbo")
        self.assertEqual(pick_model(None, None), "turbo")
        self.assertEqual(pick_model("small", "en"), "small")

    def test_monolingual_detection(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            tri = Path(tmp) / "multi"
            tri.mkdir()
            (tri / "generation_config.json").write_text(json.dumps({"lang_to_id": {"<|en|>": 1}}))
            mono = Path(tmp) / "mono"
            mono.mkdir()
            (mono / "generation_config.json").write_text(json.dumps({"suppress_tokens": []}))
            empty = Path(tmp) / "empty"
            empty.mkdir()
            self.assertTrue(is_multilingual(tri))
            self.assertFalse(is_multilingual(mono))
            self.assertTrue(is_multilingual(empty))


class I18nTest(unittest.TestCase):
    def test_messages(self) -> None:
        self.assertIn("加载完成", Messages("zh")("loaded", seconds=1.5))
        self.assertIn("loaded in", Messages("en")("loaded", seconds=1.5))
        self.assertEqual(Messages("en")("unknown-key"), "unknown-key")

    def test_detect(self) -> None:
        import os

        os.environ.setdefault("LANG", "en_US.UTF-8")
        self.assertEqual(Messages("zh").lang, "zh")
        self.assertEqual(Messages("en").lang, "en")


class FormatTest(unittest.TestCase):
    def test_clock_and_srt(self) -> None:
        self.assertEqual(fmt_clock(72.4), "01:12.4")
        self.assertEqual(fmt_srt(72.4), "00:01:12,400")
        self.assertEqual(fmt_srt(3661.001), "01:01:01,001")


if __name__ == "__main__":
    unittest.main()
