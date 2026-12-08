"""Whisper speech recognition on the Intel NPU through OpenVINO GenAI."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000

# Alias -> Hugging Face repo with OpenVINO IR weights (fp16 on purpose: the int8
# decoders build a static KV cache that is ~5x slower on the NPU and rejects
# prompts outright).
# Naming: multilingual exports carry a ``.zh`` tag, English-only ones do not.
MODELS = {
    "turbo": "OpenVINO/whisper-large-v3-turbo.zh-fp16-ov",
    "large": "OpenVINO/whisper-large-v3.zh-fp16-ov",
    "small": "OpenVINO/whisper-small.zh-fp16-ov",
    "base": "OpenVINO/whisper-base.zh-fp16-ov",
    "tiny": "OpenVINO/whisper-tiny.zh-fp16-ov",
    # English-only models: a bit faster and better punctuated than the
    # multilingual ones, but they cannot do other languages.
    "en": "OpenVINO/distil-whisper-large-v3-fp16-ov",
    "en-large": "OpenVINO/distil-whisper-large-v3-fp16-ov",
    "en-small": "OpenVINO/whisper-small-fp16-ov",
    "en-base": "OpenVINO/whisper-base-fp16-ov",
    "en-tiny": "OpenVINO/whisper-tiny-fp16-ov",
}

# English users get the English-only model by default, everyone else turbo.
LANG_DEFAULT_MODEL = {"en": "en"}
FALLBACK_MODEL = "turbo"
DEFAULT_MODEL = FALLBACK_MODEL


def pick_model(model: str | None, language: str | None) -> str:
    """Resolve ``--model auto`` against the (already resolved) language."""
    if model and model.lower() not in ("auto", "default"):
        return model
    return LANG_DEFAULT_MODEL.get((language or "").lower(), FALLBACK_MODEL)


def model_dir_name(repo: str) -> str:
    return repo.rsplit("/", 1)[-1]


def resolve_model_dir(model: str, models_root: Path) -> Path:
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    repo = MODELS.get(model, model)
    return models_root / model_dir_name(repo)


def is_multilingual(model_dir: Path) -> bool:
    """Multilingual Whisper IRs ship ``lang_to_id`` in generation_config.json.

    ``distil-whisper`` exports keep the multilingual tokenizer but only transcribe
    English, so they are treated as English-only too. Multilingual exports are
    tagged ``.zh`` and English-only ones are not; ``*.en`` names are still honoured
    for older downloads.
    """
    dir_name = Path(model_dir).name.lower()
    if ".en-" in dir_name or ".en." in dir_name or "distil-whisper" in dir_name:
        return False
    if ".zh-" in dir_name or ".zh." in dir_name:
        return True
    for name in ("generation_config.json", "config.json"):
        path = Path(model_dir) / name
        if not path.exists():
            continue
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "is_multilingual" in cfg:
            return bool(cfg["is_multilingual"])
        # generation_config.json is authoritative: multilingual exports carry
        # lang_to_id, .en exports do not.
        return bool(cfg.get("lang_to_id"))
    return True


def download_model(model: str, models_root: Path) -> Path:
    """Download (or reuse) an OpenVINO Whisper IR from the Hugging Face Hub."""
    if Path(model).expanduser().is_dir():
        return Path(model).expanduser()
    repo = MODELS.get(model, model)
    target = models_root / model_dir_name(repo)
    if (target / "openvino_encoder_model.xml").exists():
        return target
    from huggingface_hub import snapshot_download

    target.parent.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo,
        local_dir=str(target),
        allow_patterns=["*.xml", "*.bin", "*.json", "*.txt", "*.model"],
    )
    return target


_REPEAT_PHRASE = re.compile(r"(.{3,}?)\1{2,}")
_REPEAT_CHAR = re.compile(r"([^\s])\1{3,}")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?;:%])")
_BRACKETED = re.compile(r"(?:[\[\(（【][^\]\)）】]*[\]\)）】][\s.,!?]*)+")
_NON_WORD = re.compile(r"[\W_]+")


def collapse_repeats(text: str) -> str:
    """Whisper's classic failure mode is looping one phrase to the end of the
    window ("…的同时的同时的同时…"). Collapse any phrase repeated 3+ times."""
    previous = None
    while previous != text:
        previous = text
        text = _REPEAT_PHRASE.sub(lambda m: m.group(1), text)
    return _REPEAT_CHAR.sub(lambda m: m.group(1), text)


def polish_english(text: str) -> str:
    """Small clean-ups that only make sense for space-separated text."""
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if text and text[0].isalpha() and text[0].islower():
        text = text[0].upper() + text[1:]
    # Whisper likes to open a line with a dangling comma/period.
    text = re.sub(r"^[,.;:!?]+\s*", "", text)
    return text.strip()


def clean_text(text: str, language: str | None = None) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = collapse_repeats(text)
    if _BRACKETED.fullmatch(text) or _NON_WORD.fullmatch(text):
        return ""
    # CJK text has no spaces between words, so only touch the Latin path.
    if language is None or language.lower().startswith("en"):
        text = polish_english(text)
    return text


class Transcriber:
    """Thin wrapper around ``openvino_genai.WhisperPipeline``.

    Not thread safe: drive it from a single decoding thread.
    """

    def __init__(
        self,
        model_dir: Path,
        device: str = "NPU",
        cache_dir: Path | None = None,
        language: str | None = "zh",
        task: str = "transcribe",
        num_beams: int = 1,
    ) -> None:
        import openvino_genai as og

        self.model_dir = Path(model_dir)
        self.device = device
        self.language = None if (language or "auto").lower() == "auto" else language
        self.task = task
        self.num_beams = num_beams
        self.multilingual = is_multilingual(self.model_dir)
        # English-only IRs raise "Cannot specify 'language' for not multilingual model".
        self.requested_language = self.language
        if not self.multilingual:
            self.language = None
        props: dict[str, object] = {}
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            props["CACHE_DIR"] = str(cache_dir)
        t0 = time.perf_counter()
        self.pipe = og.WhisperPipeline(str(self.model_dir), device, **props)
        self.load_seconds = time.perf_counter() - t0
        self.last_seconds = 0.0
        self.audio_seconds = 0.0

    @property
    def language_ignored(self) -> bool:
        """True only when the user asked for a non-English language on an
        English-only model (that is worth a warning; asking for English is not)."""
        lang = (self.requested_language or "").lower()
        return not self.multilingual and bool(lang) and lang != "auto" and not lang.startswith("en")

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size < int(0.12 * SAMPLE_RATE):
            return ""
        kwargs: dict[str, object] = {
            "return_timestamps": False,
            "num_beams": self.num_beams,
        }
        # English-only IRs reject both 'language' and 'task'.
        if self.multilingual:
            kwargs["task"] = self.task
        if self.language:
            kwargs["language"] = self.language
        t0 = time.perf_counter()
        # NOTE: build the config through kwargs; a default constructed
        # WhisperGenerationConfig crashes in openvino-genai 2026.5.
        result = self.pipe.generate(audio.astype(np.float32, copy=False).tolist(), **kwargs)
        self.last_seconds = time.perf_counter() - t0
        self.audio_seconds = len(audio) / SAMPLE_RATE
        if not result.texts:
            return ""
        return clean_text(result.texts[0], self.language)
