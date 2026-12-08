"""Tiny message catalogue (Chinese / English).

The language is picked from ``--ui-lang``; ``auto`` follows ``$LC_ALL``/``$LANG``
so the same binary reads naturally on both setups.  Subtitle text itself is never
translated, only the tool's own messages.
"""

from __future__ import annotations

import os

_MESSAGES: dict[str, tuple[str, str]] = {
    # key: (zh, en)
    "label.model": ("模型", "model"),
    "label.device": ("设备", "device"),
    "label.vad": ("VAD", "vad"),
    "label.source": ("音源", "source"),
    "label.file": ("文件", "file"),
    "label.sink": ("默认输出设备", "default sink"),
    "label.mic": ("默认输入设备", "default source"),
    "label.sources": ("采集源", "sources"),
    "downloading": (
        "本地没有该模型，正在从 Hugging Face 下载 …",
        "model not found locally, downloading from Hugging Face …",
    ),
    "first_compile": (
        "首次在 NPU 上编译模型（约 1-3 分钟），之后走缓存 …",
        "first run on NPU compiles the model (1-3 min), later runs are cached …",
    ),
    "loaded": ("加载完成，用时 {seconds:.1f}s", "loaded in {seconds:.1f}s"),
    "load_failed": (
        "在 {device} 上加载模型失败：{error}",
        "failed to load model on {device}: {error}",
    ),
    "vad.silero": ("silero（{path}，{device}）", "silero ({path}, {device})"),
    "vad.energy": ("energy（无依赖兜底）", "energy (dependency-free fallback)"),
    "vad.fallback": (
        "Silero VAD 不可用（{error}），回退到能量 VAD",
        "Silero VAD unavailable ({error}), falling back to energy VAD",
    ),
    "monolingual": (
        "模型 {model} 是纯英文模型，已忽略语言设置",
        "model {model} is English-only, ignoring the language setting",
    ),
    "stats": (
        "{device}: {decode:.2f}s / {audio:.1f}s 音频  RTF={rtf:.2f}  avg={avg:.2f}",
        "{device}: {decode:.2f}s for {audio:.1f}s audio  RTF={rtf:.2f}  avg={avg:.2f}",
    ),
    "decode_error": ("[解码失败] {error}", "[decode error] {error}"),
    "arg.model": (
        "模型别名（{aliases}）、OpenVINO IR 目录或 HF repo id；auto=按语言挑选",
        "model alias ({aliases}), OpenVINO IR dir, or HF repo id; auto=pick by language",
    ),
    "arg.device": ("OpenVINO 设备", "OpenVINO device"),
    "arg.lang": (
        "语言码（zh、en、ja…）；不填则跟随系统 locale，auto=Whisper 自动检测",
        "language code (zh, en, ja, ...); unset follows the system locale, auto=Whisper detection",
    ),
    "arg.source": (
        "音源：system（默认输出设备的 monitor）、mic，或 PipeWire 节点名",
        "audio source: system (default sink monitor), mic, or a PipeWire node name",
    ),
    "arg.file": ("用 wav 文件代替实时采集", "transcribe a wav file instead of capturing"),
    "arg.srt": ("实时写入 .srt 字幕", "write subtitles to an .srt file"),
    "arg.txt": ("把成句写入文本文件", "append final lines to a text file"),
    "arg.no_partial": ("只显示成句，不显示滚动草稿", "only show finished utterances"),
    "arg.partial_interval": ("草稿刷新间隔（秒的新音频）", "seconds of new audio between live decodes"),
    "arg.partial_min": ("开始草稿识别的最短音频（秒）", "minimum utterance length before partial decoding"),
    "arg.partial_window": ("草稿最多解码的尾部音频（秒）", "trailing seconds decoded for partials"),
    "arg.vad": ("语音活动检测器", "voice activity detector"),
    "arg.vad_model": ("silero 模型路径（缺失时自动下载）", "silero_vad.onnx path (downloaded if missing)"),
    "arg.vad_device": ("VAD 的 OpenVINO 设备", "OpenVINO device for the VAD"),
    "arg.hangover": ("判定一句结束的静音长度（ms）", "silence (ms) that ends an utterance"),
    "arg.max_utterance": ("单句强制切分长度（ms）", "forced cut length (ms)"),
    "arg.beams": ("beam size", "beam size"),
    "arg.models_dir": ("模型目录", "model directory"),
    "arg.cache": ("OpenVINO 编译缓存目录（加速 NPU 启动）", "OpenVINO compile cache dir (speeds up NPU load)"),
    "arg.stats": ("每句后打印实时率", "print the real-time factor after each segment"),
    "arg.list_sources": ("列出采集源后退出", "list capture sources and exit"),
    "arg.ui_lang": ("界面语言：auto/zh/en", "interface language: auto/zh/en"),
    "arg.realtime": ("配合 --file，按 1x 速度播放", "play the file at 1x speed (with --file)"),
}


def detect_ui_lang(value: str | None = "auto") -> str:
    """'auto' -> the shell locale; anything else -> 'zh' or 'en'."""
    if value in (None, "auto"):
        env = (os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or "en")
        value = env
    value = (value or "en").lower()
    return "zh" if value.startswith("zh") else "en"


def detect_speech_lang() -> str:
    """Default ASR language, from the same locale information."""
    return "zh" if detect_ui_lang("auto") == "zh" else "en"


class Messages:
    def __init__(self, ui_lang: str | None = "auto") -> None:
        self.lang = detect_ui_lang(ui_lang)

    def __call__(self, key: str, **kwargs: object) -> str:
        table = _MESSAGES.get(key)
        if table is None:  # pragma: no cover - programming error
            return key
        text = table[0] if self.lang == "zh" else table[1]
        return text.format(**kwargs) if kwargs else text
