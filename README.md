# live-subtitle

Real-time subtitles on an **Intel NPU** (OpenVINO GenAI + Whisper):
PipeWire capture → Silero VAD segmentation → Whisper on the NPU → live terminal
subtitles (optionally an SRT file).

Tested on Arch Linux / Intel Core Ultra 5 125H (Meteor Lake, Intel AI Boost NPU) /
OpenVINO 2026.5 / Wayland + PipeWire.

```
00:00.9 And so, my fellow Americans.
00:05.2 Ask not what your country can do for you, ask what you can do for your country.
```

## Quick start

```bash
cd live-subtitle

# 0) one-shot launcher: creates .venv and installs deps on first run, then
#    passes every argument straight through to live-subtitle
./start.sh -l en

# 1) equivalent manual setup (optional)
uv venv --python 3.12 .venv
uv sync                     # installs dependencies from pyproject.toml + this package

# 2) list capture sources (default sink / default mic / all monitors)
./start.sh --list-sources

# 3) English subtitles from system audio (default: default sink monitor)
./start.sh -l en

# microphone input + SRT/TXT output
./start.sh -l en --source mic --srt out.srt --txt out.txt
```

Language defaults follow `$LC_ALL`/`$LANG`: `zh_*` → Chinese text with the `turbo`
model, everything else → English text with the `en` model. `-l auto` hands
language detection to Whisper, `-m auto` (default) picks the model for the language.

The first run downloads the model from Hugging Face into `models/` and compiles it
for the NPU (about 2 minutes for the large models); the compiled blobs are cached
in `.ov_cache/`, so later starts take ~2 s.

## Measured on this machine (NPU)

Whisper always runs its encoder over a fixed 30 s window, so a single decode costs
roughly a constant amount of time **regardless of utterance length**:

| model (`-m`) | per decode | utterance | RTF | first compile | disk |
|---|---|---|---|---|---|
| `turbo` = large-v3-turbo.zh fp16 | **1.8 s** | 2–16 s | 0.10–0.90 | ~130 s | 1.6 G + 2.2 G cache |
| `en` = distil-whisper-large-v3 fp16 | **1.6 s** | 2–16 s | 0.10–0.60 | ~120 s | 1.5 G |
| `small` = whisper-small.zh fp16 | **0.5 s** | 2–16 s | 0.03–0.25 | ~10 s | 470 M + 0.9 G cache |
| `en-small` = whisper-small fp16 | **0.5 s** | 2–16 s | 0.03–0.25 | ~10 s | 470 M |
| `base` = whisper-base.zh fp16 | **0.2 s** | 2–16 s | 0.02–0.10 | ~6 s | 148 M |

For fp16 `small` the iGPU is *slower* than the NPU (0.71 s vs 0.57 s), so the NPU
really is the right device here.

Recommendations: `-l en` (distil, correct punctuation and capitalisation) for
English, `-l zh` (turbo) for Chinese, `-m en-small` when you want ~0.5 s latency.

> ⚠️ Use **fp16** models on the NPU, not int8: the int8 decoders build a static KV
> cache, are ~5x slower and crash outright with `initial_prompt`
> (`KV slice ... out of range`).
>
> ⚠️ **English-only** models (`en*`, `distil-whisper`, i.e. every export *without* a
> `.zh` tag) reject the `language`
> and `task` arguments (`Cannot specify 'language' for not multilingual model`).
> The code detects them from `generation_config.json` (`lang_to_id`) plus the model
> name and simply omits those arguments, warning you when you asked for another
> language.
>
> ⚠️ `--task translate` **does not work** with openvino-genai 2026.5: the argument is
> accepted but the output stays in the source language (verified: Chinese audio →
> Chinese text). For English subtitles feed English audio; translating Chinese
> speech to English needs a separate translation model.

## Options

| option | meaning |
|---|---|
| `-m, --model` | `auto` (default, by language) / `turbo` / `large` / `small` / `base` / `tiny` / `en` / `en-large` / `en-small` / `en-base` / `en-tiny`, an OpenVINO IR dir, or a HF repo id |
| `-d, --device` | `NPU` (default) / `GPU` / `CPU` |
| `-l, --lang` | language code; unset follows the locale, `auto` = Whisper detection |
| `--ui-lang` | interface language of the tool itself: `auto` (default) / `zh` / `en` |
| `-s, --source` | `system` (default sink monitor) / `mic` / an explicit PipeWire node |
| `--task` | `transcribe` (default) or `translate` (see the caveat above) |
| `-f, --file` | decode a wav file instead of capturing, `--realtime` plays it at 1x |
| `--srt/--txt` | write an SRT file / plain text lines live |
| `--no-partial` | only show finished utterances, hide the live draft line |
| `--partial-interval` | seconds of new audio between draft decodes (default 0.7) |
| `--hangover` | silence that closes an utterance, ms (default 600 zh / 800 en) |
| `--max-utterance` | forced cut length in ms (default 14000) |
| `--vad` | `silero` (default) or `energy` |
| `--cache` | OpenVINO compile cache directory (default `.ov_cache`) |
| `--stats` | print the real-time factor after each segment |

## How it works

```
parec (PipeWire/PA)  ──f32le 16k mono──►  Silero VAD (OpenVINO on CPU, <1ms/32ms)
                                              │
                             utterance cut after 600-800 ms of silence, 240 ms preroll
                                              │
                     ┌────────────────────────┴───────────────────────┐
              draft: every 0.7 s, decode the last 12 s        final: one decode each
                     └───────────────► WhisperPipeline (NPU) ◄───────┘
                                              │
                        committed lines above + a single overwritten draft line / SRT
```

- **Silero VAD instead of an energy gate**: an RMS threshold happily triggers on
  music, fan noise or key clicks, and Whisper then hallucinates confidently
  ("chili pepper" on quiet noise, "ginger" on louder noise).
  Silero runs on the CPU in well under 1 ms per 32 ms frame and never steals NPU
  time.
- **One decode thread, latest-wins drafts**: the NPU gains nothing from concurrent
  requests. Drafts occupy a single "latest audio wins" slot while finals are queued,
  so no utterance is ever dropped.
- **End-to-end latency** ≈ VAD hangover (0.6–0.8 s) + one decode (1.8 s turbo,
  1.6 s distil, 0.5 s small). The draft line updates while the person is still talking.

## Self-check

```bash
.venv/bin/python -m unittest discover -s tests -v    # 12 cases: VAD, timestamps, text
                                                     # cleanup, model/language/i18n logic
./start.sh -f some.wav --no-partial                  # full pipeline on a wav
```

## Troubleshooting

- **`NPU` missing from `available_devices`**: install `linux-firmware`, load
  `intel_vpu` (`lsmod | grep intel_vpu`, `/dev/accel`), and keep the
  `openvino-intel-npu-plugin` version in sync with `openvino`.
- **First run hangs for two minutes**: that is the NPU compiling the model;
  `.ov_cache/` growing is expected. `rm -rf .ov_cache` resets it.
- **Silence or hallucinations**: check `--list-sources`, use `--source mic` or an
  explicit monitor node, and raise `--hangover` in noisy rooms.
- **Want a real on-screen overlay**: this project emits text only. On Wayland you
  can pipe it into `gtk4-layer-shell`/`swayosd`/an OBS text source, or just park a
  semi-transparent terminal at the bottom of the screen.

## Layout

```
src/live_subtitle/
  audio.py    parec capture -> 16k mono float32
  vad.py      Silero VAD (ONNX/OpenVINO) + energy fallback + segmentation state machine
  asr.py      WhisperPipeline wrapper, model aliases/download, language logic, text cleanup
  worker.py   decoding thread (latest-wins drafts, queued finals)
  render.py   terminal renderer (committed lines + overwritten draft) and SRT/TXT writers
  i18n.py     zh/en message catalogue (--ui-lang, follows locale)
  cli.py      CLI and main loop
```
