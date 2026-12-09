<h1 align="center">tuitella</h1>

**Ask standing plain-English questions about a live video stream and receive typed answers with probabilities on your own machine.**

*It runs as one local Python process over unmodified llama.cpp on macOS and Linux, with no account and no telemetry.*

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.1.0-555?style=flat-square" alt="release v0.1.0">
  <img src="https://img.shields.io/badge/license-MIT-555?style=flat-square" alt="license MIT">
  <img src="https://img.shields.io/badge/llama.cpp-unpatched-555?style=flat-square" alt="llama.cpp unpatched">
  <img src="https://img.shields.io/badge/account-none-555?style=flat-square" alt="account none">
</p>

<p align="center"><img src="docs/img/hero.png" alt="tuitella evaluating a garden bird-feeder frame with a green bounding box and five standing typed answers with probabilities" width="760"></p>

## Install

| Requirement | Setup |
|---|---|
| `ffmpeg` and `llama-server` | `brew install ffmpeg llama.cpp` (macOS) or your system package manager |
| Vision GGUF + `mmproj` | Download a vision GGUF and projector (e.g. `LFM3-VL-2B-Q4_K_M` or `gemma-4-12b-it-qat-q4_0`) |
| `tuitella` (Python 3.12+) | `git clone https://github.com/NakliTechie/tuitella && cd tuitella && uv sync` |

Run `uv run tuitella status --json` to confirm `ffmpeg` and `llama-server` are available, then stream typed JSONL answers over a bundled sample clip:

```bash
uv run tuitella run \
  --video eval/clips/bird-feeder.ogv \
  --questions examples/camera-trap.json \
  --fps 1 --memory-window 16 --motion-threshold 0.03 \
  --model /path/to/LFM3-VL-2B-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-LFM3-VL-2B-F16.gguf
```

You need no config file, no account, and no separate server setup when passing `--model` and `--mmproj`. To score the four bundled public clips with one command, run `uv run tuitella eval --manifest eval/manifest.json --model M.gguf --mmproj P.gguf --json`.

## Why

You have a camera feed or recorded video and you want structured signals—whether an animal is present, how many appear, whether one left earlier, and where it is—without paying per-hour cloud fees or parsing free-form prose. **tuitella** decodes video files and webcams through `ffmpeg`, scores standing `yes_no`, `choice`, and `count` questions as calibrated-format probability distributions via [`llamacpp-jev`](https://github.com/NakliTechie/llamacpp-jev), and handles `location_text` and normalized `bbox` readouts through JSON-schema constraints on stock `llama-server`. Live physical webcam capture has not yet been exercised end to end on a physical camera (AVFoundation device listing and the realtime drop-latest mailbox are verified in tests), and multi-question KV prefix reuse depends on the underlying GGUF architecture.

## Results

<p align="center"><img src="docs/img/benchmark-results.svg" alt="Bar chart comparing LFM3-VL-2B and Gemma-4-12B accuracy across four suites and throughput in FPS" width="760"></p>

*LFM3-VL-2B (1.4 GB) reaches 5.59 FPS on 100 real-time StreamingBench questions (55.0% accuracy), while Gemma-4-12B (6.7 GB) reaches 67.0% on StreamingBench and 96.7% on rolling temporal memory on a 24 GB MacBook Pro; `--motion-threshold 0.03` reaches 8.23 FPS on a static night trail-camera clip.*

Reproduce with `uv run python scripts/benchmark_matrix.py` (raw numbers and 20-video subset list in [docs/BENCHMARK.md](docs/BENCHMARK.md)).

## Standing questions, memory, and pacing

Define standing questions in JSON as `yes_no`, `choice` (2 to 64 options), `count` (`0..N+`), `location_text`, or `bbox` (`[x1, y1, x2, y2]`). Mark temporal questions with `"uses_memory": true` and pass `--memory-window N` so tuitella evaluates current-frame vision cleanly before passing a bounded text log of earlier answers to memory questions.

In `--webcam` or `--realtime` mode, a 1-slot latest-frame mailbox evicts stale frames and emits explicit `drop` events so evaluation never falls behind live video. Pass `--motion-threshold 0.03` to skip unchanged frames via a 32x32 grayscale diff and tag reused answers with `reused_from_frame`.

## Commands

```bash
uv run tuitella status --json                                         # inspect ffmpeg, llama-server, backend, and last run
uv run tuitella sources [--video clip.mp4] --json                     # list webcams and verify a video file path
uv run tuitella validate --questions q.json --json                    # validate a standing questions JSON file
uv run tuitella run --video f.mp4 --questions q.json [--realtime]     # stream JSONL answers, drops, and summary
uv run tuitella run --webcam 0 --questions q.json --connect URL       # stream from a webcam against a running llama-server
uv run tuitella eval --manifest eval/manifest.json --model M --mmproj P --json  # score labelled clips (fail-closed)
uv run tuitella manifest                                              # print the declarative tool manifest
```

Every CLI subcommand dispatches through the same `CommandBus` declared in `tuitella manifest` (`src/tuitella/manifest.py`).

## Verify it yourself

```bash
uv run ruff check src tests scripts/benchmark_matrix.py               # lint source, tests, and benchmark runner
uv run pytest -v                                                      # 14 offline tests: schema, drops, memory, bbox, parity
uv run tuitella eval --manifest eval/manifest.json --model M --mmproj P --json  # live 4-clip accuracy and FPS check
```

The offline suite verifies question roundtrips, realtime frame dropping, rolling memory isolation, bounding-box IoU matching, fail-closed evaluation on missing clips, and manifest-to-command-bus parity. End-to-end live inference has been verified on four Wikimedia Commons wildlife clips and 20 `mjuicem/StreamingBench` videos with `LFM3-VL-2B-Q4_K_M` and `gemma-4-12b-it-qat-q4_0`.

## License

MIT. — [spec](docs/SPEC.md) · [benchmarks](docs/BENCHMARK.md) · [memory study](docs/MEMORY-STUDY.md) · [changelog](CHANGELOG.md)
