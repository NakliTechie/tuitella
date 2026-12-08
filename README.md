# tuitella

**Ask standing typed questions about a live video stream and get typed answers with probabilities on your own machine.**

*One local process. Video files and webcams. Yes/no, choice, count, memory, location text, and bounding boxes as JSONL. No account, no telemetry.*

## Install

Requires `ffmpeg`, `llama-server` (from llama.cpp), a vision GGUF + `mmproj`, and `uv`.

```bash
uv sync
uv run tuitella status --json
```

Stream typed answers over a video file (with optional rolling memory and motion gate):

```bash
uv run tuitella run \
  --video eval/clips/bird-feeder.ogv \
  --questions examples/camera-trap.json \
  --fps 1 --memory-window 16 --motion-threshold 0.03 \
  --model /path/to/LFM3-VL-2B-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-LFM3-VL-2B-F16.gguf
```

Or stream from a local webcam (drops stale frames so evaluation never falls behind live video):

```bash
uv run tuitella sources --json
uv run tuitella run --webcam 0 --questions examples/camera-trap.json --connect http://127.0.0.1:8090
```

## Why

Respan's Span-03 (announced December 2026) offers continuous typed vision questions as a hosted early-access service with no published weights or code. **tuitella** is an independent local rebuild on top of open vision GGUFs and [`llamacpp-jev`](https://github.com/NakliTechie/llamacpp-jev). It is not affiliated with Respan, and none of Respan's figures describe tuitella.

## Commands

Every command dispatches through one declarative tool manifest (`src/tuitella/manifest.py`):

```bash
uv run tuitella status --json                       # single perception act: runtime, backend, last run
uv run tuitella sources [--video f.mp4] --json      # list webcams and verify a video path
uv run tuitella validate --questions q.json --json  # validate standing questions schema
uv run tuitella run --video f.mp4 --questions q.json [--realtime] [--memory-window N] [--motion-threshold T]
uv run tuitella eval --manifest eval/manifest.json --model M.gguf --mmproj P.gguf --json
uv run tuitella manifest                            # emit full declarative tool manifest
```

## Question types & event stream

- **Questions:** `yes_no`, `choice` (2–64 options), `count` (`0..N+`), `location_text`, `bbox` (normalized `[x1, y1, x2, y2]`), plus `uses_memory: true` for questions about earlier moments via rolling text-log memory.
- **JSONL events:** `answer` (frame timestamp, `age_ms`, `latency_ms`, `dropped_before_frame`, optional `reused_from_frame`, typed answer with probabilities), `drop` (`evaluator_busy`), and `summary`.

## Verify it yourself

```bash
uv run ruff check src tests
uv run pytest -v
uv run python scripts/benchmark.py --model M.gguf --mmproj P.gguf --sb-videos 6
```

Measured 2026-12-08 on `LFM3-VL-2B-Q4_K_M.gguf` + `mmproj-LFM3-VL-2B-F16.gguf` (Apple Silicon Metal, `max_size=448`, full detail in [docs/BENCHMARK.md](docs/BENCHMARK.md)):

| Suite | Accuracy | Baseline FPS | Optimised FPS |
|---|---:|---:|---:|
| Local Batch A (4 clips, 12 frames, 4 Q/frame) | 44 / 48 (91.7%) | 1.134 | **1.180** |
| Local Batch B (3 clips, 9 frames, memory) | 26 / 30 (86.7%) | 0.767 | **1.012** |
| Local Batch C (4 clips, 5 frames, location + bbox) | 10 / 10 (100.0%) | 1.269 | **1.269** |
| `StreamingBench` (6 videos in `201-250`, 30 MCQs) | 15 / 30 (50.0%) | 2.349 | **4.980** |

## License

MIT. See [docs/SPEC.md](docs/SPEC.md), [docs/MEMORY-STUDY.md](docs/MEMORY-STUDY.md), and [docs/BENCHMARK.md](docs/BENCHMARK.md).
