# tuitella

**Ask standing typed questions about a live video stream and get typed answers with probabilities on your own machine.**

*One local process. Video files and webcams. Yes/no, choice, and count answers as JSONL. No account, no telemetry.*

## Install

Requires `ffmpeg`, `llama-server` (from llama.cpp), a vision GGUF + `mmproj`, and `uv`.

```bash
uv sync
uv run tuitella status --json
```

Stream typed answers over a video file (auto-launching `llama-server`):

```bash
uv run tuitella run \
  --video eval/clips/bird-feeder.ogv \
  --questions examples/camera-trap.json \
  --fps 1 \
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
uv run tuitella run --video f.mp4 --questions q.json [--realtime] [--out events.jsonl]
uv run tuitella eval --manifest eval/manifest.json --model M.gguf --mmproj P.gguf --json
uv run tuitella manifest                            # emit full declarative tool manifest
```

## Event format

`tuitella run` emits one JSON object per line:
- `answer`: `frame_index`, `frame_ts_s`, `captured_at_ms`, `answered_at_ms`, `age_ms`, `latency_ms`, `dropped_before_frame`, `question_id`, `question_type`, `answer` (value, probability, per-option probabilities, confidence).
- `drop`: `dropped_count`, `first_dropped_index`, `last_dropped_index`, `reason` (`evaluator_busy`), emitted whenever stale frames are dropped in `--realtime` or `--webcam` mode.
- `summary`: `verdict`, `frames_captured`, `frames_evaluated`, `frames_dropped`, `observed_fps`, `elapsed_s`.

## Verify it yourself

```bash
uv run ruff check src tests
uv run pytest -v
uv run tuitella eval --manifest eval/manifest.json --model M.gguf --mmproj P.gguf --json
```

Observed on Batch A (2026-12-08, `LFM3-VL-2B-Q4_K_M.gguf` + `mmproj-LFM3-VL-2B-F16.gguf`, 4 public camera-trap / bird-feeder clips, 12 moments, 4 questions/frame, **observed, not a benchmark**):

| Question type | Correct | Accuracy |
|---|---|---|
| `yes_no` | 12 / 12 | 100.0% |
| `choice` | 22 / 24 | 91.7% |
| `count` | 10 / 12 | 83.3% |
| **Overall** | **44 / 48** | **91.7%** |

Observed throughput: **0.881 FPS** on 4 questions/frame (1.436 FPS on 3 questions/frame during the `bird-feeder.ogv` stream check).

## License

MIT. See [docs/SPEC.md](docs/SPEC.md) for the §0 agent contract and architecture.
