# Changelog

All notable changes to `tuitella` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-12-09

### Added
- Local streaming video question-answering engine over unmodified `llama-server` via in-process [`llamacpp-jev`](https://github.com/NakliTechie/llamacpp-jev) (`src/tuitella/engine.py`, `src/tuitella/questions.py`).
- Typed standing questions with probability distributions: `yes_no`, `choice` (2–64 options), `count` (`0..N+`), `location_text`, and normalized `[x1, y1, x2, y2]` `bbox` via JSON-schema constrained readout.
- `ffmpeg`-backed video file and webcam frame sources with a 1-slot `LatestFrameMailbox` drop-latest policy in realtime/webcam mode and deterministic zero-drop `asap` mode for offline files (`src/tuitella/sources.py`).
- Continuous JSONL event stream (`answer`, `drop`, `summary`) with `frame_ts_s`, `age_ms`, `latency_ms`, `dropped_before_frame`, `reused_from_frame`, and atomic `.tuitella/last-run.json` state (`src/tuitella/stream.py`).
- Rolling text-log memory (`AnswerLogMemory`, `--memory-window N`) with split current-frame and `uses_memory: true` passes so prior observations never bias current-frame vision answers (`src/tuitella/memory.py`), plus architecture study of Memryoshka, StreamingVLM, and StreamTTT (`docs/MEMORY-STUDY.md`).
- 32x32 grayscale motion gate (`--motion-threshold`, `src/tuitella/motion.py`) to skip VLM inference on unchanged frames and reuse prior typed answers.
- Single `CommandBus` and declarative `TOOL_MANIFEST` ("two doors, one core") covering `status`, `sources`, `validate`, `run`, `eval`, and `manifest`, plus §0 agent contract (`docs/SPEC.md`, `src/tuitella/manifest.py`).
- Fail-closed external evaluator (`src/tuitella/evalset.py`) with 4 Wikimedia Commons camera-trap and bird-feeder clips (`eval/manifest.json`, `eval/manifest-memory.json`, `eval/manifest-location.json`) and reproducible `StreamingBench` benchmark runners (`scripts/benchmark.py`, `scripts/benchmark_matrix.py`, `docs/BENCHMARK.md`).
- Automatic `trust_env=False` for loopback `llama-server` URLs and skip of redundant `N + 1` warm-up prefill when `N = 1` or backend prefix cache reuse is zero.
