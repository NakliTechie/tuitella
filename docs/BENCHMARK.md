# Benchmark Results

Recorded before any optimisation (strict Feature complete → Benchmark → Optimise order).

## Setup

- **Machine:** Apple Silicon macOS (10 CPU threads, Metal GPU, uncontended)
- **Model:** `LFM3-VL-2B-Q4_K_M.gguf` + `mmproj-LFM3-VL-2B-F16.gguf` (from `/Volumes/Models2/Models/lfm3-vl/`)
- **Backend:** stock `llama-server` build 12110 (`-np 4 -c 8192 --cache-ram 0 --ctx-checkpoints 32 --checkpoint-min-step 0`)
- **Frame scale:** `max_size = 448` px
- **Runner:** `uv run python scripts/benchmark.py --model ... --mmproj ... --sb-videos 6`

## Untuned baseline (2026-12-08)

| Suite | Scope | Correct / Total | Accuracy | Throughput (FPS) | Notes |
|---|---|---:|---:|---:|---|
| Local Batch A (`eval/manifest.json`) | 4 public clips, 12 frames, 4 Q/frame (`yes_no`, `choice`, `count`) | 44 / 48 | **91.7%** | **1.134** | `yes_no` 12/12 (100%), `choice` 22/24 (91.7%), `count` 10/12 (83.3%) |
| Local Batch B (`eval/manifest-memory.json`) | 3 public clips, 9 frames, rolling text-log memory | 26 / 30 | **86.7%** | **0.767** | `yes_no` 19/21 (90.5%), `choice` 7/9 (77.8%); 20/20 on post-frame-0 |
| Local Batch C (`eval/manifest-location.json`) | 4 public clips, 5 frames, `location_text` + `bbox` | 10 / 10 | **100.0%** | **1.269** | `location_text` 5/5, `bbox` 5/5 (IoU >= 0.15 + negative `found=false`) |
| Public `StreamingBench` (`mjuicem/StreamingBench`) | Real-Time Visual Understanding, 6 smallest videos in `201-250` (`sample_213, 235, 221, 219, 236, 237`), 30 4-way MCQs, single frame at `time_stamp` | 15 / 30 | **50.0%** | **2.349** | `Causal Reasoning` 8/15 (53.3%), `Prospective Reasoning` 7/15 (46.7%); random chance = 25.0%; 425.7 ms/question |

## Largest bottleneck identified by the baseline

Inspecting `llama-server` slot timings during the baseline run showed two concrete gaps:
1. **Redundant warm-up prefill on single-question frames and non-caching backbones:** `llamajev` always runs `N + 1` calls (1 warm-up + `N` branches) per frame. On `StreamingBench` (`N = 1`), it ran 2 full image encodes + prefills per question (`188 ms + 250 ms = 438 ms`). On `LFM3-VL-2B` (hybrid conv/attention), `cached_tokens` across branches was `0`, so the warm-up call added ~160 ms of pure overhead on every frame.
2. **No motion gate for static frames:** In continuous camera-trap / home-camera streams, unchanged frames still trigger full VLM inference.
