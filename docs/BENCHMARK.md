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

## After Optimise (2026-12-08)

Two targeted changes with zero accuracy regression:
1. **Skip redundant warm-up prefill** (`src/tuitella/engine.py`): skip the `N + 1` warm-up call when `N = 1` or when the backend reports `cached_tokens == 0` on multi-branch frames.
2. **32x32 grayscale motion gate** (`src/tuitella/motion.py`, `--motion-threshold`): skip VLM inference and reuse prior typed answers (tagged `reused_from_frame`) when frame diff is below threshold.

| Suite | Baseline FPS | Optimised FPS | Speedup | Accuracy (before → after) |
|---|---:|---:|---:|---|
| Local Batch A (4 Q/frame) | 1.134 | **1.180** | +4.1% | 44/48 (91.7%) → 44/48 (91.7%) |
| Local Batch B (memory, 4–5 Q/frame) | 0.767 | **1.012** | +31.9% | 26/30 (86.7%) → 26/30 (86.7%) |
| Local Batch C (location, 2 Q/frame) | 1.269 | **1.269** | 0.0% | 10/10 (100.0%) → 10/10 (100.0%) |
| `StreamingBench` (30 MCQs, 1 Q/frame) | 2.349 | **4.980** | **2.12x** | 15/30 (50.0%) → 15/30 (50.0%) |
| `roe-deer-trail.webm` (6 frames @ 1 FPS, `--motion-threshold 0.03`) | — | **8.230** | — | 5/6 static frames reused (0.729 s total) |

## Multi-VLM comparison on 20 StreamingBench videos (2026-12-09)

Evaluated with `uv run python scripts/benchmark_matrix.py` on the same 20 downloaded `mjuicem/StreamingBench` Real-Time Visual Understanding videos (`sample_212..249`, 100 4-way MCQs) plus all 3 local manifests (88 questions), `max_size=448`, Apple Silicon 24 GB unified memory.

| Model | Weight size | Local A (48 Q) | Local B memory (30 Q) | Local C loc+bbox (10 Q) | StreamingBench (100 Q) | SB FPS (ms/Q) | Total wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LFM3-VL-2B-Q4_K_M` | 1.4 GB | **44/48 (91.7%)** @ 1.39 FPS | 26/30 (86.7%) @ 1.26 FPS | 10/10 (100%) @ 1.38 FPS | 55/100 (55.0%) | **5.585** (179 ms) | 50.6 s |
| `gemma-4-12b-it-qat-q4_0` | 6.7 GB | 43/48 (89.6%) @ 0.56 FPS | **29/30 (96.7%)** @ 0.32 FPS | 10/10 (100%) @ 0.24 FPS | **67/100 (67.0%)** | 0.620 (1613 ms) | 274.5 s |

- StreamingBench breakdown (2B → 12B): `Causal Reasoning` 18/35 (51.4%) → **23/35 (65.7%)**; `Prospective Reasoning` 37/65 (56.9%) → **44/65 (67.7%)**.
- `MiniCPM-V-4_7-35B-A3B-Q4_0` (19 GB) required `--n-cpu-moe 40` on 24 GB RAM (~1.3 tok/s prompt eval) and was deferred to a larger-memory machine (Mac Studio).
