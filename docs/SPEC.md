# tuitella Specification

**Tier: Tool.** One local process that turns a video stream (file or webcam) and standing typed questions (`yes_no`, `choice`, `count`) into a continuous JSONL event stream of typed answers with probabilities.

## §0 Agent Contract (DRIVER.md)

This section governs how an agent drives `tuitella`. Every command, schema, and error path answers to it.

### 1. Single perception act

`tuitella status --json` is the single entry point. In one bounded call (< 4 KB), it reports:
- `verdict`: closed enum (`OK`, `DEGRADED`, `BLOCKED`, `FAILED`)
- `runtime`: `ffmpeg` availability, `llama-server` availability, Python/llamajev version
- `backend`: configured URL, reachability, served model, vision modality (`true`/`false`), slot count
- `last_run`: summary of the most recent run from `.tuitella/last-run.json` (or `null`)
- `manifest_version`: tool manifest schema version
- `remedy`: exact next command when `verdict != "OK"`, else `null`

### 2. Closed vocabularies and structured output

- Every command accepts `--json` (machine-decidable JSON on stdout; human text otherwise; `run` always emits JSONL events to stdout or `--out`).
- Verdict enum: `OK` | `DEGRADED` | `BLOCKED` | `FAILED` | `INDETERMINATE`.
- Error code enum:
  - `INVALID_ARGS` (exit 2) — malformed flags or question file; remedy names the offending field.
  - `SOURCE_UNAVAILABLE` (exit 3) — video file missing, unreadable, or webcam unavailable; remedy names `tuitella sources --json`.
  - `BACKEND_UNREACHABLE` (exit 4) — `llama-server` not running or failed to start; remedy gives the exact `--model`/`--mmproj` or `--connect` flags.
  - `VISION_UNSUPPORTED` (exit 5) — backend lacks `--mmproj`; remedy names `--mmproj <path>`.
  - `EVALUATION_FAILED` (exit 6) — inference error or timeout on a frame.
  - `BUDGET_EXCEEDED` (exit 7) — temp directory file or byte cap reached.
- Exit codes map 1:1 to next action: `0` = `OK`, `2` = fix inputs, `3` = fix source, `4` = start/connect backend, `5` = pass `--mmproj`, `6` = inspect inference error, `7` = clean temp dir.

### 3. Output-size bounds

- `status`, `sources`, `validate`, `manifest`: O(1) bounded JSON (< 8 KB).
- `run`: strictly 1 JSONL line per `(evaluated_frame, question)` plus at most 1 `drop` line per contiguous drop gap and 1 final `summary` line. No raw base64 images are ever written to stdout or logs.
- `eval`: 1 bounded JSON report (< 32 KB) with aggregate accuracy per question type, observed FPS ("observed, not a benchmark"), and per-clip mismatches only.

### 4. Crash-safety and idempotency

- JSONL event streams flush line-by-line; a crash leaves complete prior lines intact.
- State files (`.tuitella/last-run.json`) are written via temp file + atomic `os.replace`.
- Managed `llama-server` and `ffmpeg` subprocesses run in their own process groups and are terminated in `finally` and signal (`SIGINT`/`SIGTERM`) handlers.
- Temporary extraction/eval directories are created under one capped directory (at most 5,000 files and 500 MB) and deleted on success, failure, or interrupt.

### 5. Trajectory and memory

- `.tuitella/last-run.json` stores the last run's source, question count, evaluated frames, dropped frames, observed FPS, and exit verdict. `tuitella status --json` renders it on demand.

### 6. Accretion mechanism

- `eval/manifest.json` is an append-only labelled clip set with recorded licences. Every newly discovered misclassification can be added as a timestamped ground-truth moment in `eval/manifest.json`, permanently ratcheting `tuitella eval` coverage without code changes.

### 7. Layer tower (each layer imports only layers below)

1. `questions` — typed question models (`yes_no`, `choice`, `count`), validation, and conversion to `llamajev` `SystemOneRequest`
2. `sources` — `ffmpeg`-backed video file and webcam frame readers + 1-slot `LatestFrameMailbox` drop policy
3. `engine` — in-process `llamajev` `EvaluationService` wrapper + `llama-server` lifecycle (`--model`/`--mmproj` or `--connect`)
4. `stream` — frame evaluation loop, drop accounting, answer-age calculation, and JSONL event emission
5. `evalset` — labelled clip evaluator (external ground-truth comparison, accuracy by type, observed FPS)
6. `commands` & `manifest` — single `CommandBus` and declarative `TOOL_MANIFEST` ("two doors, one core")
7. `cli` — argument parser and renderer dispatching exclusively through `CommandBus`

### 8. Evaluator boundary (fail closed)

- `tuitella eval` reads `eval/manifest.json` read-only and never modifies ground truth.
- If any clip is missing, unreadable, or the backend fails to evaluate any sampled moment, `eval` returns verdict `INDETERMINATE` (non-zero exit), never `OK`.

---

## §1 Question Schema

Standing questions are defined in a JSON file (or inline JSON):

```json
{
  "questions": {
    "animal_present": {
      "type": "yes_no",
      "instructions": "Is there an animal visible in the frame?"
    },
    "lighting": {
      "type": "choice",
      "instructions": "What are the lighting conditions?",
      "options": {
        "day": "Daylight or bright outdoor light",
        "night": "Nighttime or infrared dark scene",
        "indoor": "Artificial indoor lighting"
      }
    },
    "animal_count": {
      "type": "count",
      "instructions": "How many animals are visible in the frame?",
      "max_count": 4
    }
  }
}
```

- `yes_no` → `llamajev` `NoulQuestion`. Output: `{"value": bool, "probability": float, "probabilities": {"yes": p, "no": 1-p}, "confidence": float}`.
- `choice` → `llamajev` `ChoiceQuestion` (2–64 options). Output: `{"value": str, "probability": float, "probabilities": {...}, "confidence": float}`.
- `count` → `llamajev` `ScoreQuestion` over `["0 (none)", "1", ..., "<max_count> or more"]` (default `max_count = 4`). Output: `{"value": int, "at_least": bool, "label": str, "expected": float, "probability": float, "probabilities": {"0": ..., "4+": ...}, "confidence": float}`.

## §2 Event Stream Format (JSONL)

Every line is a self-contained JSON object with `event_type`:

- `answer` (one line per evaluated frame per question):
  `{"event_type": "answer", "frame_index": 12, "frame_ts_s": 2.4, "captured_at_ms": 1733676000100, "answered_at_ms": 1733676000620, "age_ms": 520.0, "latency_ms": 480.0, "dropped_before_frame": 3, "question_id": "animal_present", "question_type": "yes_no", "answer": {...}}`
- `drop` (emitted whenever `dropped_before_frame > 0` before the next evaluated frame):
  `{"event_type": "drop", "dropped_count": 3, "first_dropped_index": 9, "last_dropped_index": 11, "reason": "evaluator_busy"}`
- `summary` (one line at end of stream):
  `{"event_type": "summary", "verdict": "OK", "frames_captured": 25, "frames_evaluated": 20, "frames_dropped": 5, "observed_fps": 2.1, "observed_note": "observed, not a benchmark", "elapsed_s": 9.5}`

## §3 Drop Policy

- A background reader decodes frames from `ffmpeg` (scaled to `--max-size`, default `448` px on longest side) and places each frame into a 1-slot `LatestFrameMailbox`.
- In `realtime` pace (default for webcam, `--realtime` for files): if the evaluator has not taken the previous frame when a new one arrives, the mailbox overwrites it, increments the drop counter, and records the dropped frame index range. The evaluator always works on the newest frame and never falls behind live video.
- In `asap` pace (default for video files): the reader blocks until the evaluator consumes the current frame (zero drops) so offline file runs and labelled-set evaluations are deterministic.

## §4 Tool Manifest (Two Doors, One Core)

All commands are declared in `src/tuitella/manifest.py` and dispatched through `CommandBus`:
- `status` — single perception act
- `sources` — list available webcam devices and verify a video file path
- `validate` — validate a questions JSON file against the schema
- `run` — stream typed answers over a video file or webcam
- `eval` — evaluate a labelled clip manifest and report accuracy + observed FPS
- `manifest` — emit the full tool manifest as JSON

Non-delegable (`person_only: true`) acts are explicitly declared in the manifest:
- `paid_gpu_provision` — provisioning any paid cloud GPU requires explicit owner confirmation.
