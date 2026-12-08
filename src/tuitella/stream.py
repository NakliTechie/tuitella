"""Continuous frame evaluation loop, drop accounting, JSONL event writer, and atomic run state."""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

from .engine import FrameEvaluator
from .memory import AnswerLogMemory
from .motion import frame_signature, signature_diff
from .questions import QuestionSet
from .sources import LatestFrameMailbox, PaceMode, produce_frames

STATE_DIR = Path(".tuitella")
LAST_RUN_FILE = STATE_DIR / "last-run.json"


@dataclass(frozen=True)
class StreamSummary:
    verdict: Literal["OK", "DEGRADED", "FAILED"]
    source_kind: Literal["file", "webcam"]
    source: str
    question_count: int
    frames_captured: int
    frames_evaluated: int
    frames_reused: int
    frames_dropped: int
    observed_fps: float
    elapsed_s: float

    def to_event(self) -> dict[str, object]:
        return {
            "event_type": "summary",
            "verdict": self.verdict,
            "source_kind": self.source_kind,
            "source": self.source,
            "question_count": self.question_count,
            "frames_captured": self.frames_captured,
            "frames_evaluated": self.frames_evaluated,
            "frames_reused": self.frames_reused,
            "frames_dropped": self.frames_dropped,
            "observed_fps": self.observed_fps,
            "observed_note": "observed, not a benchmark",
            "elapsed_s": self.elapsed_s,
        }


def write_atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_last_run(state_root: Path | None = None) -> dict[str, object] | None:
    target = (state_root or Path.cwd()) / LAST_RUN_FILE
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _emit(out: TextIO, record: dict[str, object]) -> None:
    out.write(json.dumps(record, separators=(",", ":")) + "\n")
    out.flush()


async def evaluate_with_memory(
    evaluator: FrameEvaluator,
    jpeg_bytes: bytes,
    question_set: QuestionSet,
    *,
    frame_index: int,
    ts_s: float,
    memory: AnswerLogMemory | None,
) -> tuple[dict[str, object], float]:
    """Evaluate current-frame questions cleanly, then memory questions with rolling log context."""
    current_qs = {qid: q for qid, q in question_set.questions.items() if not q.uses_memory}
    memory_qs = {qid: q for qid, q in question_set.questions.items() if q.uses_memory}

    answers = {}
    latency_ms = 0.0
    if current_qs:
        cur_outcome = await evaluator.evaluate_frame(
            jpeg_bytes, QuestionSet(questions=current_qs), context_text=None
        )
        answers.update(cur_outcome.answers)
        latency_ms += cur_outcome.latency_ms

    if memory_qs:
        cur_line = (
            memory.format_entry(frame_index, ts_s, answers, question_set)
            if memory is not None
            else None
        )
        ctx = memory.format_context(current_line=cur_line) if memory is not None else None
        mem_outcome = await evaluator.evaluate_frame(
            jpeg_bytes, QuestionSet(questions=memory_qs), context_text=ctx
        )
        answers.update(mem_outcome.answers)
        latency_ms += mem_outcome.latency_ms

    if memory is not None:
        memory.record(frame_index, ts_s, answers, question_set)
    return answers, round(latency_ms, 2)


async def run_stream(
    *,
    evaluator: FrameEvaluator,
    question_set: QuestionSet,
    source_kind: Literal["file", "webcam"],
    source: str,
    fps: float = 1.0,
    max_size: int = 448,
    pace: PaceMode | None = None,
    max_frames: int | None = None,
    duration_s: float | None = None,
    memory_window: int = 0,
    motion_threshold: float = 0.0,
    out: TextIO,
    state_root: Path | None = None,
) -> StreamSummary:
    """Run capture + evaluation concurrently and write JSONL events to `out`."""
    resolved_pace: PaceMode = pace or ("realtime" if source_kind == "webcam" else "asap")
    mailbox = LatestFrameMailbox(pace=resolved_pace)
    memory = AnswerLogMemory(max_entries=memory_window) if memory_window > 0 else None
    producer = asyncio.create_task(
        produce_frames(
            mailbox,
            source_kind=source_kind,
            source=source,
            fps=fps,
            max_size=max_size,
            max_frames=max_frames,
            duration_s=duration_s,
        )
    )

    t0 = time.monotonic()
    frames_evaluated = 0
    frames_reused = 0
    prev_sig: bytes | None = None
    prev_answers: dict[str, object] | None = None
    prev_frame_index: int | None = None
    try:
        while True:
            frame, drop = await mailbox.get()
            if frame is None:
                break
            dropped_before = 0
            if drop is not None:
                dropped_before = drop.dropped_count
                _emit(
                    out,
                    {
                        "event_type": "drop",
                        "dropped_count": drop.dropped_count,
                        "first_dropped_index": drop.first_dropped_index,
                        "last_dropped_index": drop.last_dropped_index,
                        "reason": "evaluator_busy",
                    },
                )

            reused_from: int | None = None
            curr_sig = frame_signature(frame.jpeg_bytes) if motion_threshold > 0.0 else None
            if (
                motion_threshold > 0.0
                and curr_sig is not None
                and prev_sig is not None
                and prev_answers is not None
                and prev_frame_index is not None
                and signature_diff(prev_sig, curr_sig) < motion_threshold
            ):
                answers = prev_answers
                latency_ms = 0.0
                reused_from = prev_frame_index
                frames_reused += 1
            else:
                answers, latency_ms = await evaluate_with_memory(
                    evaluator,
                    frame.jpeg_bytes,
                    question_set,
                    frame_index=frame.index,
                    ts_s=frame.ts_s,
                    memory=memory,
                )
                prev_sig = curr_sig
                prev_answers = answers
                prev_frame_index = frame.index
            answered_at_ms = int(time.time() * 1000)
            age_ms = round(max(0.0, float(answered_at_ms - frame.captured_at_ms)), 2)
            frames_evaluated += 1

            for qid, q in question_set.questions.items():
                ans = answers[qid]
                event_rec: dict[str, object] = {
                    "event_type": "answer",
                    "frame_index": frame.index,
                    "frame_ts_s": frame.ts_s,
                    "captured_at_ms": frame.captured_at_ms,
                    "answered_at_ms": answered_at_ms,
                    "age_ms": age_ms,
                    "latency_ms": latency_ms,
                    "dropped_before_frame": dropped_before,
                    "question_id": qid,
                    "question_type": q.type,
                    "answer": ans.model_dump(),
                }
                if reused_from is not None:
                    event_rec["reused_from_frame"] = reused_from
                _emit(out, event_rec)
    finally:
        if not producer.done():
            producer.cancel()
            try:
                await producer
            except asyncio.CancelledError:
                pass
        else:
            await producer

    elapsed_s = round(max(0.001, time.monotonic() - t0), 3)
    observed_fps = round(frames_evaluated / elapsed_s, 3)
    verdict: Literal["OK", "DEGRADED", "FAILED"] = "OK" if frames_evaluated > 0 else "FAILED"
    summary = StreamSummary(
        verdict=verdict,
        source_kind=source_kind,
        source=source,
        question_count=len(question_set.questions),
        frames_captured=mailbox.frames_captured,
        frames_evaluated=frames_evaluated,
        frames_reused=frames_reused,
        frames_dropped=mailbox.frames_dropped,
        observed_fps=observed_fps,
        elapsed_s=elapsed_s,
    )
    event = summary.to_event()
    _emit(out, event)
    write_atomic_json((state_root or Path.cwd()) / LAST_RUN_FILE, event)
    return summary
