"""Offline Batch B verification: rolling text-log memory and sequential eval."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tuitella.engine import EvalOutcome
from tuitella.evalset import evaluate_manifest
from tuitella.memory import AnswerLogMemory
from tuitella.questions import (
    QuestionSet,
    YesNoAnswer,
    load_questions,
)
from tuitella.sources import require_ffmpeg


def _make_test_video(path: Path, duration_s: float = 1.5, fps: int = 4) -> None:
    ffmpeg = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-f", "lavfi",
            "-i", f"testsrc=duration={duration_s}:size=160x120:rate={fps}",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_answer_log_memory_bounds_and_excludes_uses_memory():
    qset = load_questions(
        json.dumps(
            {
                "questions": {
                    "present": {"type": "yes_no", "instructions": "Present now?"},
                    "earlier": {
                        "type": "yes_no",
                        "instructions": "Seen earlier?",
                        "uses_memory": True,
                    },
                }
            }
        )
    )
    mem = AnswerLogMemory(max_entries=2)
    initial_ctx = mem.format_context()
    assert initial_ctx is not None and "NONE" in initial_ctx

    for i in range(3):
        ans = {
            "present": YesNoAnswer(
                value=(i < 2),
                probability=0.95,
                probabilities={"yes": 0.95 if i < 2 else 0.05, "no": 0.05 if i < 2 else 0.95},
                confidence=0.9,
            ),
            "earlier": YesNoAnswer(
                value=(i > 0),
                probability=0.9,
                probabilities={"yes": 0.9, "no": 0.1},
                confidence=0.8,
            ),
        }
        mem.record(i, float(i), ans, qset)

    assert len(mem) == 2
    ctx = mem.format_context()
    assert ctx is not None
    assert "frame 0" not in ctx
    assert "frame 1" in ctx and "frame 2" in ctx
    assert "earlier=" not in ctx


class MemoryAwareFakeEvaluator:
    def __init__(self) -> None:
        self.contexts: list[str | None] = []

    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome:
        self.contexts.append(context_text)
        seen_earlier = bool(context_text and "present=yes" in context_text and "Past frames before now (oldest" in context_text)
        answers = {}
        for qid, q in question_set.questions.items():
            val = seen_earlier if q.uses_memory else (len(self.contexts) <= 2)
            answers[qid] = YesNoAnswer(
                value=val,
                probability=0.95,
                probabilities={"yes": 0.95 if val else 0.05, "no": 0.05 if val else 0.95},
                confidence=0.9,
            )
        return EvalOutcome(answers=answers, latency_ms=5.0, prefill_ms=3.0, branches_ms=2.0)


async def test_evalset_passes_rolling_memory_across_moments(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _make_test_video(video)
    manifest = {
        "version": "1",
        "clips": [
            {
                "id": "mem-synth",
                "path": "clip.mp4",
                "source_url": "local://synthetic",
                "licence": "CC0-1.0",
                "memory_window": 4,
                "questions": {
                    "present": {"type": "yes_no", "instructions": "Present now?"},
                    "seen_earlier": {
                        "type": "yes_no",
                        "instructions": "Seen earlier?",
                        "uses_memory": True,
                    },
                },
                "moments": [
                    {"ts_s": 0.2, "expected": {"present": True, "seen_earlier": False}},
                    {"ts_s": 0.8, "expected": {"present": False, "seen_earlier": True}},
                ],
            }
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    fake = MemoryAwareFakeEvaluator()
    report = await evaluate_manifest(mpath, fake)
    assert report["verdict"] == "OK"
    assert report["overall"] == {"correct": 4, "total": 4, "accuracy": 1.0}
    assert fake.contexts[0] is None  # current-frame pass gets no memory pollution
    assert fake.contexts[1] is not None and "NONE" in fake.contexts[1]
    assert fake.contexts[2] is None
    assert fake.contexts[3] is not None and "present=yes" in fake.contexts[3]
