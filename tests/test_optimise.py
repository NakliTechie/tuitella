"""Offline Optimise verification: motion gate frame reuse and signature diff."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

from PIL import Image

from tuitella.engine import EvalOutcome
from tuitella.motion import frame_signature, signature_diff
from tuitella.questions import QuestionSet, YesNoAnswer, load_questions
from tuitella.sources import require_ffmpeg
from tuitella.stream import run_stream


def _solid_jpeg(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), rgb).save(buf, format="JPEG")
    return buf.getvalue()


def test_motion_signature_diff():
    s_dark = frame_signature(_solid_jpeg((10, 10, 10)))
    s_dark2 = frame_signature(_solid_jpeg((10, 10, 10)))
    s_bright = frame_signature(_solid_jpeg((240, 240, 240)))
    assert signature_diff(s_dark, s_dark2) == 0.0
    assert signature_diff(s_dark, s_bright) > 0.8


class CountingEvaluator:
    def __init__(self) -> None:
        self.calls = 0

    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome:
        self.calls += 1
        answers = {
            qid: YesNoAnswer(
                value=True,
                probability=0.95,
                probabilities={"yes": 0.95, "no": 0.05},
                confidence=0.9,
            )
            for qid in question_set.questions
        }
        return EvalOutcome(answers=answers, latency_ms=10.0, prefill_ms=5.0, branches_ms=5.0)


def _make_static_video(video: Path) -> None:
    ffmpeg = require_ffmpeg()
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel", "error",
            "-y",
            "-f", "lavfi",
            "-i", "color=c=gray:s=160x120:d=1.5:r=4",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(video),
        ],
        check=True,
    )


async def test_motion_gate_reuses_static_frames(tmp_path: Path):
    video = tmp_path / "static.mp4"
    _make_static_video(video)
    qset = load_questions(
        json.dumps({"questions": {"p": {"type": "yes_no", "instructions": "Present?"}}})
    )
    ev = CountingEvaluator()
    out = io.StringIO()
    summary = await run_stream(
        evaluator=ev,
        question_set=qset,
        source_kind="file",
        source=str(video),
        fps=2.0,
        max_frames=3,
        pace="asap",
        motion_threshold=0.05,
        out=out,
        state_root=tmp_path,
    )
    assert summary.frames_evaluated == 3
    assert summary.frames_reused == 2
    assert ev.calls == 1
    events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    answers = [e for e in events if e["event_type"] == "answer"]
    assert "reused_from_frame" not in answers[0]
    assert answers[1]["reused_from_frame"] == 0
    assert answers[2]["reused_from_frame"] == 0
