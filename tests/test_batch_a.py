"""Offline Batch A verification: questions, drop policy, stream format, evalset, manifest parity."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
from pathlib import Path

import pytest
from llamajev.models import (
    ChoiceAnswer as JevChoiceAnswer,
)
from llamajev.models import (
    NoulAnswer as JevNoulAnswer,
)
from llamajev.models import (
    ScoreAnswer as JevScoreAnswer,
)
from llamajev.models import (
    SystemOneResponse,
    Usage,
)
from PIL import Image

from tuitella.commands import build_command_bus
from tuitella.engine import EvalOutcome
from tuitella.errors import TuitellaError
from tuitella.evalset import evaluate_manifest
from tuitella.questions import (
    ChoiceAnswer,
    CountAnswer,
    QuestionSet,
    YesNoAnswer,
    from_jev_response,
    load_questions,
    to_jev_request,
)
from tuitella.sources import (
    Frame,
    LatestFrameMailbox,
    extract_jpegs_from_buffer,
    require_ffmpeg,
)
from tuitella.stream import read_last_run, run_stream


def _make_jpeg(color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_test_video(path: Path, duration_s: float = 2.0, fps: int = 5) -> None:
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


class FakeEvaluator:
    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s
        self.calls = 0

    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        self.calls += 1
        answers = {}
        for qid, q in question_set.questions.items():
            if q.type == "yes_no":
                answers[qid] = YesNoAnswer(
                    value=True,
                    probability=0.92,
                    probabilities={"yes": 0.92, "no": 0.08},
                    confidence=0.84,
                )
            elif q.type == "choice":
                first = next(iter(q.options))
                probs = {k: (0.85 if k == first else 0.15 / (len(q.options) - 1)) for k in q.options}
                answers[qid] = ChoiceAnswer(
                    value=first,
                    probability=0.85,
                    probabilities=probs,
                    confidence=0.7,
                )
            else:
                buckets = q.bucket_labels()
                probs = {b: (0.8 if b == "1" else 0.2 / (len(buckets) - 1)) for b in buckets}
                answers[qid] = CountAnswer(
                    value=1,
                    at_least=False,
                    label="1",
                    expected=1.1,
                    probability=0.8,
                    probabilities=probs,
                    confidence=0.65,
                )
        return EvalOutcome(answers=answers, latency_ms=12.5, prefill_ms=8.0, branches_ms=4.5)


def test_questions_roundtrip_with_llamajev():
    raw = json.dumps(
        {
            "questions": {
                "animal_present": {"type": "yes_no", "instructions": "Is there an animal?"},
                "lighting": {
                    "type": "choice",
                    "instructions": "Lighting?",
                    "options": {"day": "Daylight", "night": "Dark"},
                },
                "animal_count": {
                    "type": "count",
                    "instructions": "How many animals?",
                    "max_count": 4,
                },
            }
        }
    )
    qset = load_questions(raw)
    req = to_jev_request(qset, _make_jpeg())
    assert req.questions["animal_present"].type == "noul"
    assert req.questions["lighting"].type == "choice"
    assert req.questions["animal_count"].type == "score"
    assert len(req.questions["animal_count"].criteria) == 5

    jev_resp = SystemOneResponse(
        model="jev-latest",
        answers={
            "animal_present": JevNoulAnswer(noul=0.9),
            "lighting": JevChoiceAnswer(
                choice="day", probabilities={"day": 0.85, "night": 0.15}, confidence=0.6
            ),
            "animal_count": JevScoreAnswer(
                score=3.8,
                legend={"0": "0 (none)", "1": "1", "2": "2", "3": "3", "4": "4 or more"},
                probabilities={"0": 0.01, "1": 0.02, "2": 0.05, "3": 0.12, "4": 0.80},
                confidence=0.72,
            ),
        },
        usage=Usage(input_tokens=100, output_tokens=4),
    )
    decoded = from_jev_response(qset, jev_resp)
    assert decoded["animal_present"].value is True
    assert decoded["lighting"].value == "day"
    count_ans = decoded["animal_count"]
    assert isinstance(count_ans, CountAnswer)
    assert count_ans.value == 4
    assert count_ans.at_least is True
    assert count_ans.label == "4+"


def test_invalid_questions_raise_structured_error():
    with pytest.raises(TuitellaError) as exc_info:
        load_questions('{"questions": {"bad": {"type": "count", "instructions": "?", "max_count": 0}}}')
    assert exc_info.value.code == "INVALID_ARGS"
    assert exc_info.value.remedy


def test_extract_jpegs_handles_fragmented_chunks():
    j1 = _make_jpeg((10, 20, 30))
    j2 = _make_jpeg((40, 50, 60))
    stream = b"junk" + j1 + j2[:10]
    buf = bytearray(stream)
    out1 = extract_jpegs_from_buffer(buf)
    assert out1 == [j1]
    buf.extend(j2[10:])
    out2 = extract_jpegs_from_buffer(buf)
    assert out2 == [j2]
    assert len(buf) == 0


async def test_mailbox_realtime_drops_stale_frames():
    mb = LatestFrameMailbox(pace="realtime")
    for idx in range(4):
        await mb.put(Frame(index=idx, ts_s=float(idx), captured_at_ms=1000 + idx * 100, jpeg_bytes=b"x"))
    await mb.close()

    frame, drop = await mb.get()
    assert frame is not None and frame.index == 3
    assert drop is not None
    assert drop.dropped_count == 3
    assert drop.first_dropped_index == 0
    assert drop.last_dropped_index == 2
    assert mb.frames_dropped == 3


async def test_run_stream_writes_jsonl_and_last_run(tmp_path: Path):
    video = tmp_path / "sample.mp4"
    _make_test_video(video, duration_s=1.5, fps=4)
    qset = load_questions(
        json.dumps(
            {
                "questions": {
                    "present": {"type": "yes_no", "instructions": "Is something visible?"},
                    "n": {"type": "count", "instructions": "How many?", "max_count": 4},
                }
            }
        )
    )
    out = io.StringIO()
    summary = await run_stream(
        evaluator=FakeEvaluator(),
        question_set=qset,
        source_kind="file",
        source=str(video),
        fps=2.0,
        max_frames=3,
        pace="asap",
        out=out,
        state_root=tmp_path,
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    answers = [e for e in lines if e["event_type"] == "answer"]
    summaries = [e for e in lines if e["event_type"] == "summary"]
    assert summary.verdict == "OK"
    assert summary.frames_evaluated == 3
    assert summary.frames_dropped == 0
    assert len(answers) == 6  # 3 frames * 2 questions
    assert len(summaries) == 1
    assert all("frame_ts_s" in e and "age_ms" in e for e in answers)

    last_run = read_last_run(tmp_path)
    assert last_run is not None
    assert last_run["frames_evaluated"] == 3


async def test_evalset_scores_and_fails_closed(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _make_test_video(video, duration_s=1.0, fps=4)
    manifest = {
        "version": "1",
        "clips": [
            {
                "id": "synth-1",
                "path": "clip.mp4",
                "source_url": "local://synthetic",
                "licence": "CC0-1.0",
                "questions": {
                    "present": {"type": "yes_no", "instructions": "Visible?"},
                    "n": {"type": "count", "instructions": "Count?", "max_count": 4},
                },
                "moments": [
                    {"ts_s": 0.2, "expected": {"present": True, "n": 1}},
                    {"ts_s": 0.6, "expected": {"present": False, "n": 1}},
                ],
            }
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    report = await evaluate_manifest(mpath, FakeEvaluator())
    assert report["verdict"] == "OK"
    assert report["frames_evaluated"] == 2
    assert report["by_type"]["yes_no"] == {"correct": 1, "total": 2, "accuracy": 0.5}
    assert report["by_type"]["count"] == {"correct": 2, "total": 2, "accuracy": 1.0}
    assert len(report["mismatches"]) == 1

    # Fail closed when a clip is missing
    video.unlink()
    missing_report = await evaluate_manifest(mpath, FakeEvaluator())
    assert missing_report["verdict"] == "INDETERMINATE"
    assert len(missing_report["errors"]) == 1


def test_manifest_command_bus_parity():
    bus = build_command_bus()
    assert bus.registered_names() == bus.callable_manifest_names()
    manifest = bus.manifest_dict()
    names = {t["name"] for t in manifest["tools"]}
    assert "paid_gpu_provision" in names
    person_only = [t for t in manifest["tools"] if t["person_only"]]
    assert len(person_only) >= 1
