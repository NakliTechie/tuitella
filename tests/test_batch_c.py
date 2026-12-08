"""Offline Batch C verification: location_text and bbox schemas, IoU, and evalset."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tuitella.engine import EvalOutcome
from tuitella.evalset import answer_matches, evaluate_manifest
from tuitella.questions import (
    BBoxAnswer,
    LocationTextAnswer,
    QuestionSet,
    bbox_iou,
    load_questions,
    normalize_bbox,
)
from tuitella.sources import require_ffmpeg


def _make_test_video(path: Path, duration_s: float = 1.0, fps: int = 4) -> None:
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


def test_normalize_bbox_and_iou():
    assert normalize_bbox(100, 200, 500, 600) == [0.1, 0.2, 0.5, 0.6]
    assert normalize_bbox(0.1, 0.2, 0.5, 0.6) == [0.1, 0.2, 0.5, 0.6]
    assert normalize_bbox(500, 600, 100, 200) == [0.1, 0.2, 0.5, 0.6]
    assert normalize_bbox(0, 0, 0, 0) is None
    assert bbox_iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]) == 1.0
    assert bbox_iou([0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]) == 0.0


def test_location_and_bbox_matching():
    qset = load_questions(
        json.dumps(
            {
                "questions": {
                    "where": {"type": "location_text", "instructions": "Where is it?"},
                    "box": {"type": "bbox", "instructions": "Locate it."},
                }
            }
        )
    )
    assert qset.questions["where"].type == "location_text"
    assert qset.questions["box"].type == "bbox"

    assert answer_matches(["left", "center"], LocationTextAnswer(value="On the left side"))
    assert not answer_matches(["right"], LocationTextAnswer(value="On the left side"))
    assert answer_matches(
        {"bbox": [0.1, 0.1, 0.5, 0.5], "min_iou": 0.5},
        BBoxAnswer(found=True, bbox=[0.1, 0.1, 0.5, 0.5]),
    )
    assert answer_matches({"found": False}, BBoxAnswer(found=False, bbox=None))
    assert not answer_matches({"found": False}, BBoxAnswer(found=True, bbox=[0.1, 0.1, 0.2, 0.2]))


class FakeLocationEvaluator:
    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome:
        answers = {}
        for qid, q in question_set.questions.items():
            if q.type == "location_text":
                answers[qid] = LocationTextAnswer(value="bottom right corner")
            else:
                answers[qid] = BBoxAnswer(found=True, bbox=[0.5, 0.5, 0.9, 0.9])
        return EvalOutcome(answers=answers, latency_ms=10.0, prefill_ms=0.0, branches_ms=0.0)


async def test_evalset_location_and_bbox(tmp_path: Path):
    video = tmp_path / "clip.mp4"
    _make_test_video(video)
    manifest = {
        "version": "1",
        "clips": [
            {
                "id": "loc-synth",
                "path": "clip.mp4",
                "source_url": "local://synthetic",
                "licence": "CC0-1.0",
                "questions": {
                    "where": {"type": "location_text", "instructions": "Where?"},
                    "box": {"type": "bbox", "instructions": "Box?"},
                },
                "moments": [
                    {
                        "ts_s": 0.2,
                        "expected": {
                            "where": ["right"],
                            "box": {"bbox": [0.5, 0.5, 0.9, 0.9], "min_iou": 0.5},
                        },
                    }
                ],
            }
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    report = await evaluate_manifest(mpath, FakeLocationEvaluator())
    assert report["verdict"] == "OK"
    assert report["by_type"]["location_text"] == {"correct": 1, "total": 1, "accuracy": 1.0}
    assert report["by_type"]["bbox"] == {"correct": 1, "total": 1, "accuracy": 1.0}
