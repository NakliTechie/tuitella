"""External fail-closed evaluator for labelled public clip manifests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .engine import FrameEvaluator
from .errors import TuitellaError
from .memory import AnswerLogMemory
from .questions import (
    BBoxAnswer,
    ChoiceAnswer,
    CountAnswer,
    LocationTextAnswer,
    Question,
    QuestionSet,
    TypedAnswer,
    YesNoAnswer,
    bbox_iou,
)
from .sources import extract_frame_at_ts
from .stream import evaluate_with_memory


class EvalMoment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ts_s: float = Field(ge=0.0)
    expected: dict[str, Any] = Field(min_length=1)


class EvalClip(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    licence: str = Field(min_length=1)
    attribution: str = Field(default="")
    questions: dict[str, Question] = Field(min_length=1)
    moments: list[EvalMoment] = Field(min_length=1)
    memory_window: int = Field(default=0, ge=0)


class EvalManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(default="1")
    clips: list[EvalClip] = Field(min_length=1)


def load_eval_manifest(path: Path) -> EvalManifest:
    if not path.is_file():
        raise TuitellaError(
            "SOURCE_UNAVAILABLE",
            f"Eval manifest not found: {path}",
            "Pass `--manifest <path>` pointing to a valid eval manifest JSON.",
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return EvalManifest.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise TuitellaError(
            "INVALID_ARGS",
            f"Invalid eval manifest {path}: {exc}",
            f"Fix {path} to match EvalManifest schema.",
        ) from exc


def answer_matches(expected: Any, actual: TypedAnswer) -> bool:
    if isinstance(actual, YesNoAnswer):
        return bool(expected) is actual.value
    if isinstance(actual, ChoiceAnswer):
        return str(expected) == actual.value
    if isinstance(actual, CountAnswer):
        if isinstance(expected, str):
            return expected == actual.label
        return int(expected) == actual.value
    if isinstance(actual, LocationTextAnswer):
        text = actual.value.lower()
        if isinstance(expected, list):
            return any(str(kw).lower() in text for kw in expected)
        return str(expected).lower() in text
    if isinstance(actual, BBoxAnswer):
        if expected is None or (isinstance(expected, dict) and expected.get("found") is False):
            return not actual.found
        if not actual.found or actual.bbox is None:
            return False
        if isinstance(expected, dict):
            box = [float(v) for v in expected["bbox"]]
            min_iou = float(expected.get("min_iou", 0.15))
        else:
            box = [float(v) for v in expected]
            min_iou = 0.15
        return bbox_iou(box, actual.bbox) >= min_iou
    return False


async def evaluate_manifest(
    manifest_path: Path,
    evaluator: FrameEvaluator,
    *,
    max_size: int = 448,
    memory_window: int = 0,
) -> dict[str, Any]:
    """Run all labelled moments and return a bounded accuracy + observed FPS report.

    Fail closed: missing clips or failed frames produce verdict INDETERMINATE.
    """
    manifest = load_eval_manifest(manifest_path)
    base_dir = manifest_path.parent

    by_type: dict[str, dict[str, int]] = {
        "yes_no": {"correct": 0, "total": 0},
        "choice": {"correct": 0, "total": 0},
        "count": {"correct": 0, "total": 0},
        "location_text": {"correct": 0, "total": 0},
        "bbox": {"correct": 0, "total": 0},
    }
    mismatches: list[dict[str, object]] = []
    frames_evaluated = 0
    total_eval_s = 0.0
    errors: list[dict[str, object]] = []

    for clip in manifest.clips:
        clip_path = (base_dir / clip.path).resolve()
        if not clip_path.is_file():
            errors.append({"clip_id": clip.id, "error": f"missing clip file: {clip_path}"})
            continue
        qset = QuestionSet(questions=clip.questions)
        effective_window = memory_window if memory_window > 0 else clip.memory_window
        memory = AnswerLogMemory(max_entries=effective_window) if effective_window > 0 else None
        for idx, moment in enumerate(clip.moments):
            try:
                jpeg = extract_frame_at_ts(clip_path, moment.ts_s, max_size=max_size)
                t0 = time.perf_counter()
                answers, _ = await evaluate_with_memory(
                    evaluator,
                    jpeg,
                    qset,
                    frame_index=idx,
                    ts_s=moment.ts_s,
                    memory=memory,
                )
                total_eval_s += time.perf_counter() - t0
                frames_evaluated += 1
            except TuitellaError as exc:
                errors.append(
                    {
                        "clip_id": clip.id,
                        "ts_s": moment.ts_s,
                        "code": exc.code,
                        "error": exc.message,
                    }
                )
                continue

            for qid, expected_val in moment.expected.items():
                q = clip.questions.get(qid)
                if q is None:
                    errors.append(
                        {"clip_id": clip.id, "ts_s": moment.ts_s, "error": f"unknown question {qid!r}"}
                    )
                    continue
                actual = answers[qid]
                bucket = by_type[q.type]
                bucket["total"] += 1
                if answer_matches(expected_val, actual):
                    bucket["correct"] += 1
                else:
                    if isinstance(actual, CountAnswer):
                        actual_val: object = actual.label
                    elif isinstance(actual, BBoxAnswer):
                        actual_val = actual.bbox if actual.found else None
                    else:
                        actual_val = actual.value
                    mismatches.append(
                        {
                            "clip_id": clip.id,
                            "ts_s": moment.ts_s,
                            "question_id": qid,
                            "question_type": q.type,
                            "expected": expected_val,
                            "actual": actual_val,
                            "probability": actual.probability,
                        }
                    )

    accuracy_by_type: dict[str, dict[str, object]] = {}
    total_correct = 0
    total_questions = 0
    for qtype, counts in by_type.items():
        c, t = counts["correct"], counts["total"]
        total_correct += c
        total_questions += t
        accuracy_by_type[qtype] = {
            "correct": c,
            "total": t,
            "accuracy": round(c / t, 4) if t > 0 else None,
        }

    observed_fps = round(frames_evaluated / total_eval_s, 3) if total_eval_s > 0 else 0.0
    verdict = "INDETERMINATE" if (errors or frames_evaluated == 0) else "OK"

    return {
        "verdict": verdict,
        "manifest": str(manifest_path),
        "clips_count": len(manifest.clips),
        "frames_evaluated": frames_evaluated,
        "observed_fps": observed_fps,
        "observed_note": "observed, not a benchmark",
        "overall": {
            "correct": total_correct,
            "total": total_questions,
            "accuracy": round(total_correct / total_questions, 4) if total_questions > 0 else None,
        },
        "by_type": accuracy_by_type,
        "mismatches": mismatches,
        "errors": errors,
    }
