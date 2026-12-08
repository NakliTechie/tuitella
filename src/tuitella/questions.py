"""Typed standing questions (yes_no, choice, count) and translation to/from llamajev."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Annotated, Literal

from llamajev.models import (
    ChoiceAnswer as JevChoiceAnswer,
)
from llamajev.models import (
    ChoiceQuestion as JevChoiceQuestion,
)
from llamajev.models import (
    NoulAnswer as JevNoulAnswer,
)
from llamajev.models import (
    NoulCriteria as JevNoulCriteria,
)
from llamajev.models import (
    NoulQuestion as JevNoulQuestion,
)
from llamajev.models import (
    ScoreAnswer as JevScoreAnswer,
)
from llamajev.models import (
    ScoreQuestion as JevScoreQuestion,
)
from llamajev.models import (
    SystemOneRequest,
    SystemOneResponse,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import TuitellaError

DEFAULT_MAX_COUNT = 4
MAX_COUNT_LIMIT = 63  # 0..63 = 64 single-token labels in llamajev


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class YesNoQuestion(StrictModel):
    type: Literal["yes_no"]
    instructions: str = Field(min_length=1)
    yes_label: str = Field(default="Yes", min_length=1)
    no_label: str = Field(default="No", min_length=1)
    uses_memory: bool = False


class ChoiceQuestion(StrictModel):
    type: Literal["choice"]
    instructions: str = Field(min_length=1)
    options: dict[str, str | None] = Field(min_length=2, max_length=64)
    uses_memory: bool = False


class CountQuestion(StrictModel):
    type: Literal["count"]
    instructions: str = Field(min_length=1)
    max_count: int = Field(default=DEFAULT_MAX_COUNT, ge=1, le=MAX_COUNT_LIMIT)
    uses_memory: bool = False

    def bucket_labels(self) -> list[str]:
        return [str(i) for i in range(self.max_count)] + [f"{self.max_count}+"]

    def rubric_descriptions(self) -> list[str]:
        items = ["0 (none)"]
        for i in range(1, self.max_count):
            items.append(str(i))
        items.append(f"{self.max_count} or more")
        return items


Question = Annotated[YesNoQuestion | ChoiceQuestion | CountQuestion, Field(discriminator="type")]


class QuestionSet(StrictModel):
    questions: dict[str, Question] = Field(min_length=1, max_length=64)


class YesNoAnswer(StrictModel):
    type: Literal["yes_no"] = "yes_no"
    value: bool
    probability: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


class ChoiceAnswer(StrictModel):
    type: Literal["choice"] = "choice"
    value: str
    probability: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


class CountAnswer(StrictModel):
    type: Literal["count"] = "count"
    value: int = Field(ge=0)
    at_least: bool
    label: str
    expected: float = Field(ge=0.0)
    probability: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)


TypedAnswer = YesNoAnswer | ChoiceAnswer | CountAnswer


def load_questions(source: str | Path) -> QuestionSet:
    """Load and validate standing questions from a JSON file path or raw JSON object string."""
    raw_text: str
    if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("{")):
        path = Path(source)
        if not path.is_file():
            raise TuitellaError(
                "INVALID_ARGS",
                f"Questions file not found: {path}",
                f"Create a valid questions JSON file or check the path: {path}",
            )
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise TuitellaError(
                "INVALID_ARGS",
                f"Could not read questions file {path}: {exc}",
                f"Check permissions on {path}",
            ) from exc
    else:
        raw_text = source

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise TuitellaError(
            "INVALID_ARGS",
            f"Questions input is not valid JSON: {exc.msg} (line {exc.lineno})",
            "Fix the JSON syntax and re-run `tuitella validate --questions <path>`.",
        ) from exc

    try:
        return QuestionSet.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first["loc"])
        raise TuitellaError(
            "INVALID_ARGS",
            f"Invalid question definition at {loc}: {first['msg']}",
            "Run `tuitella validate --questions <path> --json` after fixing the schema.",
        ) from exc


def to_jev_request(
    question_set: QuestionSet,
    jpeg_bytes: bytes,
    *,
    model: str = "jev-latest",
    context_text: str | None = None,
) -> SystemOneRequest:
    """Compile a frame + standing questions into a llamajev SystemOneRequest."""
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    parts: list[dict[str, object]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
    ]
    if context_text:
        parts.append({"type": "text", "text": context_text})

    jev_questions: dict[str, JevNoulQuestion | JevChoiceQuestion | JevScoreQuestion] = {}
    for qid, q in question_set.questions.items():
        if isinstance(q, YesNoQuestion):
            jev_questions[qid] = JevNoulQuestion(
                type="noul",
                instructions=q.instructions,
                criteria=JevNoulCriteria(true=q.yes_label, false=q.no_label),
            )
        elif isinstance(q, ChoiceQuestion):
            jev_questions[qid] = JevChoiceQuestion(
                type="choice",
                instructions=q.instructions,
                criteria=dict(q.options),
            )
        else:
            jev_questions[qid] = JevScoreQuestion(
                type="score",
                instructions=q.instructions,
                criteria=q.rubric_descriptions(),
            )

    return SystemOneRequest(
        model=model,
        state=[{"role": "user", "content": parts}],
        questions=jev_questions,
    )


def from_jev_response(
    question_set: QuestionSet,
    response: SystemOneResponse,
) -> dict[str, TypedAnswer]:
    """Decode llamajev answers back into tuitella's typed answer objects."""
    decoded: dict[str, TypedAnswer] = {}
    for qid, q in question_set.questions.items():
        raw = response.answers.get(qid)
        if raw is None:
            raise TuitellaError(
                "EVALUATION_FAILED",
                f"Backend omitted answer for question {qid!r}",
                "Inspect backend logs and verify `llamajev` compatibility.",
            )
        if isinstance(q, YesNoQuestion):
            if not isinstance(raw, JevNoulAnswer):
                raise TuitellaError(
                    "EVALUATION_FAILED",
                    f"Expected noul answer for {qid!r}, got {type(raw).__name__}",
                    "Check question type alignment with llamajev.",
                )
            p_yes = float(raw.noul)
            p_no = max(0.0, min(1.0, 1.0 - p_yes))
            val = p_yes >= 0.5
            decoded[qid] = YesNoAnswer(
                value=val,
                probability=p_yes if val else p_no,
                probabilities={"yes": round(p_yes, 6), "no": round(p_no, 6)},
                confidence=round(abs(2.0 * p_yes - 1.0), 6),
            )
        elif isinstance(q, ChoiceQuestion):
            if not isinstance(raw, JevChoiceAnswer):
                raise TuitellaError(
                    "EVALUATION_FAILED",
                    f"Expected choice answer for {qid!r}, got {type(raw).__name__}",
                    "Check question type alignment with llamajev.",
                )
            probs = {k: round(float(v), 6) for k, v in raw.probabilities.items()}
            decoded[qid] = ChoiceAnswer(
                value=raw.choice,
                probability=probs.get(raw.choice, 0.0),
                probabilities=probs,
                confidence=round(float(raw.confidence), 6),
            )
        else:
            if not isinstance(raw, JevScoreAnswer):
                raise TuitellaError(
                    "EVALUATION_FAILED",
                    f"Expected score answer for {qid!r}, got {type(raw).__name__}",
                    "Check question type alignment with llamajev.",
                )
            buckets = q.bucket_labels()
            mapped_probs: dict[str, float] = {}
            for idx, label in enumerate(buckets):
                mapped_probs[label] = round(float(raw.probabilities.get(str(idx), 0.0)), 6)
            best_idx = max(range(len(buckets)), key=lambda i: mapped_probs[buckets[i]])
            best_label = buckets[best_idx]
            decoded[qid] = CountAnswer(
                value=best_idx,
                at_least=(best_idx == q.max_count),
                label=best_label,
                expected=round(float(raw.score), 6),
                probability=mapped_probs[best_label],
                probabilities=mapped_probs,
                confidence=round(float(raw.confidence), 6),
            )
    return decoded
