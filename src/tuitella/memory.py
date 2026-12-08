"""Rolling text-log memory of past typed frame answers (Batch B)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .questions import (
    BBoxAnswer,
    ChoiceAnswer,
    CountAnswer,
    LocationTextAnswer,
    QuestionSet,
    TypedAnswer,
    YesNoAnswer,
)


@dataclass(frozen=True)
class MemoryEntry:
    frame_index: int
    ts_s: float
    summary_line: str


def _format_answer(ans: TypedAnswer) -> str:
    if isinstance(ans, YesNoAnswer):
        return f"{'yes' if ans.value else 'no'} ({ans.probability:.2f})"
    if isinstance(ans, ChoiceAnswer):
        return f"{ans.value} ({ans.probability:.2f})"
    if isinstance(ans, CountAnswer):
        return f"{ans.label} ({ans.probability:.2f})"
    if isinstance(ans, LocationTextAnswer):
        return f"{ans.value!r}"
    if isinstance(ans, BBoxAnswer):
        return f"bbox={ans.bbox}" if ans.found else "bbox=none"
    return str(ans)


class AnswerLogMemory:
    """Bounded FIFO ring buffer of past per-frame factual observations."""

    def __init__(self, max_entries: int = 16):
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        self.max_entries = max_entries
        self._entries: deque[MemoryEntry] = deque(maxlen=max(0, max_entries))

    def __len__(self) -> int:
        return len(self._entries)

    def format_entry(
        self,
        frame_index: int,
        ts_s: float,
        answers: dict[str, TypedAnswer],
        question_set: QuestionSet,
    ) -> str | None:
        parts: list[str] = []
        for qid, q in question_set.questions.items():
            if q.uses_memory:
                continue
            ans = answers.get(qid)
            if ans is not None:
                parts.append(f"{qid}={_format_answer(ans)}")
        if not parts:
            return None
        return f"- t={ts_s:.2f}s (frame {frame_index}): " + ", ".join(parts)

    def record(
        self,
        frame_index: int,
        ts_s: float,
        answers: dict[str, TypedAnswer],
        question_set: QuestionSet,
    ) -> None:
        """Append factual (non-memory) observations from one evaluated frame."""
        if self.max_entries == 0:
            return
        line = self.format_entry(frame_index, ts_s, answers, question_set)
        if line is None:
            return
        self._entries.append(MemoryEntry(frame_index=frame_index, ts_s=ts_s, summary_line=line))

    def format_context(self, current_line: str | None = None) -> str | None:
        """Render prior observations (and optional current-frame summary) for memory questions."""
        if self.max_entries == 0:
            return None
        lines: list[str] = []
        if not self._entries:
            lines.append("Past frames before now: NONE (this is the very first frame of the video).")
        else:
            lines.append("Past frames before now (oldest to newest):")
            lines.extend(entry.summary_line for entry in self._entries)
        if current_line:
            lines.append("Current frame right now:")
            lines.append(current_line)
        return "\n".join(lines)

    def clear(self) -> None:
        self._entries.clear()
