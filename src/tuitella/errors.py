"""Closed vocabularies for verdicts, error codes, exit codes, and actionable remedies (§0)."""

from typing import Literal

Verdict = Literal["OK", "DEGRADED", "BLOCKED", "FAILED", "INDETERMINATE"]

ErrorCode = Literal[
    "INVALID_ARGS",
    "SOURCE_UNAVAILABLE",
    "BACKEND_UNREACHABLE",
    "VISION_UNSUPPORTED",
    "EVALUATION_FAILED",
    "BUDGET_EXCEEDED",
]

EXIT_CODES: dict[ErrorCode, int] = {
    "INVALID_ARGS": 2,
    "SOURCE_UNAVAILABLE": 3,
    "BACKEND_UNREACHABLE": 4,
    "VISION_UNSUPPORTED": 5,
    "EVALUATION_FAILED": 6,
    "BUDGET_EXCEEDED": 7,
}


class TuitellaError(Exception):
    """Structured failure carrying a closed error code and an exact next-step remedy."""

    def __init__(self, code: ErrorCode, message: str, remedy: str):
        super().__init__(message)
        self.code: ErrorCode = code
        self.message = message
        self.remedy = remedy
        self.exit_code = EXIT_CODES[code]

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": "FAILED" if self.code == "EVALUATION_FAILED" else "BLOCKED",
            "error": {
                "code": self.code,
                "message": self.message,
                "remedy": self.remedy,
            },
            "exit_code": self.exit_code,
        }
