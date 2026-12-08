"""Declarative tool manifest and CommandBus (Build Doctrine: two doors, one core)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

MANIFEST_VERSION = "1.0"

CommandHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    mutates: bool = False
    person_only: bool = False
    person_only_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "mutates": self.mutates,
            "person_only": self.person_only,
        }
        if self.person_only_reason:
            out["person_only_reason"] = self.person_only_reason
        return out


TOOL_MANIFEST: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="status",
        description="Single perception act: inspect ffmpeg, llama-server, backend vision readiness, and last run state.",
        input_schema={
            "type": "object",
            "properties": {
                "connect": {"type": ["string", "null"], "description": "Optional llama-server URL to probe."},
            },
            "additionalProperties": False,
        },
        mutates=False,
    ),
    ToolSpec(
        name="sources",
        description="List local webcam capture devices and optionally verify a video file path.",
        input_schema={
            "type": "object",
            "properties": {
                "video": {"type": ["string", "null"], "description": "Optional video file path to verify."},
            },
            "additionalProperties": False,
        },
        mutates=False,
    ),
    ToolSpec(
        name="validate",
        description="Validate a standing questions JSON file against the tuitella schema.",
        input_schema={
            "type": "object",
            "properties": {
                "questions": {"type": "string", "description": "Path to questions JSON file or raw JSON string."},
            },
            "required": ["questions"],
            "additionalProperties": False,
        },
        mutates=False,
    ),
    ToolSpec(
        name="run",
        description="Stream typed answers with probabilities as JSONL over a video file or webcam.",
        input_schema={
            "type": "object",
            "properties": {
                "video": {"type": ["string", "null"], "description": "Video file path."},
                "webcam": {"type": ["string", "null"], "description": "Webcam device id (e.g. '0')."},
                "questions": {"type": "string", "description": "Questions JSON file path or raw JSON."},
                "fps": {"type": "number", "minimum": 0.05, "default": 1.0},
                "max_size": {"type": "integer", "minimum": 64, "default": 448},
                "realtime": {"type": "boolean", "default": False},
                "max_frames": {"type": ["integer", "null"], "minimum": 1},
                "duration": {"type": ["number", "null"], "minimum": 0.1},
                "memory_window": {"type": "integer", "minimum": 0, "default": 0},
                "motion_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0},
                "out": {"type": ["string", "null"], "description": "Optional output JSONL file path."},
                "connect": {"type": ["string", "null"], "description": "Running llama-server URL."},
                "model": {"type": ["string", "null"], "description": "GGUF model path to launch."},
                "mmproj": {"type": ["string", "null"], "description": "Multimodal projector GGUF path."},
                "llama_server": {"type": "string", "default": "llama-server"},
                "backend_port": {"type": "integer", "default": 8091},
                "slots": {"type": "integer", "default": 4},
            },
            "required": ["questions"],
            "additionalProperties": False,
        },
        mutates=True,
    ),
    ToolSpec(
        name="eval",
        description="Run the fail-closed external evaluator against a labelled clip manifest.",
        input_schema={
            "type": "object",
            "properties": {
                "manifest": {"type": "string", "description": "Path to eval manifest JSON."},
                "max_size": {"type": "integer", "minimum": 64, "default": 448},
                "memory_window": {"type": "integer", "minimum": 0, "default": 0},
                "connect": {"type": ["string", "null"]},
                "model": {"type": ["string", "null"]},
                "mmproj": {"type": ["string", "null"]},
                "llama_server": {"type": "string", "default": "llama-server"},
                "backend_port": {"type": "integer", "default": 8091},
                "slots": {"type": "integer", "default": 4},
            },
            "required": ["manifest"],
            "additionalProperties": False,
        },
        mutates=False,
    ),
    ToolSpec(
        name="manifest",
        description="Emit the full declarative tool manifest as JSON.",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        mutates=False,
    ),
    ToolSpec(
        name="paid_gpu_provision",
        description="Provision or start a billable remote GPU instance.",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        mutates=True,
        person_only=True,
        person_only_reason="Creating paid cloud spend requires explicit owner confirmation.",
    ),
)


class CommandBus:
    """Single dispatch surface shared by the CLI and any programmatic/agent caller."""

    def __init__(self, specs: tuple[ToolSpec, ...] = TOOL_MANIFEST):
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in specs}
        self._handlers: dict[str, CommandHandler] = {}

    def register(self, name: str, handler: CommandHandler) -> None:
        if name not in self._specs:
            raise KeyError(f"Command {name!r} is missing from TOOL_MANIFEST")
        if self._specs[name].person_only:
            raise ValueError(f"Command {name!r} is person_only and cannot be auto-dispatched")
        self._handlers[name] = handler

    def registered_names(self) -> set[str]:
        return set(self._handlers)

    def callable_manifest_names(self) -> set[str]:
        return {spec.name for spec in self._specs.values() if not spec.person_only}

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": MANIFEST_VERSION,
            "tools": [spec.to_dict() for spec in self._specs.values()],
        }

    async def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self._handlers:
            raise KeyError(f"Unknown or non-delegable command: {name!r}")
        return await self._handlers[name](args)
