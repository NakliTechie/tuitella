"""CLI entry point dispatching exclusively through CommandBus."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from .commands import build_command_bus
from .errors import TuitellaError


def _add_backend_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--connect", help="URL of an already-running llama-server (with --mmproj)")
    parser.add_argument("--model", help="Path to vision GGUF model to auto-launch llama-server")
    parser.add_argument("--mmproj", help="Path to multimodal projector GGUF")
    parser.add_argument("--llama-server", default="llama-server", help="Path to llama-server binary")
    parser.add_argument("--backend-port", type=int, default=8091, help="Local port for managed llama-server")
    parser.add_argument("--slots", type=int, default=4, help="Parallel slots for managed llama-server")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tuitella",
        description="Local typed answers with probabilities over a video file or webcam stream.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Single perception act: runtime, backend, and last run.")
    p_status.add_argument("--connect", help="llama-server URL to probe (default http://127.0.0.1:8090)")
    p_status.add_argument("--json", action="store_true", help="Emit structured JSON")

    p_sources = sub.add_parser("sources", help="List webcams and optionally verify a video file.")
    p_sources.add_argument("--video", help="Video file path to check")
    p_sources.add_argument("--json", action="store_true", help="Emit structured JSON")

    p_validate = sub.add_parser("validate", help="Validate a standing questions JSON file.")
    p_validate.add_argument("--questions", required=True, help="Questions JSON file path or raw JSON")
    p_validate.add_argument("--json", action="store_true", help="Emit structured JSON")

    p_run = sub.add_parser("run", help="Stream typed answers as JSONL over a video file or webcam.")
    p_run.add_argument("--video", help="Path to input video file")
    p_run.add_argument("--webcam", help="Webcam device id (e.g. 0 on macOS)")
    p_run.add_argument("--questions", required=True, help="Questions JSON file path or raw JSON")
    p_run.add_argument("--fps", type=float, default=1.0, help="Target capture/sample FPS (default 1.0)")
    p_run.add_argument("--max-size", type=int, default=448, help="Max frame side in pixels (default 448)")
    p_run.add_argument("--realtime", action="store_true", help="Pace file input at realtime and drop stale frames")
    p_run.add_argument("--max-frames", type=int, help="Stop after capturing N frames")
    p_run.add_argument("--duration", type=float, help="Stop after N seconds")
    p_run.add_argument(
        "--memory-window",
        type=int,
        default=0,
        help="Rolling text-log memory entries from prior frames (0 disables memory)",
    )
    p_run.add_argument(
        "--motion-threshold",
        type=float,
        default=0.0,
        help="Skip VLM and reuse prior answers when 32x32 frame diff < threshold (0 disables)",
    )
    p_run.add_argument("--out", help="Write JSONL stream to file instead of stdout")
    _add_backend_flags(p_run)

    p_eval = sub.add_parser("eval", help="Evaluate a labelled clip manifest (fail-closed).")
    p_eval.add_argument("--manifest", required=True, help="Path to eval/manifest.json")
    p_eval.add_argument("--max-size", type=int, default=448, help="Max frame side in pixels (default 448)")
    p_eval.add_argument(
        "--memory-window",
        type=int,
        default=0,
        help="Override clip memory window (0 uses each clip's manifest setting)",
    )
    p_eval.add_argument("--json", action="store_true", help="Emit structured JSON")
    _add_backend_flags(p_eval)

    sub.add_parser("manifest", help="Emit the declarative tool manifest as JSON.")

    return parser


def _render_human(command: str, result: dict[str, Any]) -> str:
    if command == "manifest":
        return json.dumps(result, indent=2)
    if command == "status":
        rt = result["runtime"]
        be = result["backend"]
        lines = [
            f"verdict: {result['verdict']}",
            f"ffmpeg: {rt['ffmpeg'] or 'missing'}",
            f"llama-server: {rt['llama_server'] or 'missing'}",
            f"backend: {be['url']} ({'reachable' if be['reachable'] else 'unreachable'}, model={be['model']}, vision={be['vision']})",
        ]
        if result.get("remedy"):
            lines.append(f"remedy: {result['remedy']}")
        return "\n".join(lines)
    if command == "sources":
        lines = [f"verdict: {result['verdict']}", f"webcams: {len(result['webcams'])}"]
        for dev in result["webcams"]:
            lines.append(f"  [{dev['id']}] {dev['name']}")
        if result.get("video"):
            v = result["video"]
            lines.append(f"video: {v['path']} (exists={v['exists']}, bytes={v['bytes']})")
        return "\n".join(lines)
    if command == "validate":
        lines = [f"verdict: {result['verdict']} ({result['question_count']} questions)"]
        for qid, qtype in result["questions"].items():
            lines.append(f"  {qid}: {qtype}")
        return "\n".join(lines)
    if command == "eval":
        overall = result["overall"]
        lines = [
            f"verdict: {result['verdict']}",
            f"clips: {result['clips_count']} · frames: {result['frames_evaluated']} · observed_fps: {result['observed_fps']} ({result['observed_note']})",
            f"overall: {overall['correct']}/{overall['total']} ({overall['accuracy']})",
        ]
        for qtype, stats in result["by_type"].items():
            lines.append(f"  {qtype}: {stats['correct']}/{stats['total']} ({stats['accuracy']})")
        if result["mismatches"]:
            lines.append(f"mismatches: {len(result['mismatches'])}")
        if result["errors"]:
            lines.append(f"errors: {len(result['errors'])}")
        return "\n".join(lines)
    return json.dumps(result, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    command = ns.command
    as_json = bool(getattr(ns, "json", False)) or command == "manifest"
    args = {k: v for k, v in vars(ns).items() if k not in {"command", "json"}}

    bus = build_command_bus()
    try:
        result = asyncio.run(bus.dispatch(command, args))
    except TuitellaError as exc:
        if as_json or command == "run":
            print(json.dumps(exc.to_dict()), file=sys.stderr if command == "run" else sys.stdout)
        else:
            print(f"[{exc.code}] {exc.message}\nRemedy: {exc.remedy}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        return 130

    if command != "run":
        if as_json:
            print(json.dumps(result, indent=2))
        else:
            print(_render_human(command, result))
    elif args.get("out"):
        print(json.dumps(result))

    verdict = result.get("verdict")
    if verdict in {"FAILED", "INDETERMINATE"}:
        return 6
    if verdict == "BLOCKED":
        return 3
    return 0
