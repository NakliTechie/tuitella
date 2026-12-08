"""Command handlers wired into the single CommandBus."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .engine import BackendConfig, LlamaJevEngine, probe_backend
from .errors import TuitellaError
from .evalset import evaluate_manifest
from .manifest import MANIFEST_VERSION, CommandBus
from .questions import load_questions
from .sources import list_webcam_devices
from .stream import read_last_run, run_stream


def _backend_config_from_args(args: dict[str, Any]) -> BackendConfig:
    return BackendConfig(
        connect_url=args.get("connect"),
        model=args.get("model"),
        mmproj=args.get("mmproj"),
        llama_server=args.get("llama_server") or "llama-server",
        backend_port=int(args.get("backend_port") or 8091),
        n_slots=int(args.get("slots") or 4),
    )


def build_command_bus() -> CommandBus:
    bus = CommandBus()

    async def handle_status(args: dict[str, Any]) -> dict[str, Any]:
        ffmpeg_path = shutil.which("ffmpeg")
        llama_path = shutil.which("llama-server")
        connect_url = args.get("connect") or "http://127.0.0.1:8090"
        backend = await probe_backend(connect_url)
        last_run = read_last_run()

        remedy: str | None = None
        if not ffmpeg_path:
            verdict = "BLOCKED"
            remedy = "Install ffmpeg (`brew install ffmpeg`) before running tuitella."
        elif backend["reachable"] and backend["vision"] is False:
            verdict = "DEGRADED"
            remedy = "Restart llama-server with `--mmproj <path-to-mmproj.gguf>`."
        elif not backend["reachable"] and not llama_path:
            verdict = "BLOCKED"
            remedy = "Install llama.cpp (`brew install llama.cpp`) or pass `--connect <url>`."
        elif not backend["reachable"]:
            verdict = "OK"
            remedy = "Pass `--model <gguf> --mmproj <mmproj>` to auto-launch llama-server, or `--connect <url>`."
        else:
            verdict = "OK"

        return {
            "verdict": verdict,
            "version": __version__,
            "manifest_version": MANIFEST_VERSION,
            "runtime": {
                "ffmpeg": ffmpeg_path,
                "llama_server": llama_path,
            },
            "backend": backend,
            "last_run": last_run,
            "remedy": remedy,
        }

    async def handle_sources(args: dict[str, Any]) -> dict[str, Any]:
        devices = list_webcam_devices()
        video_arg = args.get("video")
        video_info: dict[str, Any] | None = None
        if video_arg:
            p = Path(video_arg)
            video_info = {
                "path": str(p.resolve()),
                "exists": p.is_file(),
                "bytes": p.stat().st_size if p.is_file() else 0,
            }
        verdict = "OK" if (video_info is None or video_info["exists"]) else "BLOCKED"
        return {
            "verdict": verdict,
            "webcams": devices,
            "video": video_info,
        }

    async def handle_validate(args: dict[str, Any]) -> dict[str, Any]:
        qset = load_questions(args["questions"])
        return {
            "verdict": "OK",
            "question_count": len(qset.questions),
            "questions": {qid: q.type for qid, q in qset.questions.items()},
        }

    async def handle_run(args: dict[str, Any]) -> dict[str, Any]:
        video = args.get("video")
        webcam = args.get("webcam")
        if bool(video) == bool(webcam):
            raise TuitellaError(
                "INVALID_ARGS",
                "Specify exactly one of --video or --webcam",
                "Pass `--video <path>` or `--webcam <device-id>` (run `tuitella sources --json` to list devices).",
            )
        qset = load_questions(args["questions"])
        source_kind = "file" if video else "webcam"
        source = str(video if video else webcam)
        pace = "realtime" if (source_kind == "webcam" or args.get("realtime")) else "asap"
        out_path = args.get("out")
        cfg = _backend_config_from_args(args)

        async with LlamaJevEngine(cfg) as engine:
            if out_path:
                target = Path(out_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("w", encoding="utf-8") as fh:  # noqa: ASYNC230
                    summary = await run_stream(
                        evaluator=engine,
                        question_set=qset,
                        source_kind=source_kind,
                        source=source,
                        fps=float(args.get("fps") or 1.0),
                        max_size=int(args.get("max_size") or 448),
                        pace=pace,
                        max_frames=args.get("max_frames"),
                        duration_s=args.get("duration"),
                        memory_window=int(args.get("memory_window") or 0),
                        motion_threshold=float(args.get("motion_threshold") or 0.0),
                        out=fh,
                    )
            else:
                summary = await run_stream(
                    evaluator=engine,
                    question_set=qset,
                    source_kind=source_kind,
                    source=source,
                    fps=float(args.get("fps") or 1.0),
                    max_size=int(args.get("max_size") or 448),
                    pace=pace,
                    max_frames=args.get("max_frames"),
                    duration_s=args.get("duration"),
                    memory_window=int(args.get("memory_window") or 0),
                    motion_threshold=float(args.get("motion_threshold") or 0.0),
                    out=sys.stdout,
                )
        return summary.to_event()

    async def handle_eval(args: dict[str, Any]) -> dict[str, Any]:
        manifest_path = Path(args["manifest"])
        cfg = _backend_config_from_args(args)
        async with LlamaJevEngine(cfg) as engine:
            return await evaluate_manifest(
                manifest_path,
                engine,
                max_size=int(args.get("max_size") or 448),
                memory_window=int(args.get("memory_window") or 0),
            )

    async def handle_manifest(args: dict[str, Any]) -> dict[str, Any]:
        return bus.manifest_dict()

    bus.register("status", handle_status)
    bus.register("sources", handle_sources)
    bus.register("validate", handle_validate)
    bus.register("run", handle_run)
    bus.register("eval", handle_eval)
    bus.register("manifest", handle_manifest)
    return bus
