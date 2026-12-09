"""Multi-model overnight benchmark runner over local manifests + downloaded StreamingBench videos.

Saves results atomically after each model so partial progress survives interruption.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tuitella.engine import BackendConfig, LlamaJevEngine
from tuitella.evalset import evaluate_manifest
from tuitella.questions import ChoiceAnswer, ChoiceQuestion, QuestionSet
from tuitella.sources import extract_frame_at_ts


@dataclass(frozen=True)
class ModelEntry:
    name: str
    model: str
    mmproj: str
    n_slots: int = 2
    n_ctx: int = 4096
    extra_args: tuple[str, ...] = ()
    request_timeout: float = 240.0
    startup_timeout: float = 240.0


DEFAULT_MODELS: tuple[ModelEntry, ...] = (
    ModelEntry(
        name="LFM3-VL-2B-Q4_K_M",
        model="/Volumes/Models2/Models/lfm3-vl/LFM3-VL-2B-Q4_K_M.gguf",
        mmproj="/Volumes/Models2/Models/lfm3-vl/mmproj-LFM3-VL-2B-F16.gguf",
        n_slots=4,
        n_ctx=8192,
    ),
    ModelEntry(
        name="gemma-4-12b-it-qat-q4_0",
        model="/Volumes/Models2/Models/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf",
        mmproj="/Volumes/Models2/Models/gemma-4-12b-qat/mmproj-gemma-4-12b-it-qat-q4_0.gguf",
        n_slots=2,
        n_ctx=4096,
    ),
    ModelEntry(
        name="MiniCPM-V-4_7-35B-A3B-Q4_0",
        model="/Volumes/Models2/Models/minicpm-v-4.7/MiniCPM-V-4_7-35B-A3B-Q4_0.gguf",
        mmproj="/Volumes/Models2/Models/minicpm-v-4.7/mmproj-model-f16.gguf",
        n_slots=1,
        n_ctx=4096,
        extra_args=("--n-cpu-moe", "40"),
        request_timeout=300.0,
        startup_timeout=300.0,
    ),
)


def _parse_hms(ts: str) -> float:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    return float(parts[0])


def _parse_options(raw_opts: str) -> dict[str, str]:
    items = ast.literal_eval(raw_opts)
    out: dict[str, str] = {}
    for item in items:
        m = re.match(r"^\s*([A-Z])\.\s*(.+)$", str(item))
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


async def run_local_streamingbench(
    engine: LlamaJevEngine,
    video_dir: Path,
    model_name: str,
    *,
    max_size: int = 448,
) -> dict[str, Any]:
    index = json.loads((video_dir / "index.json").read_text(encoding="utf-8"))
    csv_text = (video_dir / "Real_Time_Visual_Understanding.csv").read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(csv_text.splitlines()))
    by_sample: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        m = re.search(r"(sample_\d+)_\d+$", row["question_id"])
        if m:
            by_sample.setdefault(m.group(1), []).append(row)

    correct = 0
    total = 0
    errors = 0
    by_task: dict[str, dict[str, int]] = {}
    eval_s = 0.0
    sample_ids: list[str] = []

    for vid in index["videos"]:
        sample_id = vid["sample_id"]
        video_path = video_dir / vid["file"]
        if not video_path.is_file():
            continue
        sample_ids.append(sample_id)
        for row in by_sample.get(sample_id, []):
            options = _parse_options(row["options"])
            if len(options) < 2:
                continue
            ts_s = _parse_hms(row["time_stamp"])
            try:
                jpeg = extract_frame_at_ts(video_path, ts_s, max_size=max_size)
                qset = QuestionSet(
                    questions={
                        "q": ChoiceQuestion(
                            type="choice",
                            instructions=row["question"],
                            options=options,
                        )
                    }
                )
                t0 = time.perf_counter()
                outcome = await engine.evaluate_frame(jpeg, qset)
                eval_s += time.perf_counter() - t0
                ans = outcome.answers["q"]
                assert isinstance(ans, ChoiceAnswer)
                is_ok = ans.value == row["answer"].strip()
            except Exception as exc:  # noqa: BLE001  # noqa: BLE001
                errors += 1
                print(f"[{model_name}] ERROR on {row['question_id']}: {exc}", flush=True)
                continue

            total += 1
            if is_ok:
                correct += 1
            tt = row["task_type"]
            bucket = by_task.setdefault(tt, {"correct": 0, "total": 0})
            bucket["total"] += 1
            if is_ok:
                bucket["correct"] += 1
            if total % 10 == 0:
                print(
                    f"[{model_name}] StreamingBench {total} done: {correct}/{total} ({correct/total:.1%}), {total/eval_s:.2f} FPS",
                    flush=True,
                )

    return {
        "dataset": "mjuicem/StreamingBench",
        "videos": len(sample_ids),
        "sample_ids": sample_ids,
        "questions_evaluated": total,
        "errors": errors,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else None,
        "fps": round(total / eval_s, 3) if eval_s > 0 else 0.0,
        "mean_ms_per_question": round((eval_s / total) * 1000.0, 1) if total else 0.0,
        "by_task": {
            k: {**v, "accuracy": round(v["correct"] / v["total"], 4)}
            for k, v in sorted(by_task.items())
        },
    }


async def benchmark_model(
    entry: ModelEntry,
    video_dir: Path,
    *,
    max_size: int = 448,
    backend_port: int = 8091,
) -> dict[str, Any]:
    t_start = time.monotonic()
    print(f"\n=== Starting {entry.name} ===", flush=True)
    if not Path(entry.model).is_file() or not Path(entry.mmproj).is_file():
        return {"model": entry.name, "status": "skipped", "reason": "weights missing"}

    cfg = BackendConfig(
        model=entry.model,
        mmproj=entry.mmproj,
        backend_port=backend_port,
        n_slots=entry.n_slots,
        n_ctx=entry.n_ctx,
        startup_timeout=entry.startup_timeout,
        request_timeout=entry.request_timeout,
        extra_server_args=entry.extra_args,
    )
    try:
        async with LlamaJevEngine(cfg) as engine:
            print(f"[{entry.name}] Loaded. Running local manifests...", flush=True)
            local_a = await evaluate_manifest(Path("eval/manifest.json"), engine, max_size=max_size)
            print(
                f"[{entry.name}] Local A: {local_a['overall']['correct']}/{local_a['overall']['total']} @ {local_a['observed_fps']} FPS",
                flush=True,
            )
            local_b = await evaluate_manifest(
                Path("eval/manifest-memory.json"), engine, max_size=max_size
            )
            print(
                f"[{entry.name}] Local B: {local_b['overall']['correct']}/{local_b['overall']['total']} @ {local_b['observed_fps']} FPS",
                flush=True,
            )
            local_c = await evaluate_manifest(
                Path("eval/manifest-location.json"), engine, max_size=max_size
            )
            print(
                f"[{entry.name}] Local C: {local_c['overall']['correct']}/{local_c['overall']['total']} @ {local_c['observed_fps']} FPS",
                flush=True,
            )
            sb = await run_local_streamingbench(engine, video_dir, entry.name, max_size=max_size)
            print(
                f"[{entry.name}] StreamingBench: {sb['correct']}/{sb['questions_evaluated']} ({sb['accuracy']}) @ {sb['fps']} FPS",
                flush=True,
            )
            return {
                "model": entry.name,
                "status": "ok",
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "n_slots": entry.n_slots,
                "n_ctx": entry.n_ctx,
                "extra_args": list(entry.extra_args),
                "local_batch_a": {
                    "overall": local_a["overall"],
                    "by_type": local_a["by_type"],
                    "fps": local_a["observed_fps"],
                },
                "local_batch_b_memory": {
                    "overall": local_b["overall"],
                    "by_type": local_b["by_type"],
                    "fps": local_b["observed_fps"],
                },
                "local_batch_c_location": {
                    "overall": local_c["overall"],
                    "by_type": local_c["by_type"],
                    "fps": local_c["observed_fps"],
                },
                "streamingbench": sb,
            }
    except Exception as exc:  # noqa: BLE001
        print(f"[{entry.name}] FAILED: {exc}", flush=True)
        return {
            "model": entry.name,
            "status": "failed",
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "error": str(exc),
        }


async def run_matrix(args: argparse.Namespace) -> None:
    video_dir = Path(args.video_dir)
    out_path = Path(args.out)
    existing: dict[str, Any] = {}
    if out_path.is_file() and not args.force:
        existing = json.loads(out_path.read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "max_size": args.max_size,
        "video_dir": str(video_dir),
        "models": dict(existing.get("models", {})),
    }

    selected = [
        m for m in DEFAULT_MODELS if not args.models or m.name in set(args.models)
    ]
    for entry in selected:
        if entry.name in results["models"] and results["models"][entry.name].get("status") == "ok" and not args.force:
            print(f"Skipping {entry.name} (already completed in {out_path})", flush=True)
            continue
        res = await benchmark_model(
            entry,
            video_dir,
            max_size=args.max_size,
            backend_port=args.backend_port,
        )
        results["models"][entry.name] = res
        _write_atomic(out_path, results)
        print(f"Saved incremental results to {out_path}", flush=True)

    print("\n=== MATRIX COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--video-dir",
        default="/Volumes/Seagate/naklitechie/tuitella/plan-artifacts/2026-12-09-bench-videos",
    )
    p.add_argument(
        "--out",
        default="/Volumes/Seagate/naklitechie/tuitella/plan-artifacts/2026-12-09-bench-results.json",
    )
    p.add_argument("--max-size", type=int, default=448)
    p.add_argument("--backend-port", type=int, default=8091)
    p.add_argument("--models", nargs="*", help="Subset of model names to run")
    p.add_argument("--force", action="store_true", help="Re-run even if already present in --out")
    args = p.parse_args()
    asyncio.run(run_matrix(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
