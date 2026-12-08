"""Benchmark batch runner: local labelled manifests + public StreamingBench stated subset.

No tuning is performed here. All downloaded StreamingBench clips live in one capped temporary
directory (<= 500 MB, <= 5,000 files) and are deleted on exit, failure, or interrupt.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import io
import json
import re
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from tuitella.engine import BackendConfig, LlamaJevEngine
from tuitella.evalset import evaluate_manifest
from tuitella.questions import ChoiceAnswer, ChoiceQuestion, QuestionSet
from tuitella.sources import extract_frame_at_ts

CSV_URL = (
    "https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/main/"
    "StreamingBench/Real_Time_Visual_Understanding.csv"
)
ZIP_URL = (
    "https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/main/"
    "Real-Time%20Visual%20Understanding_201-250.zip"
)
MAX_TEMP_BYTES = 500 * 1024 * 1024


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str) -> None:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "tuitella/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.final_url = resp.geturl()
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "tuitella/0.1"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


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


async def run_streamingbench_subset(
    engine: LlamaJevEngine,
    *,
    num_videos: int = 6,
    max_size: int = 448,
) -> dict[str, Any]:
    req = urllib.request.Request(CSV_URL, headers={"User-Agent": "tuitella/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        csv_text = resp.read().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    by_sample: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        m = re.search(r"(sample_\d+)_\d+$", row["question_id"])
        if m:
            by_sample.setdefault(m.group(1), []).append(row)

    tmp_dir = Path(tempfile.mkdtemp(prefix="tuitella-bench-"))
    try:
        selected_videos: list[tuple[str, Path]] = []
        total_bytes = 0
        with zipfile.ZipFile(HttpRangeFile(ZIP_URL)) as zf:
            mp4s = [
                i
                for i in zf.infolist()
                if i.filename.endswith(".mp4")
                and not i.filename.startswith("__MACOSX/")
                and "/._" not in i.filename
            ]
            mp4s.sort(key=lambda x: x.file_size)
            for info in mp4s:
                sample_id = info.filename.split("/")[0]
                if sample_id not in by_sample:
                    continue
                if total_bytes + info.file_size > MAX_TEMP_BYTES:
                    break
                dst = tmp_dir / f"{sample_id}.mp4"
                dst.write_bytes(zf.read(info))
                total_bytes += info.file_size
                selected_videos.append((sample_id, dst))
                if len(selected_videos) >= num_videos:
                    break

        correct = 0
        total = 0
        by_task: dict[str, dict[str, int]] = {}
        eval_s = 0.0
        sample_ids: list[str] = []

        for sample_id, video_path in selected_videos:
            sample_ids.append(sample_id)
            for row in by_sample[sample_id]:
                options = _parse_options(row["options"])
                if len(options) < 2:
                    continue
                ts_s = _parse_hms(row["time_stamp"])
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
                total += 1
                if is_ok:
                    correct += 1
                tt = row["task_type"]
                bucket = by_task.setdefault(tt, {"correct": 0, "total": 0})
                bucket["total"] += 1
                if is_ok:
                    bucket["correct"] += 1

        return {
            "dataset": "mjuicem/StreamingBench",
            "subset": f"Real-Time Visual Understanding, {len(selected_videos)} smallest videos in 201-250",
            "sample_ids": sample_ids,
            "downloaded_mb": round(total_bytes / 1e6, 2),
            "questions_evaluated": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else None,
            "fps": round(total / eval_s, 3) if eval_s > 0 else 0.0,
            "mean_ms_per_question": round((eval_s / total) * 1000.0, 1) if total else 0.0,
            "by_task": {
                k: {**v, "accuracy": round(v["correct"] / v["total"], 4)}
                for k, v in sorted(by_task.items())
            },
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def run_all(args: argparse.Namespace) -> dict[str, Any]:
    cfg = BackendConfig(
        connect_url=args.connect,
        model=args.model,
        mmproj=args.mmproj,
        backend_port=args.backend_port,
        n_slots=args.slots,
    )
    async with LlamaJevEngine(cfg) as engine:
        local_a = await evaluate_manifest(Path("eval/manifest.json"), engine, max_size=args.max_size)
        local_b = await evaluate_manifest(
            Path("eval/manifest-memory.json"), engine, max_size=args.max_size
        )
        local_c = await evaluate_manifest(
            Path("eval/manifest-location.json"), engine, max_size=args.max_size
        )
        sb = (
            await run_streamingbench_subset(
                engine, num_videos=args.sb_videos, max_size=args.max_size
            )
            if args.sb_videos > 0
            else None
        )
        return {
            "model": engine.props.model_path.rsplit("/", 1)[-1] if engine.props else args.model,
            "max_size": args.max_size,
            "local_batch_a": {
                "overall": local_a["overall"],
                "by_type": local_a["by_type"],
                "fps": local_a["observed_fps"],
                "frames": local_a["frames_evaluated"],
            },
            "local_batch_b_memory": {
                "overall": local_b["overall"],
                "by_type": local_b["by_type"],
                "fps": local_b["observed_fps"],
                "frames": local_b["frames_evaluated"],
            },
            "local_batch_c_location": {
                "overall": local_c["overall"],
                "by_type": local_c["by_type"],
                "fps": local_c["observed_fps"],
                "frames": local_c["frames_evaluated"],
            },
            "streamingbench": sb,
        }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--connect")
    p.add_argument("--model")
    p.add_argument("--mmproj")
    p.add_argument("--backend-port", type=int, default=8091)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--max-size", type=int, default=448)
    p.add_argument("--sb-videos", type=int, default=6)
    args = p.parse_args()
    result = asyncio.run(run_all(args))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
