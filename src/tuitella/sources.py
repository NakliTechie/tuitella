"""ffmpeg-backed video file and webcam frame sources + 1-slot drop-latest mailbox."""

from __future__ import annotations

import asyncio
import os
import platform
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .errors import TuitellaError

PaceMode = Literal["realtime", "asap"]

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


@dataclass(frozen=True)
class Frame:
    index: int
    ts_s: float
    captured_at_ms: int
    jpeg_bytes: bytes


@dataclass(frozen=True)
class DropNotice:
    dropped_count: int
    first_dropped_index: int
    last_dropped_index: int


class LatestFrameMailbox:
    """Bounded 1-slot frame handoff between capture and evaluation.

    - pace="realtime": non-blocking put; if an unconsumed frame is waiting, it is evicted
      and counted as dropped so evaluation never falls behind live video.
    - pace="asap": put waits until the previous frame is taken (zero drops, deterministic).
    """

    def __init__(self, pace: PaceMode = "realtime"):
        self.pace: PaceMode = pace
        self._frame: Frame | None = None
        self._closed = False
        self._error: Exception | None = None
        self._cond = asyncio.Condition()
        self.frames_captured = 0
        self.frames_dropped = 0
        self._pending_drop_count = 0
        self._pending_first_drop: int | None = None
        self._pending_last_drop: int | None = None

    async def put(self, frame: Frame) -> None:
        async with self._cond:
            if self._closed:
                return
            if self.pace == "asap":
                while self._frame is not None and not self._closed:
                    await self._cond.wait()
                if self._closed:
                    return
            elif self._frame is not None:
                evicted = self._frame
                self.frames_dropped += 1
                self._pending_drop_count += 1
                if self._pending_first_drop is None:
                    self._pending_first_drop = evicted.index
                self._pending_last_drop = evicted.index
            self._frame = frame
            self.frames_captured += 1
            self._cond.notify_all()

    async def get(self) -> tuple[Frame | None, DropNotice | None]:
        async with self._cond:
            while self._frame is None and not self._closed:
                await self._cond.wait()
            if self._frame is None:
                if self._error is not None:
                    raise self._error
                return None, None
            frame = self._frame
            self._frame = None
            notice: DropNotice | None = None
            if self._pending_drop_count > 0 and self._pending_first_drop is not None and self._pending_last_drop is not None:
                notice = DropNotice(
                    dropped_count=self._pending_drop_count,
                    first_dropped_index=self._pending_first_drop,
                    last_dropped_index=self._pending_last_drop,
                )
                self._pending_drop_count = 0
                self._pending_first_drop = None
                self._pending_last_drop = None
            self._cond.notify_all()
            return frame, notice

    async def close(self, error: Exception | None = None) -> None:
        async with self._cond:
            self._closed = True
            if error is not None and self._error is None:
                self._error = error
            self._cond.notify_all()


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise TuitellaError(
            "SOURCE_UNAVAILABLE",
            "ffmpeg binary not found on PATH",
            "Install ffmpeg (e.g. `brew install ffmpeg`) and re-run.",
        )
    return path


def list_webcam_devices() -> list[dict[str, str]]:
    """List local video capture devices via ffmpeg (macOS AVFoundation or Linux v4l2)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    system = platform.system()
    if system == "Darwin":
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        devices: list[dict[str, str]] = []
        in_video = False
        for line in proc.stderr.splitlines():
            if "AVFoundation video devices:" in line:
                in_video = True
                continue
            if "AVFoundation audio devices:" in line:
                break
            if in_video:
                match = re.search(r"\[(\d+)\]\s+(.+)$", line)
                if match:
                    devices.append({"id": match.group(1), "name": match.group(2).strip()})
        return devices
    if system == "Linux":
        return [
            {"id": str(p), "name": p.name}
            for p in sorted(Path("/dev").glob("video*"))
        ]
    return []


def build_ffmpeg_command(
    *,
    ffmpeg_bin: str,
    source_kind: Literal["file", "webcam"],
    source: str,
    fps: float,
    max_size: int,
    pace: PaceMode,
) -> list[str]:
    scale_filter = (
        f"fps={fps:g},"
        f"scale='if(gte(iw,ih),min({max_size},iw),-2)':'if(gte(iw,ih),-2,min({max_size},ih))',"
        "format=yuvj420p"
    )
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    if source_kind == "file":
        if pace == "realtime":
            cmd.append("-re")
        cmd += ["-i", source]
    else:
        system = platform.system()
        if system == "Darwin":
            device_spec = source if ":" in source else f"{source}:none"
            cmd += [
                "-f", "avfoundation",
                "-framerate", "30",
                "-pixel_format", "uyvy422",
                "-i", device_spec,
            ]
        elif system == "Linux":
            device = source if source.startswith("/dev/") else f"/dev/video{source}"
            cmd += ["-f", "v4l2", "-i", device]
        else:
            raise TuitellaError(
                "SOURCE_UNAVAILABLE",
                f"Webcam capture is not supported on {system}",
                "Pass a video file with `--video <path>`.",
            )
    cmd += [
        "-vf", scale_filter,
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "4",
        "pipe:1",
    ]
    return cmd


def extract_jpegs_from_buffer(buf: bytearray) -> list[bytes]:
    """Extract all complete JPEG frames from a byte buffer, leaving trailing partial bytes."""
    frames: list[bytes] = []
    while True:
        start = buf.find(SOI)
        if start == -1:
            buf.clear()
            break
        if start > 0:
            del buf[:start]
        end = buf.find(EOI, 2)
        if end == -1:
            break
        frames.append(bytes(buf[: end + 2]))
        del buf[: end + 2]
    return frames


def terminate_process(proc: asyncio.subprocess.Process | subprocess.Popen | None) -> None:
    if proc is None or proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            proc.terminate()
        except ProcessLookupError:
            return


async def produce_frames(
    mailbox: LatestFrameMailbox,
    *,
    source_kind: Literal["file", "webcam"],
    source: str,
    fps: float,
    max_size: int = 448,
    max_frames: int | None = None,
    duration_s: float | None = None,
) -> None:
    """Spawn ffmpeg and push decoded JPEG frames into the mailbox until EOF or limit."""
    ffmpeg_bin = require_ffmpeg()
    if source_kind == "file" and not Path(source).is_file():
        err = TuitellaError(
            "SOURCE_UNAVAILABLE",
            f"Video file not found: {source}",
            "Check the file path or run `tuitella sources --json`.",
        )
        await mailbox.close(err)
        return

    cmd = build_ffmpeg_command(
        ffmpeg_bin=ffmpeg_bin,
        source_kind=source_kind,
        source=source,
        fps=fps,
        max_size=max_size,
        pace=mailbox.pace,
    )
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None

    buf = bytearray()
    frame_index = 0
    t_start = time.monotonic()
    error: Exception | None = None
    try:
        while True:
            if duration_s is not None and (time.monotonic() - t_start) >= duration_s:
                break
            chunk = await proc.stdout.read(65536)
            if not chunk:
                break
            buf.extend(chunk)
            for jpeg in extract_jpegs_from_buffer(buf):
                now_ms = int(time.time() * 1000)
                ts_s = (
                    round(time.monotonic() - t_start, 3)
                    if source_kind == "webcam"
                    else round(frame_index / fps, 3)
                )
                await mailbox.put(
                    Frame(
                        index=frame_index,
                        ts_s=ts_s,
                        captured_at_ms=now_ms,
                        jpeg_bytes=jpeg,
                    )
                )
                frame_index += 1
                if max_frames is not None and frame_index >= max_frames:
                    terminate_process(proc)
                    return
                if duration_s is not None and (time.monotonic() - t_start) >= duration_s:
                    terminate_process(proc)
                    return
        rc = await proc.wait()
        if rc != 0 and frame_index == 0:
            stderr_text = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
            error = TuitellaError(
                "SOURCE_UNAVAILABLE",
                f"ffmpeg failed on {source_kind} {source!r}: {stderr_text or f'exit {rc}'}",
                "Run `tuitella sources --json` to verify available webcams or check the video file.",
            )
    except asyncio.CancelledError:
        terminate_process(proc)
        raise
    finally:
        terminate_process(proc)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        await mailbox.close(error)


def extract_frame_at_ts(video_path: Path, ts_s: float, *, max_size: int = 448) -> bytes:
    """Deterministically extract a single JPEG frame at `ts_s` seconds from a video file."""
    ffmpeg_bin = require_ffmpeg()
    if not video_path.is_file():
        raise TuitellaError(
            "SOURCE_UNAVAILABLE",
            f"Clip file not found: {video_path}",
            f"Verify that {video_path} exists.",
        )
    scale_filter = (
        f"scale='if(gte(iw,ih),min({max_size},iw),-2)':'if(gte(iw,ih),-2,min({max_size},ih))',"
        "format=yuvj420p"
    )
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{ts_s:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", scale_filter,
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "3",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, timeout=30)
    if proc.returncode != 0 or not proc.stdout.startswith(SOI):
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise TuitellaError(
            "SOURCE_UNAVAILABLE",
            f"Could not extract frame at {ts_s}s from {video_path}: {err or 'empty output'}",
            f"Check clip duration and readability for {video_path}.",
        )
    return proc.stdout
