"""In-process llamajev engine and llama-server lifecycle management."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Protocol, Self

import httpx
from llamajev.backend import BackendError, LlamaClient, Props
from llamajev.config import Settings as JevSettings
from llamajev.models import SystemOneResponse, Usage
from llamajev.prompts import PromptCompiler, build_messages
from llamajev.runtime import backend_command, stop_backend, wait_ready
from llamajev.scoring import answer as score_branch
from llamajev.service import EvaluationService, RequestError

from .errors import TuitellaError
from .questions import (
    BBoxAnswer,
    BBoxQuestion,
    LocationTextAnswer,
    LocationTextQuestion,
    QuestionSet,
    TypedAnswer,
    from_jev_response,
    normalize_bbox,
    to_jev_request,
)


@dataclass(frozen=True)
class EvalOutcome:
    answers: dict[str, TypedAnswer]
    latency_ms: float
    prefill_ms: float
    branches_ms: float


class FrameEvaluator(Protocol):
    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome: ...


@dataclass(frozen=True)
class BackendConfig:
    connect_url: str | None = None
    model: str | None = None
    mmproj: str | None = None
    llama_server: str = "llama-server"
    backend_port: int = 8091
    n_slots: int = 4
    n_ctx: int = 8192
    n_gpu_layers: int = 99
    startup_timeout: float = 180.0
    request_timeout: float = 120.0
    extra_server_args: tuple[str, ...] = ()


def _is_loopback(url: str) -> bool:
    try:
        host = (httpx.URL(url).host or "").lower()
    except httpx.InvalidURL:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def _spawn_backend(settings: JevSettings, extra_args: tuple[str, ...]) -> subprocess.Popen:
    cmd = backend_command(settings) + list(extra_args)
    return subprocess.Popen(cmd, start_new_session=True)


async def probe_backend(url: str) -> dict[str, object]:
    """Non-mutating health + props probe for `tuitella status`."""
    async with httpx.AsyncClient(
        base_url=url, timeout=5.0, trust_env=not _is_loopback(url)
    ) as http:
        client = LlamaClient(http)
        healthy = await client.health()
        if not healthy:
            return {
                "url": url,
                "reachable": False,
                "model": None,
                "vision": None,
                "n_slots": None,
                "n_ctx": None,
            }
        try:
            props = await client.props()
        except BackendError:
            return {
                "url": url,
                "reachable": True,
                "model": None,
                "vision": None,
                "n_slots": None,
                "n_ctx": None,
            }
        stem = props.model_path.rsplit("/", 1)[-1].removesuffix(".gguf") or None
        return {
            "url": url,
            "reachable": True,
            "model": stem,
            "vision": props.vision,
            "n_slots": props.n_slots,
            "n_ctx": props.n_ctx,
        }


class LlamaJevEngine:
    """Async context manager running llamajev EvaluationService in-process against llama-server."""

    def __init__(self, config: BackendConfig):
        self.config = config
        self._process: subprocess.Popen | None = None
        self._http: httpx.AsyncClient | None = None
        self._service: EvaluationService | None = None
        self.props: Props | None = None
        self._prefix_cache_effective: bool | None = None

    async def __aenter__(self) -> Self:
        cfg = self.config
        if not cfg.connect_url and not cfg.model:
            raise TuitellaError(
                "BACKEND_UNREACHABLE",
                "Neither --connect nor --model was provided",
                "Pass `--model <gguf> --mmproj <mmproj>` to launch llama-server, or `--connect http://127.0.0.1:8090`.",
            )

        if cfg.connect_url:
            base_url = cfg.connect_url.rstrip("/")
        else:
            if not shutil.which(cfg.llama_server):
                raise TuitellaError(
                    "BACKEND_UNREACHABLE",
                    f"llama-server binary not found: {cfg.llama_server}",
                    "Install llama.cpp (`brew install llama.cpp`) or pass `--llama-server /path/to/llama-server`.",
                )
            if not cfg.mmproj:
                raise TuitellaError(
                    "VISION_UNSUPPORTED",
                    "Vision inference requires --mmproj when launching llama-server",
                    "Pass `--mmproj /path/to/mmproj.gguf` alongside `--model`.",
                )
            base_url = f"http://127.0.0.1:{cfg.backend_port}"

        settings = JevSettings(
            backend_url=base_url,
            backend_port=cfg.backend_port,
            llama_server=cfg.llama_server,
            model=cfg.model,
            mmproj=cfg.mmproj,
            n_slots=cfg.n_slots,
            n_ctx=cfg.n_ctx,
            n_gpu_layers=cfg.n_gpu_layers,
            startup_timeout=cfg.startup_timeout,
            request_timeout=cfg.request_timeout,
        )

        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(cfg.request_timeout, connect=10.0),
            trust_env=not _is_loopback(base_url),
        )
        backend = LlamaClient(self._http)

        try:
            if not cfg.connect_url:
                self._process = _spawn_backend(settings, cfg.extra_server_args)
                try:
                    await wait_ready(backend, self._process, settings.startup_timeout)
                except (RuntimeError, TimeoutError) as exc:
                    raise TuitellaError(
                        "BACKEND_UNREACHABLE",
                        f"Managed llama-server failed to start: {exc}",
                        "Verify --model and --mmproj paths, port availability, and GPU availability.",
                    ) from exc
            elif not await backend.health():
                raise TuitellaError(
                    "BACKEND_UNREACHABLE",
                    f"llama-server is not reachable at {base_url}",
                    f"Start llama-server on {base_url} or launch via `--model <gguf> --mmproj <mmproj>`.",
                )

            props = await backend.props()
            if not props.vision:
                raise TuitellaError(
                    "VISION_UNSUPPORTED",
                    f"Connected llama-server at {base_url} does not have vision enabled",
                    "Restart llama-server with `--mmproj <path-to-mmproj.gguf>`.",
                )

            labels = await backend.verify_labels()
            compiler = PromptCompiler(labels)
            token_ids = (
                await backend.supports_token_ids(labels[0][1])
                if settings.token_ids_readout and labels
                else False
            )
            self.props = props
            self._service = EvaluationService(
                settings=settings,
                compiler=compiler,
                backend=backend,
                props=props,
                token_ids=token_ids,
            )
            return self
        except Exception:
            await self.__aexit__(None, None, None)
            raise

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._process is not None:
            stop_backend(self._process)
            self._process = None
        self._service = None

    async def _evaluate_location(
        self,
        jpeg_bytes: bytes,
        question: LocationTextQuestion | BBoxQuestion,
        *,
        context_text: str | None = None,
    ) -> LocationTextAnswer | BBoxAnswer:
        assert self._http is not None
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        if isinstance(question, LocationTextQuestion):
            prompt_text = (
                f"{question.instructions}\n"
                "Answer concisely in under 12 words describing where it is in the frame "
                "(e.g. 'left side', 'bottom right', 'center', or 'none' if absent)."
            )
            schema = {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
                "additionalProperties": False,
            }
            max_tokens = 40
        else:
            prompt_text = (
                f"{question.instructions}\n"
                "Return JSON with found (boolean) and normalized bounding box coordinates "
                "x1, y1, x2, y2 on a 0 to 1000 scale (origin top-left). If not visible, set found=false and zeros."
            )
            schema = {
                "type": "object",
                "properties": {
                    "found": {"type": "boolean"},
                    "x1": {"type": "number"},
                    "y1": {"type": "number"},
                    "x2": {"type": "number"},
                    "y2": {"type": "number"},
                },
                "required": ["found", "x1", "y1", "x2", "y2"],
                "additionalProperties": False,
            }
            max_tokens = 64

        if context_text:
            prompt_text = f"{context_text}\n\n{prompt_text}"

        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "location_response", "strict": True, "schema": schema},
            },
        }
        try:
            resp = await self._http.post("/v1/chat/completions", json=body)
            resp.raise_for_status()
            payload = resp.json()
            raw = str(payload["choices"][0]["message"]["content"]).strip()
            parsed = json.loads(raw)
        except Exception as exc:
            raise TuitellaError(
                "EVALUATION_FAILED",
                f"Location generation failed: {exc}",
                "Check llama-server /v1/chat/completions support and logs.",
            ) from exc

        if isinstance(question, LocationTextQuestion):
            return LocationTextAnswer(value=str(parsed.get("location", "")).strip())
        found = bool(parsed.get("found", False))
        bbox = (
            normalize_bbox(parsed["x1"], parsed["y1"], parsed["x2"], parsed["y2"])
            if found
            else None
        )
        return BBoxAnswer(found=(found and bbox is not None), bbox=bbox, raw=raw)

    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome:
        if self._service is None or self._http is None:
            raise TuitellaError(
                "BACKEND_UNREACHABLE",
                "Engine is not started",
                "Use `async with LlamaJevEngine(config):` before evaluating frames.",
            )
        jev_qs = {
            qid: q
            for qid, q in question_set.questions.items()
            if not isinstance(q, (LocationTextQuestion, BBoxQuestion))
        }
        loc_qs = {
            qid: q
            for qid, q in question_set.questions.items()
            if isinstance(q, (LocationTextQuestion, BBoxQuestion))
        }

        t0 = time.perf_counter()
        answers: dict[str, TypedAnswer] = {}
        prefill_ms = 0.0
        branches_ms = 0.0

        if jev_qs:
            jev_set = QuestionSet(questions=jev_qs)
            req = to_jev_request(
                jev_set,
                jpeg_bytes,
                model=self._service.settings.model_alias,
                context_text=context_text,
            )
            skip_warmup = len(jev_qs) == 1 or self._prefix_cache_effective is False
            try:
                if skip_warmup:
                    resp = await self._evaluate_jev_direct(req)
                    answers.update(from_jev_response(jev_set, resp))
                else:
                    evaluation = await self._service.evaluate(req)
                    if len(jev_qs) > 1 and self._prefix_cache_effective is None:
                        self._prefix_cache_effective = evaluation.cached_tokens > 0
                    answers.update(from_jev_response(jev_set, evaluation.response))
                    prefill_ms = evaluation.prefill_ms
                    branches_ms = evaluation.branches_ms
            except (RequestError, BackendError) as exc:
                raise TuitellaError(
                    "EVALUATION_FAILED",
                    f"Frame evaluation failed ({exc.code}): {exc}",
                    "Check llama-server logs and image/question limits.",
                ) from exc

        for qid, q in loc_qs.items():
            answers[qid] = await self._evaluate_location(jpeg_bytes, q, context_text=context_text)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EvalOutcome(
            answers=answers,
            latency_ms=round(elapsed_ms, 2),
            prefill_ms=round(prefill_ms, 2),
            branches_ms=round(branches_ms, 2),
        )

    async def _evaluate_jev_direct(self, request) -> SystemOneResponse:
        """Run llamajev branches without the N+1 warm-up call (used when N=1 or cache is ineffective)."""
        assert self._service is not None
        svc = self._service
        messages, images, marker = build_messages(
            request,
            svc.props.vision,
            max_images=svc.settings.max_images,
            max_image_bytes=svc.settings.max_image_bytes,
            max_image_pixels=svc.settings.max_image_pixels,
            max_total_image_pixels=svc.settings.max_total_image_pixels,
        )
        rendered = await svc.backend.apply_template(messages)
        prepared = svc.compiler.compile(request, rendered, marker, images)
        slot = await svc.slots.acquire() if svc.slots else None
        try:
            results, _retries, _retry_cached, retry_input = await svc._branches(
                prepared.prefix, prepared.branches, prepared.images, slot
            )
        finally:
            if svc.slots and slot is not None:
                svc.slots.release(slot)
        decoded = {}
        input_tokens = retry_input
        for branch, gen in results:
            logprobs = [gen.logprobs[tid] for tid in branch.label_ids]
            decoded[branch.question_id] = score_branch(branch, logprobs, svc.settings.temperature)
            input_tokens += gen.total_prompt_tokens
        return SystemOneResponse(
            model=request.model,
            answers=decoded,
            usage=Usage(input_tokens=input_tokens, output_tokens=len(results)),
        )
