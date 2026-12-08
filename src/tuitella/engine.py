"""In-process llamajev engine and llama-server lifecycle management."""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Protocol, Self

import httpx
from llamajev.backend import BackendError, LlamaClient, Props
from llamajev.config import Settings as JevSettings
from llamajev.prompts import PromptCompiler
from llamajev.runtime import start_backend, stop_backend, wait_ready
from llamajev.service import EvaluationService, RequestError

from .errors import TuitellaError
from .questions import QuestionSet, TypedAnswer, from_jev_response, to_jev_request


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


def _is_loopback(url: str) -> bool:
    try:
        host = (httpx.URL(url).host or "").lower()
    except httpx.InvalidURL:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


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
                self._process = start_backend(settings)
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

    async def evaluate_frame(
        self,
        jpeg_bytes: bytes,
        question_set: QuestionSet,
        *,
        context_text: str | None = None,
    ) -> EvalOutcome:
        if self._service is None:
            raise TuitellaError(
                "BACKEND_UNREACHABLE",
                "Engine is not started",
                "Use `async with LlamaJevEngine(config):` before evaluating frames.",
            )
        req = to_jev_request(
            question_set,
            jpeg_bytes,
            model=self._service.settings.model_alias,
            context_text=context_text,
        )
        t0 = time.perf_counter()
        try:
            evaluation = await self._service.evaluate(req)
        except (RequestError, BackendError) as exc:
            raise TuitellaError(
                "EVALUATION_FAILED",
                f"Frame evaluation failed ({exc.code}): {exc}",
                "Check llama-server logs and image/question limits.",
            ) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        answers = from_jev_response(question_set, evaluation.response)
        return EvalOutcome(
            answers=answers,
            latency_ms=round(elapsed_ms, 2),
            prefill_ms=round(evaluation.prefill_ms, 2),
            branches_ms=round(evaluation.branches_ms, 2),
        )
