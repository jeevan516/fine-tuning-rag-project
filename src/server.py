"""Twin Desk: FastAPI app. One page, a small JSON API, /healthz and /metrics.

Live asks are three small calls so the page can show progress: ``/api/evidence`` (retrieval + gate),
then ``/api/answer`` once per system. Model output is returned as data and only ever rendered with
``textContent`` by the page.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import webdata
from .config import Settings
from .engine import Busy, ModelHost, RateLimited, RateLimiter
from .textclean import MAX_QUESTION_CHARS, clean_question

WEB = Path(__file__).resolve().parents[1] / "web"
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AnswerBody(AskBody):
    system: str = Field(pattern=r"^rag-(base|lora)$")


def create_app(
    settings: Settings | None = None,
    host: ModelHost | None = None,
    rate_per_minute: int | None = None,
    start_watcher: bool = False,
) -> FastAPI:
    settings = settings or Settings.from_env()
    idle = float(os.getenv("TWIN_IDLE_SECONDS", "600"))
    host = host or ModelHost(settings, idle_seconds=idle)
    limiter = RateLimiter(rate_per_minute or int(os.getenv("TWIN_RATE_PER_MINUTE", "30")))
    started = time.time()
    counters: Counter[str] = Counter()
    lock = threading.Lock()
    app = FastAPI(title=webdata.APP_NAME, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.host = host
    if start_watcher:
        host.start_idle_watcher()

    def count(name: str) -> None:
        with lock:
            counters[name] += 1

    @app.middleware("http")
    async def headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    @lru_cache(maxsize=1)
    def benchmark_payload() -> dict[str, Any]:
        return webdata.benchmark(settings)

    def question_of(body: AskBody) -> str:
        question = clean_question(body.question)
        if len(question) < 3:
            raise HTTPException(422, "Type a question of at least 3 characters.")
        if len(question) > MAX_QUESTION_CHARS:
            raise HTTPException(
                422, f"Keep the question under {MAX_QUESTION_CHARS} characters ({len(question)})."
            )
        return question

    def guard() -> None:
        try:
            limiter.check()
        except RateLimited as error:
            count("rate_limited")
            raise HTTPException(
                429,
                f"Too many live questions; try again in {error.retry_after} s.",
                headers={"Retry-After": str(error.retry_after)},
            ) from error

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        # Cheap on purpose: never touches the models (the Prometheus probe and Docker call it).
        status = host.status()
        return {
            "status": "ok",
            "uptime_s": round(time.time() - started),
            "models_loaded": status["retriever_loaded"] or status["generator_loaded"],
        }

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        status = host.status()
        lines = [
            "# TYPE twin_desk_up gauge",
            "twin_desk_up 1",
            "# TYPE twin_desk_retriever_loaded gauge",
            f"twin_desk_retriever_loaded {int(status['retriever_loaded'])}",
            "# TYPE twin_desk_generator_loaded gauge",
            f"twin_desk_generator_loaded {int(status['generator_loaded'])}",
            "# TYPE twin_desk_requests_total counter",
        ]
        for name in ("evidence", "answer", "busy", "rate_limited", "error"):
            lines.append(f'twin_desk_requests_total{{kind="{name}"}} {counters[name]}')
        lines += [
            "# TYPE twin_desk_model_loads_total counter",
            f"twin_desk_model_loads_total {host.loads}",
            "# TYPE twin_desk_model_unloads_total counter",
            f"twin_desk_model_unloads_total {host.unloads}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/api/bootstrap")
    def bootstrap() -> dict[str, Any]:
        return webdata.bootstrap(settings, True, host.idle_seconds, MAX_QUESTION_CHARS)

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return host.status()

    @app.get("/api/benchmark")
    def benchmark() -> JSONResponse:
        try:
            return JSONResponse(benchmark_payload(), headers={"Cache-Control": "max-age=60"})
        except FileNotFoundError as error:
            raise HTTPException(503, "The benchmark files are missing.") from error

    @app.post("/api/evidence")
    def evidence(body: AskBody) -> dict[str, Any]:
        question = question_of(body)
        guard()
        count("evidence")
        try:
            hits, decision, seconds = host.evidence(question)
        except Exception as error:
            count("error")
            raise HTTPException(500, "Retrieval failed.") from error
        gate = webdata.serialize_gate(decision, host.gate_dense_min, host.gate_lexical_min)
        return {
            "question": question,
            "hits": [webdata.serialize_hit(h) for h in hits],
            "gate": gate,
            "seconds": round(seconds, 3),
        }

    @app.post("/api/answer")
    def answer(body: AnswerBody) -> dict[str, Any]:
        question = question_of(body)
        guard()
        count("answer")
        try:
            result = host.answer(body.system, question)  # type: ignore[arg-type]
        except Busy as error:
            count("busy")
            raise HTTPException(
                429,
                "Another answer is being generated. Wait a moment and ask again.",
                headers={"Retry-After": "10"},
            ) from error
        except ValueError as error:
            raise HTTPException(
                422, "That question plus the evidence is too long for the model's prompt."
            ) from error
        except Exception as error:
            count("error")
            raise HTTPException(500, "Generation failed.") from error
        return webdata.serialize_answer(result, host.label_for(body.system))

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB / "index.html", media_type="text/html")

    if WEB.exists():
        app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")
        app.mount("/js", StaticFiles(directory=WEB / "js"), name="js")
        app.mount("/css", StaticFiles(directory=WEB / "css"), name="css")

        @app.get("/favicon.svg")
        def favicon() -> FileResponse:
            return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")

    return app


def run() -> None:
    import uvicorn

    uvicorn.run(
        create_app(start_watcher=True),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8828")),
        log_level="info",
        server_header=False,
    )


# Module-level app for `uvicorn src.server:app`; built lazily so importing the module is free.
def __getattr__(name: str):
    if name == "app":
        return create_app(start_watcher=True)
    raise AttributeError(name)
