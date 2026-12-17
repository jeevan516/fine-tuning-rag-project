"""Lazy, single-flight model host for the web app.

* Nothing heavy is imported or loaded until the first live question (``/healthz`` stays cheap).
* Retrieval (MiniLM + Qdrant) and generation (SmolLM2 + LoRA) load separately; the generator loads
  only when a question passes the gate and a model answer is actually needed.
* rag-base and rag-lora share ONE set of weights (adapter switched off for the baseline), so the
  container needs one 135M model in memory, not two.
* One generation at a time; a second request is refused politely instead of queueing CPU work.
* Everything unloads after ``idle_seconds`` without use, so an idle container gives its RAM back.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from .config import Settings
from .gate import Gate
from .models import Answer, Decision, SearchHit, SystemName
from .pipeline import answer_with_evidence
from .retrieval import Retriever

log = logging.getLogger("twin-desk")


class Busy(RuntimeError):
    """Another generation is already running."""


class RateLimited(RuntimeError):
    def __init__(self, retry_after: int) -> None:
        super().__init__("too many live requests")
        self.retry_after = retry_after


class RateLimiter:
    """Sliding window: at most ``limit`` requests per ``window`` seconds (all callers together)."""

    def __init__(
        self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic
    ):
        self.limit, self.window, self._clock = limit, window, clock
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def check(self) -> None:
        now = self._clock()
        with self._lock:
            while self._hits and now - self._hits[0] >= self.window:
                self._hits.popleft()
            if len(self._hits) >= self.limit:
                raise RateLimited(max(1, int(self.window - (now - self._hits[0])) + 1))
            self._hits.append(now)


def default_retriever_factory(settings: Settings) -> Retriever:
    return Retriever(settings, gate=Gate.from_decision_file(settings.decision_file))


def default_generator_factory(settings: Settings) -> Any:
    from .generation import LocalModelGenerator

    return LocalModelGenerator(settings, use_adapter=True)


class ModelHost:
    def __init__(
        self,
        settings: Settings,
        retriever_factory: Callable[[Settings], Retriever] = default_retriever_factory,
        generator_factory: Callable[[Settings], Any] = default_generator_factory,
        idle_seconds: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._retriever_factory = retriever_factory
        self._generator_factory = generator_factory
        self.idle_seconds = idle_seconds
        self._clock = clock
        self._retriever: Retriever | None = None
        self._generator: Any = None
        self._load_lock = threading.Lock()
        self._retrieve_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._phase = "idle"
        self._last_used = clock()
        self.loads = 0
        self.unloads = 0

    # -- gate facts and labels (no model needed) ----------------------------------------
    @property
    def gate_dense_min(self) -> float:
        return self._gate_values()[0]

    @property
    def gate_lexical_min(self) -> float:
        return self._gate_values()[1]

    def _gate_values(self) -> tuple[float, float]:
        gate = Gate.from_decision_file(self.settings.decision_file)
        return gate.dense_min, gate.lexical_min

    def label_for(self, system: str) -> str:
        suffix = "LoRA adapter" if system == "rag-lora" else "unchanged base model"
        return f"{self.settings.base_model} with {suffix}"

    # -- state ---------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "phase": self._phase,
            "retriever_loaded": self._retriever is not None,
            "generator_loaded": self._generator is not None,
            "idle_unload_seconds": self.idle_seconds,
            "idle_for_seconds": round(self._clock() - self._last_used, 1),
        }

    def _touch(self) -> None:
        self._last_used = self._clock()

    def _ensure_retriever(self) -> Retriever:
        with self._load_lock:
            if self._retriever is None:
                self._phase = "loading-retriever"
                try:
                    self._retriever = self._retriever_factory(self.settings)
                    self.loads += 1
                finally:
                    self._phase = "idle"
            return self._retriever

    def _ensure_generator(self) -> Any:
        with self._load_lock:
            if self._generator is None:
                self._phase = "loading-model"
                try:
                    self._generator = self._generator_factory(self.settings)
                finally:
                    self._phase = "idle"
            return self._generator

    # -- requests ------------------------------------------------------------------------
    def evidence(self, question: str) -> tuple[list[SearchHit], Decision, float]:
        retriever = self._ensure_retriever()
        started = time.perf_counter()
        with self._retrieve_lock:
            hits, decision = retriever.retrieve(question)
        self._touch()
        return hits, decision, time.perf_counter() - started

    def answer(self, system: SystemName, question: str) -> Answer:
        """rag-base or rag-lora on the shared evidence; raises Busy when a generation is running."""
        if system not in ("rag-base", "rag-lora"):
            raise ValueError(f"unknown system {system!r}")
        hits, decision, _ = self.evidence(question)
        if not decision.answerable:  # the shared gate decides; no model is needed or loaded
            return answer_with_evidence(system, question, hits, decision, _NoModel())
        if not self._gen_lock.acquire(blocking=False):
            raise Busy("another answer is being generated")
        try:
            generator = self._ensure_generator()
            view = generator.view(adapter_enabled=system == "rag-lora")
            self._phase = "generating"
            return answer_with_evidence(system, question, hits, decision, view)
        finally:
            self._phase = "idle"
            self._touch()
            self._gen_lock.release()

    # -- idle unload ---------------------------------------------------------------------
    def unload_if_idle(self) -> bool:
        if self._retriever is None and self._generator is None:
            return False
        if self._clock() - self._last_used < self.idle_seconds:
            return False
        if not self._gen_lock.acquire(blocking=False):
            return False
        try:
            with self._load_lock:
                self._retriever = None
                self._generator = None
                self.unloads += 1
        finally:
            self._gen_lock.release()
        gc.collect()
        _release_memory()
        log.info("models unloaded after %.0fs idle", self.idle_seconds)
        return True

    def start_idle_watcher(self, interval: float = 15.0) -> threading.Thread:
        def loop() -> None:
            while True:
                time.sleep(interval)
                try:
                    self.unload_if_idle()
                except Exception:  # never let the watcher die
                    log.exception("idle watcher")

        thread = threading.Thread(target=loop, name="idle-watcher", daemon=True)
        thread.start()
        return thread


class _NoModel:
    label = "no model (gate abstained)"

    def generate(self, question, hits):  # pragma: no cover - never reached on abstain
        raise AssertionError("generation must not run when the gate abstains")


def _release_memory() -> None:
    """Hand freed heap back to the OS on glibc (no-op elsewhere)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
