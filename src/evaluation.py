"""Shared held-out benchmark: retrieval once, answer quality per system, deterministic rubric.

Rubric (all deterministic, lexical, no model involved):

* recall@k        supported cases: share of ``expected_sources`` present in the retrieved set.
* MRR             supported cases: 1 / rank of the first expected source (0 if absent).
* coverage        share of ``required_terms`` found as whole terms (case-insensitive) in the answer.
                  ``coverage`` scores the answer actually served (rejected / abstained = 0);
                  ``raw_coverage`` scores the model's raw text before citation rejection, so a gain in
                  citation format is not mistaken for a gain in content. Supported cases only.
* faithfulness    supported case: answered AND cites >= 1 expected source AND no forbidden term.
                  unsupported case: abstained. A citation/forbidden-term proxy, not a semantic judge.
* style           mean of three checks on the served text: first sentence <= 25 words, whole answer
                  <= 60 words, no hedge phrase. Gate abstentions score 1 (they follow the fallback
                  instruction); rejected answers score 0 (nothing usable was served).
                  ``raw_style`` applies the same checks to the raw model text.
* decision        supported -> status answered; unsupported -> status abstained. It does not say the
                  answer was correct. base-only never abstains.
* latency         retrieval + generation seconds per answer (retrieval is shared and counted for RAG).
"""

from __future__ import annotations

import re
import statistics
import time
from collections.abc import Callable, Sequence

from .gate import Gate
from .generation import Generator
from .models import Answer, EvaluationCase, SystemName
from .pipeline import answer_with_evidence
from .prompts import evidence_text
from .resources import peak_rss_mb
from .retrieval import Retriever

HEDGES = re.compile(
    r"\b(perhaps|maybe|might|possibly|several possible|it depends|i think|i believe|not sure)\b",
    re.I,
)
MAX_FIRST_SENTENCE_WORDS = 25
MAX_WORDS = 60


def has_term(term: str, text: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])"
    return re.search(pattern, " ".join(text.lower().split())) is not None


def coverage(terms: Sequence[str], text: str) -> float:
    return sum(has_term(t, text) for t in terms) / len(terms) if terms else 1.0


def style_checks(text: str) -> dict[str, bool]:
    body = re.sub(r"\[[^\[\]]*\]", "", text).strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if s]
    first = sentences[0] if sentences else ""
    return {
        "first_sentence_short": 0 < len(first.split()) <= MAX_FIRST_SENTENCE_WORDS,
        "concise": 0 < len(body.split()) <= MAX_WORDS,
        "no_hedge": HEDGES.search(body) is None,
    }


def style_score(text: str) -> float:
    checks = style_checks(text)
    return sum(checks.values()) / len(checks)


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def retrieval_row(case: EvaluationCase, hits, decision, seconds: float) -> dict:
    retrieved = list(dict.fromkeys(h.document_id for h in hits))
    ranks = [retrieved.index(s) + 1 for s in case.expected_sources if s in retrieved]
    return {
        "id": case.id,
        "question": case.question,
        "should_abstain": case.should_abstain,
        "expected_sources": case.expected_sources,
        "retrieved": [
            {
                "chunk_id": h.chunk_id,
                "document_id": h.document_id,
                "position": h.position,
                "score": round(h.score, 4),
                "lexical": round(h.lexical, 4),
            }
            for h in hits
        ],
        "retrieved_sources": retrieved,
        "recall": (
            None
            if case.should_abstain
            else sum(s in retrieved for s in case.expected_sources) / len(case.expected_sources)
        ),
        "first_relevant_rank": min(ranks) if ranks else None,
        "rr": None if case.should_abstain else (1 / min(ranks) if ranks else 0.0),
        "top_score": round(decision.top_score, 4),
        "lexical_support": round(decision.lexical_support, 4),
        "gate_answerable": decision.answerable,
        "gate_reason": decision.reason,
        "retrieval_seconds": round(seconds, 4),
    }


def answer_row(case: EvaluationCase, answer: Answer, retrieval_seconds: float, rag: bool) -> dict:
    served = answer.answer if answer.status == "answered" else ""
    raw = answer.raw_answer or ""
    forbidden = [t for t in case.forbidden_terms if has_term(t, raw)]
    cites_expected = bool(set(answer.citations) & set(case.expected_sources))
    if case.should_abstain:
        faithful = answer.status == "abstained"
        decision_ok = answer.status == "abstained"
        cov = raw_cov = None
    else:
        decision_ok = answer.status == "answered"
        faithful = answer.status == "answered" and cites_expected and not forbidden
        cov = coverage(case.required_terms, served) if served else 0.0
        raw_cov = coverage(case.required_terms, raw) if raw else 0.0
    if answer.status == "rejected":
        style = 0.0
    elif answer.status == "abstained" and not raw:
        style = 1.0
    else:
        style = style_score(raw or answer.answer)
    return {
        "id": case.id,
        "system": answer.system,
        "status": answer.status,
        "reason": answer.reason,
        "answer": answer.answer,
        "raw_answer": answer.raw_answer,
        "citations": answer.citations,
        "coverage": cov,
        "raw_coverage": raw_cov,
        "forbidden_hits": forbidden,
        "cites_expected_source": cites_expected,
        "faithful": faithful,
        "style": style,
        "raw_style": style_score(raw) if raw else None,
        "decision_correct": decision_ok,
        "generation_seconds": round(answer.generation_seconds, 3),
        "latency_seconds": round(
            answer.generation_seconds + (retrieval_seconds if rag else 0.0), 3
        ),
    }


def aggregate(rows: list[dict], cases: list[EvaluationCase]) -> dict:
    supported = [r for r, c in zip(rows, cases, strict=True) if not c.should_abstain]
    unsupported = [r for r, c in zip(rows, cases, strict=True) if c.should_abstain]
    answered_supported = [r for r in supported if r["status"] == "answered"]
    lat = sorted(r["latency_seconds"] for r in rows)
    gen = sorted(r["generation_seconds"] for r in rows)
    return {
        "coverage": mean([r["coverage"] for r in supported]),
        "raw_coverage": mean([r["raw_coverage"] for r in supported]),
        "faithfulness": mean([float(r["faithful"]) for r in rows]),
        "faithful_when_answered": (
            mean([float(r["faithful"]) for r in answered_supported]) if answered_supported else None
        ),
        "style": mean([r["style"] for r in rows]),
        "raw_style": mean([r["raw_style"] for r in rows if r["raw_style"] is not None]),
        "decision_accuracy": mean([float(r["decision_correct"]) for r in rows]),
        "supported_answered": f"{len(answered_supported)}/{len(supported)}",
        "unsupported_abstained": f"{sum(r['status'] == 'abstained' for r in unsupported)}/{len(unsupported)}",
        "status_counts": {
            s: sum(r["status"] == s for r in rows) for s in ("answered", "abstained", "rejected")
        },
        "mean_latency_seconds": mean(lat),
        "p95_latency_seconds": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else 0.0,
        "mean_generation_seconds": mean(gen),
    }


def run_benchmark(
    retriever: Retriever,
    generators: dict[SystemName, Callable[[], Generator]],
    cases: list[EvaluationCase],
    judge=None,
) -> dict:
    """Retrieve once per case; run each system on the identical evidence. Generators load lazily."""
    gate: Gate | None = retriever.gate
    assert gate is not None
    shared = []
    for case in cases:
        started = time.perf_counter()
        hits, decision = retriever.retrieve(case.question)
        shared.append((hits, decision, time.perf_counter() - started))
    retrieval_rows = [retrieval_row(c, h, d, s) for c, (h, d, s) in zip(cases, shared, strict=True)]
    supported_rows = [r for r in retrieval_rows if not r["should_abstain"]]
    retrieval = {
        "top_k": retriever.settings.top_k,
        "recall_at_k": mean([r["recall"] for r in supported_rows]),
        "mrr": mean([r["rr"] for r in supported_rows]),
        "gate_supported_passed": sum(r["gate_answerable"] for r in supported_rows),
        "gate_supported_total": len(supported_rows),
        "gate_unsupported_abstained": sum(
            not r["gate_answerable"] for r in retrieval_rows if r["should_abstain"]
        ),
        "gate_unsupported_total": sum(r["should_abstain"] for r in retrieval_rows),
        "rows": retrieval_rows,
    }
    systems: dict[str, dict] = {}
    for name, factory in generators.items():
        generator = factory()
        rss_after_load = peak_rss_mb()
        rows = []
        for case, (hits, decision, seconds) in zip(cases, shared, strict=True):
            if name == "base-only":
                answer = answer_with_evidence(name, case.question, [], None, generator)
            else:
                answer = answer_with_evidence(name, case.question, hits, decision, generator)
            rows.append(answer_row(case, answer, seconds, rag=name != "base-only"))
        systems[name] = {
            "generator": generator.label,
            "rows": rows,
            "aggregate": aggregate(rows, cases),
            "peak_rss_mb_after_run": peak_rss_mb(),
            "peak_rss_mb_after_load": rss_after_load,
        }
    trace = {"retrieval": retrieval, "systems": systems}
    if judge is not None:
        contexts = [evidence_text(hits) for hits, _d, _s in shared]
        trace["judge"] = judge.run(cases, contexts, systems)
    return trace


def build_config(settings, validated, training_summary: dict | None, gate_record: dict) -> dict:
    """Everything needed to reproduce and to describe the run (goes into the trace and the report)."""
    return {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "embedding": {"model": settings.embedding_model, "revision": settings.embedding_revision},
        "vector_db": "Qdrant local mode, cosine distance",
        "chunking": "one chunk per Markdown paragraph (windows of 90 words, 15 overlap, only for longer paragraphs)",
        "top_k": settings.top_k,
        "gate": {
            "dense_min": gate_record["dense_min"],
            "lexical_min": gate_record["lexical_min"],
            "rule": gate_record["rule"],
            "calibration_sha256": gate_record["calibration_sha256"],
        },
        "max_sequence_length": settings.max_sequence_length,
        "max_new_tokens": settings.max_new_tokens,
        "decoding": "greedy (do_sample=False)",
        "adapter_path": str(settings.adapter_path.relative_to(settings.root))
        if settings.adapter_path.is_relative_to(settings.root)
        else str(settings.adapter_path),
        "data": validated.report.model_dump(),
        "n_cases": len(validated.cases),
    }
