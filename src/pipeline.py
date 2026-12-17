"""Comparable answer paths: identical evidence and prompt, only the loaded adapter differs.

Statuses exposed to callers:

* ``answered``  - passed the evidence gate and every citation is a retrieved source;
* ``abstained`` - the shared gate found insufficient evidence (no generation happens), or the model
                  itself replied with the fallback text;
* ``rejected``  - the model answered but cited nothing, or cited a source that was not retrieved.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from .generation import Generator
from .models import Answer, Decision, SearchHit, SystemName
from .prompts import FALLBACK_ANSWER

CITATION = re.compile(r"\[([^\[\]]*)\]")


def citations_in(answer: str) -> list[str]:
    """Ordered unique ids found in square brackets."""
    return list(dict.fromkeys(c.strip() for c in CITATION.findall(answer)))


def check_citations(answer: str, hits: Sequence[SearchHit]) -> tuple[bool, str]:
    """A valid answer has text, at least one citation, and only retrieved source ids."""
    cited = citations_in(answer)
    retrieved = {h.document_id for h in hits}
    if not CITATION.sub("", answer).strip():
        return False, "answer has no text besides citations"
    if not cited:
        return False, "no citation"
    unknown = [c for c in cited if c not in retrieved]
    if unknown:
        return False, f"citation not in retrieved evidence: {unknown}"
    return True, "ok"


def is_fallback(answer: str) -> bool:
    return answer.strip().lower().rstrip(".") == FALLBACK_ANSWER.lower().rstrip(".")


def answer_with_evidence(
    system: SystemName,
    question: str,
    hits: Sequence[SearchHit],
    decision: Decision | None,
    generator: Generator,
) -> Answer:
    """Run one system on already-retrieved evidence (shared across systems by the caller)."""
    base = {
        "system": system,
        "question": question,
        "retrieved_sources": list(dict.fromkeys(h.document_id for h in hits)),
        "top_score": decision.top_score if decision else None,
        "lexical_support": decision.lexical_support if decision else None,
        "reason": decision.reason if decision else "no retrieval (base model only)",
    }
    if decision is not None and not decision.answerable:
        return Answer(answer=FALLBACK_ANSWER, status="abstained", **base)
    started = time.perf_counter()
    raw = generator.generate(question, hits)
    seconds = time.perf_counter() - started
    common = base | {"raw_answer": raw, "generation_seconds": seconds}
    if decision is None:  # base-only has no evidence to cite, so no citation check applies
        return Answer(answer=raw, status="answered", citations=citations_in(raw), **common)
    if is_fallback(raw):
        return Answer(
            answer=FALLBACK_ANSWER,
            status="abstained",
            **(common | {"reason": "model replied with the fallback text"}),
        )
    ok, why = check_citations(raw, hits)
    if not ok:
        return Answer(
            answer=FALLBACK_ANSWER,
            status="rejected",
            citations=citations_in(raw),
            **(common | {"reason": why}),
        )
    return Answer(answer=raw, status="answered", citations=citations_in(raw), **common)
