"""The shared answerability gate used by every RAG system.

A question is answerable only when BOTH signals reach their frozen thresholds:

* dense:   best cosine similarity among the top-k chunks >= ``dense_min`` (is anything on topic?)
* lexical: best idf-weighted term overlap among the top-k chunks >= ``lexical_min`` (does a chunk
           actually contain what is asked?)

Thresholds are chosen on the calibration set only (see ``calibration.py``) and frozen in
``reports/gate_decision.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .models import Decision, SearchHit


@dataclass(frozen=True)
class Gate:
    dense_min: float
    lexical_min: float

    def decide(self, hits: list[SearchHit]) -> Decision:
        if not hits:
            return Decision(
                answerable=False, top_score=0.0, lexical_support=0.0, reason="no chunks retrieved"
            )
        top = max(h.score for h in hits)
        lex = max(h.lexical for h in hits)
        if top < self.dense_min:
            reason = f"best cosine {top:.3f} < dense_min {self.dense_min:.2f}"
        elif lex < self.lexical_min:
            reason = f"lexical support {lex:.3f} < lexical_min {self.lexical_min:.2f}"
        else:
            reason = "evidence sufficient"
        return Decision(
            answerable=reason == "evidence sufficient",
            top_score=top,
            lexical_support=lex,
            reason=reason,
        )

    @classmethod
    def from_decision_file(cls, path: Path) -> Gate:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing: run `uv run python -m src calibrate --freeze` first"
            )
        data = json.loads(path.read_text("utf-8"))
        return cls(dense_min=float(data["dense_min"]), lexical_min=float(data["lexical_min"]))
