"""Choose the answerability thresholds on data/calibration/questions.json ONLY, then freeze them.

Rule (written down before any evaluation case is scored; evaluation cases are never read here):

1. For every calibration question take the two signals the gate sees: the best cosine and the best
   lexical support among the top-k chunks.
2. Sweep ``dense_min`` x ``lexical_min``. A pair is scored by decision accuracy (supported -> answer,
   unsupported -> abstain).
3. Among the pairs with the highest accuracy pick the one with the widest *margin*: the smallest
   distance by which any calibration question clears the decision (a supported question must clear
   both thresholds, an unsupported one must miss at least one), measured per signal in its own units.
   Ties: the lower dense_min, then the lower lexical_min (prefer answering over abstaining).
4. Write the pair, the per-question signals and the SHA-256 of the calibration file to
   ``reports/gate_decision.json``. ``calibrate --check`` re-scores the frozen pair and fails if the
   calibration file changed or accuracy dropped.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from .config import Settings
from .data import load_calibration, sha256_bytes
from .gate import Gate
from .retrieval import Retriever

DENSE_GRID = [round(float(x), 2) for x in np.arange(0.10, 0.801, 0.01)]
LEXICAL_GRID = [round(float(x), 2) for x in np.arange(0.00, 1.001, 0.01)]

RULE = (
    "Highest calibration decision accuracy over a dense_min x lexical_min grid; ties broken by the "
    "widest margin (smallest distance of any calibration question to its decision boundary, per "
    "signal), then the lower dense_min, then the lower lexical_min. Only data/calibration/questions.json "
    "is scored."
)


@dataclass
class Signal:
    id: str
    question: str
    should_abstain: bool
    expected_sources: list[str]
    dense: float
    lexical: float
    top_source: str | None
    retrieved_sources: list[str]


def collect_signals(retriever: Retriever, settings: Settings) -> list[Signal]:
    rows = []
    for q in load_calibration(settings.calibration_file):
        hits = retriever.search(q.question)
        rows.append(
            Signal(
                id=q.id,
                question=q.question,
                should_abstain=q.should_abstain,
                expected_sources=q.expected_sources,
                dense=max((h.score for h in hits), default=0.0),
                lexical=max((h.lexical for h in hits), default=0.0),
                top_source=hits[0].document_id if hits else None,
                retrieved_sources=list(dict.fromkeys(h.document_id for h in hits)),
            )
        )
    return rows


def accuracy(rows: list[Signal], dense_min: float, lexical_min: float) -> float:
    ok = sum(
        ((r.dense >= dense_min and r.lexical >= lexical_min) == (not r.should_abstain))
        for r in rows
    )
    return ok / len(rows)


def margin(rows: list[Signal], dense_min: float, lexical_min: float) -> float:
    worst = float("inf")
    for r in rows:
        d, lx = r.dense - dense_min, r.lexical - lexical_min
        value = min(d, lx) if not r.should_abstain else max(-d, -lx)
        worst = min(worst, value)
    return worst


def choose(rows: list[Signal]) -> dict:
    best = None
    for dense_min in DENSE_GRID:
        for lexical_min in LEXICAL_GRID:
            acc = accuracy(rows, dense_min, lexical_min)
            key = (
                -round(acc, 6),
                -round(margin(rows, dense_min, lexical_min), 6),
                dense_min,
                lexical_min,
            )
            if best is None or key < best[0]:
                best = (key, dense_min, lexical_min, acc)
    assert best is not None
    _key, dense_min, lexical_min, acc = best
    return {
        "dense_min": dense_min,
        "lexical_min": lexical_min,
        "accuracy": acc,
        "margin": round(margin(rows, dense_min, lexical_min), 4),
    }


def single_signal_study(rows: list[Signal]) -> dict:
    """What each signal can do alone: best accuracy and whether the groups overlap."""
    out = {}
    for name in ("dense", "lexical"):
        sup = [getattr(r, name) for r in rows if not r.should_abstain]
        uns = [getattr(r, name) for r in rows if r.should_abstain]
        grid = DENSE_GRID if name == "dense" else LEXICAL_GRID
        accs = []
        for t in grid:
            ok = sum((getattr(r, name) >= t) == (not r.should_abstain) for r in rows)
            accs.append((ok / len(rows), t))
        best_acc = max(a for a, _ in accs)
        out[name] = {
            "weakest_supported": round(min(sup), 4),
            "strongest_unsupported": round(max(uns), 4),
            "gap": round(min(sup) - max(uns), 4),
            "separates": max(uns) < min(sup),
            "best_single_threshold_accuracy": round(best_acc, 4),
            "best_single_thresholds": [t for a, t in accs if a == best_acc][:1]
            + [t for a, t in accs if a == best_acc][-1:],
        }
    return out


def calibrate(retriever: Retriever, settings: Settings, freeze: bool = False) -> dict:
    rows = collect_signals(retriever, settings)
    pick = choose(rows)
    k = settings.top_k
    supported = [r for r in rows if not r.should_abstain]
    recall = sum(bool(set(r.expected_sources) & set(r.retrieved_sources)) for r in supported) / len(
        supported
    )
    record = {
        "rule": RULE,
        "top_k": k,
        "dense_min": pick["dense_min"],
        "lexical_min": pick["lexical_min"],
        "calibration_accuracy": round(pick["accuracy"], 4),
        "calibration_margin": pick["margin"],
        "calibration_recall_at_k": round(recall, 4),
        "single_signal_study": single_signal_study(rows),
        "calibration_sha256": sha256_bytes(settings.calibration_file.read_bytes()),
        "embedding": {"model": settings.embedding_model, "revision": settings.embedding_revision},
        "questions": [
            {
                **{k_: v for k_, v in asdict(r).items() if k_ not in ("question",)},
                "dense": round(r.dense, 4),
                "lexical": round(r.lexical, 4),
                "passes_gate": r.dense >= pick["dense_min"] and r.lexical >= pick["lexical_min"],
            }
            for r in rows
        ],
    }
    if freeze:
        settings.decision_file.parent.mkdir(parents=True, exist_ok=True)
        settings.decision_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def check_frozen(retriever: Retriever, settings: Settings) -> dict:
    """Regression gate: frozen thresholds on an unchanged calibration set must keep their accuracy."""
    frozen = json.loads(settings.decision_file.read_text("utf-8"))
    sha = sha256_bytes(settings.calibration_file.read_bytes())
    if sha != frozen["calibration_sha256"]:
        raise ValueError("calibration file changed since freezing; re-run calibrate --freeze")
    if frozen["embedding"] != {
        "model": settings.embedding_model,
        "revision": settings.embedding_revision,
    }:
        raise ValueError("embedding model/revision changed since freezing")
    gate = Gate.from_decision_file(settings.decision_file)
    rows = collect_signals(retriever, settings)
    acc = accuracy(rows, gate.dense_min, gate.lexical_min)
    if acc + 1e-9 < frozen["calibration_accuracy"]:
        raise ValueError(
            f"calibration accuracy dropped: {acc:.3f} < {frozen['calibration_accuracy']}"
        )
    return {"accuracy": acc, "frozen_accuracy": frozen["calibration_accuracy"]}


def to_markdown(record: dict) -> str:
    lines = [
        "# Answerability gate calibration",
        "",
        f"Rule: {record['rule']}",
        "",
        f"- Frozen `dense_min`: **{record['dense_min']}**, `lexical_min`: **{record['lexical_min']}**"
        f" (top_k {record['top_k']})",
        f"- Calibration decision accuracy: {record['calibration_accuracy']:.3f}, margin "
        f"{record['calibration_margin']:+.3f}, recall@k {record['calibration_recall_at_k']:.3f}",
        f"- Calibration file SHA-256: `{record['calibration_sha256']}`",
        "",
        "## Each signal alone",
        "",
        "| Signal | Weakest supported | Strongest unsupported | Gap | Separates? | Best single-threshold accuracy |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for name, s in record["single_signal_study"].items():
        lines.append(
            f"| {name} | {s['weakest_supported']:.3f} | {s['strongest_unsupported']:.3f} | "
            f"{s['gap']:+.3f} | {'yes' if s['separates'] else 'no'} | "
            f"{s['best_single_threshold_accuracy']:.3f} |"
        )
    lines += [
        "",
        "## Calibration questions",
        "",
        "| ID | Should abstain | Cosine | Lexical | Passes gate |",
        "|---|---|---:|---:|---|",
    ]
    for q in record["questions"]:
        lines.append(
            f"| {q['id']} | {'yes' if q['should_abstain'] else 'no'} | {q['dense']:.3f} | "
            f"{q['lexical']:.3f} | {'yes' if q['passes_gate'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"
