"""JSON payloads for the web app and the static demo, built from the stored benchmark files.

Everything here is torch-free and read-only: the Benchmark view and the recorded demo come from
``reports/evaluation_trace.json``, ``reports/gate_decision.json``, ``reports/evaluation_report.md`` and
the adapter's ``training_summary.json``; nothing is typed by hand.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .config import Settings
from .documents import chunk_documents, load_documents
from .models import Answer, Decision, SearchHit
from .prompts import FALLBACK_ANSWER

APP_NAME = "Twin Desk"
SYSTEMS = ("rag-base", "rag-lora")

# Chips on the Ask page: a mix of cases the adapter wins, loses to the citation check, and unsupported ones.
EXAMPLES = [
    {"question": "What is the usual standard shipping time?", "note": "adapter wins"},
    {
        "question": "Should a customer paste a passport scan into chat to recover an account?",
        "note": "adapter wins",
    },
    {
        "question": "A digital workshop starts in 12 hours. Can the customer still receive a refund?",
        "note": "both rejected",
    },
    {
        "question": "How frequently should updates be published during a confirmed outage?",
        "note": "both rejected",
    },
    {
        "question": "What compensation amount is guaranteed if express shipping arrives late?",
        "note": "unsupported, gate passes",
    },
    {"question": "Where can I find next week's cafeteria menu?", "note": "unsupported, gate stops"},
]


def serialize_hit(hit: SearchHit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "title": hit.title,
        "position": hit.position,
        "text": hit.text,
        "score": round(hit.score, 4),
        "lexical": round(hit.lexical, 4),
    }


def serialize_gate(decision: Decision, dense_min: float, lexical_min: float) -> dict[str, Any]:
    return {
        "answerable": decision.answerable,
        "reason": decision.reason,
        "dense": round(decision.top_score, 4),
        "lexical": round(decision.lexical_support, 4),
        "dense_min": dense_min,
        "lexical_min": lexical_min,
        "dense_ok": decision.top_score >= dense_min,
        "lexical_ok": decision.lexical_support >= lexical_min,
    }


def serialize_answer(answer: Answer, label: str) -> dict[str, Any]:
    rejected = answer.status == "rejected"
    return {
        "system": answer.system,
        "status": answer.status,
        "reason": answer.reason,
        "answer": answer.answer,
        # The model's own text is only exposed for rejected answers, and the page labels it "withheld".
        "withheld": answer.raw_answer if rejected else None,
        "citations": answer.citations,
        "seconds": round(answer.generation_seconds, 2),
        "model": label,
    }


def bootstrap(
    settings: Settings, live: bool, idle_seconds: float, max_chars: int
) -> dict[str, Any]:
    gate = json.loads(settings.decision_file.read_text("utf-8"))
    return {
        "app": APP_NAME,
        "live": live,
        "examples": EXAMPLES,
        "max_chars": max_chars,
        "idle_unload_seconds": idle_seconds,
        "gate": {"dense_min": gate["dense_min"], "lexical_min": gate["lexical_min"]},
        "models": {
            "generator": settings.base_model,
            "embedder": settings.embedding_model,
            "adapter": settings.adapter_path.name,
        },
        "top_k": settings.top_k,
    }


def _section(report: str, pattern: str) -> str:
    match = re.search(pattern, report, re.MULTILINE)
    return match.group(1).strip() if match else ""


def benchmark(settings: Settings) -> dict[str, Any]:
    trace = json.loads((settings.reports_dir / "evaluation_trace.json").read_text("utf-8"))
    report = (settings.reports_dir / "evaluation_report.md").read_text("utf-8")
    gate = json.loads(settings.decision_file.read_text("utf-8"))
    chunks = {c.chunk_id: c for c in chunk_documents(load_documents(settings.knowledge_base_dir))}
    summary_path = settings.adapter_path / "training_summary.json"
    training = (
        json.loads(summary_path.read_text("utf-8")) if summary_path.exists() else trace["training"]
    )

    base_rows = {r["id"]: r for r in trace["systems"]["rag-base"]["rows"]}
    lora_rows = {r["id"]: r for r in trace["systems"]["rag-lora"]["rows"]}
    cases = []
    for row in trace["retrieval"]["rows"]:
        entry: dict[str, Any] = {
            "id": row["id"],
            "question": row["question"],
            "supported": not row["should_abstain"],
            "expected_sources": row["expected_sources"],
            "gate": {
                "answerable": row["gate_answerable"],
                "reason": row["gate_reason"],
                "dense": row["top_score"],
                "lexical": row["lexical_support"],
            },
            "evidence": [
                {
                    "chunk_id": h["chunk_id"],
                    "document_id": h["document_id"],
                    "title": chunks[h["chunk_id"]].title,
                    "position": h["position"],
                    "text": chunks[h["chunk_id"]].text,
                    "score": h["score"],
                    "lexical": h["lexical"],
                }
                for h in row["retrieved"]
            ],
        }
        for name, rows in (("rag-base", base_rows), ("rag-lora", lora_rows)):
            r = rows[row["id"]]
            rejected = r["status"] == "rejected"
            entry[name] = {
                "system": name,
                "status": r["status"],
                "reason": r["reason"],
                "answer": r["answer"],
                "withheld": r.get("raw_answer") if rejected else None,
                "citations": r["citations"],
                "seconds": round(r.get("generation_seconds", 0.0), 2),
                "cites_expected": r["cites_expected_source"],
                "raw_coverage": r["raw_coverage"],
                "coverage": r["coverage"],
                "decision_correct": r["decision_correct"],
            }
        cases.append(entry)

    aggregate = {
        name: {
            k: v
            for k, v in trace["systems"][name]["aggregate"].items()
            if k not in ("status_counts",)
        }
        | {"status_counts": trace["systems"][name]["aggregate"]["status_counts"]}
        for name in SYSTEMS
    }
    verdict = _section(report, r"^Recommendation: \*\*(\w+)\*\*")
    judge = trace.get("judge") or {}
    return {
        "recommendation": {
            "verdict": verdict,
            "summary": _section(report, r"^Recommendation: \*\*\w+\*\*\. (.+)$"),
            "rule": _section(report, r"^Decision rule, fixed in[^:]*: (.+)$"),
            "measured": _section(report, r"^Measured: (.+)$"),
        },
        "retrieval": {
            k: trace["retrieval"][k]
            for k in (
                "top_k",
                "recall_at_k",
                "mrr",
                "gate_supported_passed",
                "gate_supported_total",
                "gate_unsupported_abstained",
                "gate_unsupported_total",
            )
        },
        "aggregate": aggregate,
        "cases": cases,
        "judge": {
            "model": judge.get("model"),
            "scores": {
                n: {k: v for k, v in s.items() if k != "rows"}
                for n, s in (judge.get("scores") or {}).items()
            },
        }
        if judge.get("status") == "ok"
        else None,
        "calibration": {
            "dense_min": gate["dense_min"],
            "lexical_min": gate["lexical_min"],
            "accuracy": gate["calibration_accuracy"],
            "margin": gate["calibration_margin"],
            "single_signal": gate["single_signal_study"],
            "points": [
                {
                    "id": q["id"],
                    "supported": not q["should_abstain"],
                    "dense": q["dense"],
                    "lexical": q["lexical"],
                }
                for q in gate["questions"]
            ],
            "eval_points": [
                {
                    "id": c["id"],
                    "supported": c["supported"],
                    "dense": c["gate"]["dense"],
                    "lexical": c["gate"]["lexical"],
                }
                for c in cases
            ],
        },
        "training": {
            "epoch_losses": training["epoch_losses"],
            "step_losses": training["step_losses"],
            "examples": training["training_examples_used"],
            "excluded": training["excluded_training_ids"],
            "trainable_parameters": training["trainable_parameters"],
            "total_parameters": training["total_parameters"],
            "trainable_percentage": training["trainable_percentage"],
            "rank": training["lora_rank"],
            "alpha": training["lora_alpha"],
            "targets": training["lora_target_modules"],
            "epochs": training["epochs"],
            "seconds": training["training_seconds"],
            "device": training["device"],
            "adapter_bytes": trace["training"].get("adapter_bytes"),
        },
        "fallback_text": FALLBACK_ANSWER,
    }


def recorded_ask(
    case: dict[str, Any], gate: dict[str, Any], label_of: dict[str, str]
) -> dict[str, Any]:
    """A benchmark case as the same payload the live Ask endpoints produce (for the static demo)."""
    return {
        "question": case["question"],
        "source": "benchmark",
        "evidence": {
            "seconds": None,
            "expected_sources": case["expected_sources"],
            "hits": case["evidence"],
            "gate": case["gate"]
            | {
                "dense_min": gate["dense_min"],
                "lexical_min": gate["lexical_min"],
                "dense_ok": case["gate"]["dense"] >= gate["dense_min"],
                "lexical_ok": case["gate"]["lexical"] >= gate["lexical_min"],
            },
        },
        "answers": {
            s: {
                k: case[s][k]
                for k in (
                    "system",
                    "status",
                    "reason",
                    "answer",
                    "withheld",
                    "citations",
                    "seconds",
                )
            }
            | {"model": label_of[s]}
            for s in SYSTEMS
        },
    }
