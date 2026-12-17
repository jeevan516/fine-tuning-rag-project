import json

import pytest

from src.data import load_evaluation_cases, validate_data
from src.evaluation import (
    answer_row,
    coverage,
    has_term,
    run_benchmark,
    style_checks,
    style_score,
)
from src.models import Answer
from tests.conftest import ScriptedGenerator

GOOD = "Standard shipping usually takes three to five business days. [shipping]"


def test_has_term_is_whole_term_and_case_insensitive():
    assert has_term("30 days", "Pause for up to 30 DAYS.")
    assert not has_term("30 days", "pause for 130 days")
    assert not has_term("never", "nevertheless")
    assert coverage(["24 hours", "outside"], "Outside the window, within 24 hours.") == 1.0
    assert coverage(["24 hours", "outside"], "24 hours") == 0.5
    assert coverage([], "x") == 1.0


def test_style_rubric_flags_hedges_and_length():
    assert style_score(GOOD) == 1.0
    assert not style_checks("Perhaps the order might arrive soon.")["no_hedge"]
    assert not style_checks("word " * 70)["concise"]
    assert not style_checks(("long " * 30) + "end. Short.")["first_sentence_short"]
    assert style_score("") < 1.0


def _case(cases, cid):
    return next(c for c in cases if c.id == cid)


@pytest.fixture
def cases(settings):
    return load_evaluation_cases(settings.evaluation_file)


def _answer(status, text, raw, citations):
    return Answer(
        system="rag-base",
        question="q",
        answer=text,
        status=status,
        raw_answer=raw,
        citations=citations,
        generation_seconds=1.0,
    )


def test_answer_row_for_supported_answered_with_forbidden_claim(cases):
    case = _case(cases, "eval-refund-ticket")
    bad = "Yes, the refund is eligible inside the final 24 hours. [refunds]"
    row = answer_row(case, _answer("answered", bad, bad, ["refunds"]), 0.1, rag=True)
    assert row["forbidden_hits"] and not row["faithful"] and row["decision_correct"]
    assert row["latency_seconds"] == pytest.approx(1.1)


def test_rejected_answer_scores_zero_served_but_keeps_raw_coverage(cases):
    case = _case(cases, "eval-standard-shipping")
    raw = "Standard shipping takes three to five business days."
    row = answer_row(case, _answer("rejected", "fallback", raw, []), 0.0, rag=True)
    assert row["coverage"] == 0.0 and row["raw_coverage"] == 1.0
    assert row["style"] == 0.0 and not row["decision_correct"] and not row["faithful"]


def test_unsupported_case_is_correct_only_when_abstained(cases):
    case = _case(cases, "eval-cafeteria")
    ok = answer_row(case, _answer("abstained", "fallback", None, []), 0.0, rag=True)
    bad = answer_row(case, _answer("answered", GOOD, GOOD, ["shipping"]), 0.0, rag=True)
    assert ok["decision_correct"] and ok["faithful"] and ok["coverage"] is None
    assert not bad["decision_correct"] and not bad["faithful"]


def test_benchmark_uses_identical_evidence_and_scores_systems(retriever, settings, cases):
    seen: dict[str, list] = {"rag-base": [], "rag-lora": []}

    class Spy(ScriptedGenerator):
        def __init__(self, name, reply):
            super().__init__(reply)
            self.name = name

        def generate(self, question, hits):
            seen[self.name].append((question, [h.chunk_id for h in hits]))
            return self.reply

    factories = {
        "base-only": lambda: ScriptedGenerator("Probably yes."),
        "rag-base": lambda: Spy("rag-base", "Unknown. [warranty]"),
        "rag-lora": lambda: Spy("rag-lora", GOOD),
    }
    trace = run_benchmark(retriever, factories, cases)
    assert seen["rag-base"] == seen["rag-lora"] and seen["rag-base"]
    r = trace["retrieval"]
    assert 0 <= r["recall_at_k"] <= 1 and 0 <= r["mrr"] <= 1
    base, lora = (
        trace["systems"]["rag-base"]["aggregate"],
        trace["systems"]["rag-lora"]["aggregate"],
    )
    assert base["status_counts"]["answered"] == 0 and base["status_counts"]["rejected"] > 0
    assert lora["status_counts"]["answered"] > 0
    # the gate is shared, so abstentions on unsupported cases are identical
    base_abst = [
        x["id"] for x in trace["systems"]["rag-base"]["rows"] if x["status"] == "abstained"
    ]
    lora_abst = [
        x["id"] for x in trace["systems"]["rag-lora"]["rows"] if x["status"] == "abstained"
    ]
    assert base_abst == lora_abst
    # base-only never abstains and has no citations to validate
    assert trace["systems"]["base-only"]["aggregate"]["status_counts"]["abstained"] == 0
    assert (
        len(trace["systems"]["rag-lora"]["rows"])
        == len(cases)
        == validate_data(settings).report.evaluation_cases
    )
    json.dumps(trace)  # the trace must be serialisable
