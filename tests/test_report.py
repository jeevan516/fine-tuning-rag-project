import json

import pytest

from src.calibration import calibrate
from src.data import validate_data
from src.embeddings import FakeHashEmbedder
from src.evaluation import build_config, run_benchmark
from src.report import build_report, failures, verdict
from src.retrieval import Retriever
from tests.conftest import ScriptedGenerator
from tests.test_training import _write_adapter

GOOD = "Standard shipping usually takes three to five business days. [shipping]"


@pytest.fixture
def trace(settings):
    """A full trace built from FAKE components (hash embedder, scripted generators)."""
    from src.gate import Gate

    retriever = Retriever(settings, embedder=FakeHashEmbedder())
    record = calibrate(retriever, settings, freeze=True)
    retriever.gate = Gate(record["dense_min"], record["lexical_min"])
    validated = validate_data(settings)
    training = _write_adapter(settings) | {"adapter_bytes": 2048}
    factories = {
        "base-only": lambda: ScriptedGenerator("Maybe."),
        "rag-base": lambda: ScriptedGenerator("Shipping takes days."),
        "rag-lora": lambda: ScriptedGenerator(GOOD),
    }
    t = run_benchmark(retriever, factories, validated.cases)
    t["config"] = build_config(settings, validated, training, record)
    t["training"] = training
    t["calibration"] = record
    return t


def test_report_has_every_required_section(trace):
    text = build_report(trace)
    for heading in (
        "## 1. Configuration",
        "## 3. Retrieval",
        "## 4. System comparison",
        "## 5. Per-case evidence",
        "## 6. Evidence behind the retrieval threshold",
        "## 7. Failure and fragile-success analysis",
        "## 8. Training and inference cost",
        "## 9. Recommendation",
        "## 10. Answers to the five questions",
    ):
        assert heading in text
    assert text.count("**1. Which held-out") == 1 and "5. What experiment" in text
    for case in trace["retrieval"]["rows"]:
        assert f"### {case['id']}" in text
    for system in trace["systems"]:
        assert f"`{system}`" in text
    assert "Shipping takes days." in text  # raw answers are quoted
    assert str(trace["config"]["gate"]["dense_min"]) in text


def test_report_is_deterministic_and_numbers_come_from_trace(trace):
    assert build_report(trace) == build_report(json.loads(json.dumps(trace)))
    agg = trace["systems"]["rag-lora"]["aggregate"]
    assert f"{agg['decision_accuracy']:.3f}" in build_report(trace)


def test_verdict_follows_the_written_rule(trace):
    v = verdict(trace)
    assert v["label"] in {"keep", "revise", "reject"}
    assert v["net_wins"] == len(v["wins"]) - len(v["losses"])
    # a scripted hybrid that cites correctly and a baseline that never does: adapter wins
    assert v["label"] in {"keep", "revise"} and v["net_wins"] > 0


def test_at_least_two_failure_analyses_even_for_a_weak_baseline(trace):
    assert len(failures(trace)) >= 2


def test_reject_when_adapter_is_not_better(trace):
    trace["systems"]["rag-lora"]["rows"] = trace["systems"]["rag-base"]["rows"]
    trace["systems"]["rag-lora"]["aggregate"] = trace["systems"]["rag-base"]["aggregate"]
    assert verdict(trace)["label"] == "reject"
