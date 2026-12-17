"""API tests with offline fakes: FakeHashEmbedder retrieval and a scripted generator (never a model)."""

from __future__ import annotations

import json
import shutil
import threading

import pytest
from fastapi.testclient import TestClient

from src.config import ROOT
from src.embeddings import FakeHashEmbedder
from src.engine import Busy, ModelHost, RateLimited, RateLimiter
from src.gate import Gate
from src.retrieval import Retriever
from src.server import CSP, create_app
from src.textclean import clean_question


class FakeModel:
    """TEST DOUBLE ONLY: stands in for LocalModelGenerator; the adapter switch picks the reply."""

    label = "fake"

    def __init__(self, release: threading.Event | None = None) -> None:
        self.release = release
        self.calls: list[tuple[bool, str]] = []

    def view(self, adapter_enabled: bool):
        outer = self

        class View:
            label = "fake view"

            def generate(self, question, hits):
                outer.calls.append((adapter_enabled, question))
                if outer.release:
                    outer.release.wait(5)
                if adapter_enabled:
                    return f"Standard shipping takes three to five days. [{hits[0].document_id}]"
                return "Standard shipping takes three to five days."

        return View()


@pytest.fixture
def host(settings):
    shutil.copy(
        ROOT / "reports" / "gate_decision.json",
        settings.decision_file.parent.mkdir(parents=True, exist_ok=True) or settings.decision_file,
    )
    model = FakeModel()
    h = ModelHost(
        settings,
        retriever_factory=lambda s: Retriever(s, embedder=FakeHashEmbedder(), gate=Gate(0.2, 0.3)),
        generator_factory=lambda s: model,
        idle_seconds=600,
    )
    h.model = model
    return h


@pytest.fixture
def client(settings, host):
    return TestClient(create_app(settings, host, rate_per_minute=100))


Q = "How long does standard shipping take?"


def test_healthz_is_cheap_and_does_not_load_models(client, host):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.json()["models_loaded"] is False and host.loads == 0


def test_security_headers_and_csp(client):
    r = client.get("/healthz")
    assert r.headers["content-security-policy"] == CSP
    assert "default-src 'self'" in CSP and "unsafe-inline" not in CSP and "unsafe-eval" not in CSP
    assert r.headers["x-content-type-options"] == "nosniff"


def test_index_and_assets_are_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Twin Desk" in page.text
    assert "https://" not in page.text.replace("http://www.w3.org", "")  # no CDN or external URL
    assert client.get("/css/tokens.css").status_code == 200


def test_bootstrap_lists_examples_and_gate(client):
    j = client.get("/api/bootstrap").json()
    assert j["app"] == "Twin Desk" and j["live"] is True and j["examples"]
    assert j["gate"] == {"dense_min": 0.37, "lexical_min": 0.1}


def test_evidence_returns_shared_chunks_and_gate(client, host):
    r = client.post("/api/evidence", json={"question": Q})
    assert r.status_code == 200
    j = r.json()
    assert len(j["hits"]) == 3 and j["hits"][0]["document_id"] == "shipping"
    assert set(j["gate"]) >= {
        "answerable",
        "dense",
        "lexical",
        "dense_min",
        "lexical_min",
        "reason",
    }
    assert host.loads == 1  # loaded lazily on the first live question


def test_answer_both_systems_share_evidence_and_differ_only_by_adapter(client, host):
    base = client.post("/api/answer", json={"question": Q, "system": "rag-base"}).json()
    lora = client.post("/api/answer", json={"question": Q, "system": "rag-lora"}).json()
    assert base["status"] == "rejected" and base["withheld"].startswith("Standard shipping")
    assert base["answer"].startswith("The approved material is insufficient")
    assert (
        lora["status"] == "answered"
        and lora["citations"] == ["shipping"]
        and lora["withheld"] is None
    )
    assert host.model.calls == [(False, Q), (True, Q)]


def test_gate_abstain_runs_no_model(client, host):
    r = client.post(
        "/api/answer", json={"question": "Where is the staff canteen zebra?", "system": "rag-lora"}
    )
    assert r.status_code == 200 and r.json()["status"] == "abstained"
    assert host.model.calls == [] and host.status()["generator_loaded"] is False


def test_input_validation(client):
    assert client.post("/api/evidence", json={"question": ""}).status_code == 422
    assert client.post("/api/evidence", json={"question": "ab"}).status_code == 422
    assert client.post("/api/evidence", json={"question": "x" * 301}).status_code == 422
    assert client.post("/api/evidence", json={"question": "x" * 2001}).status_code == 422
    assert (
        client.post("/api/answer", json={"question": Q, "system": "base-only"}).status_code == 422
    )
    assert client.post("/api/evidence", json={}).status_code == 422


def test_control_and_bidi_characters_are_stripped():
    dirty = "How long‮ does​ shipping\x00 take\n\ttoday?\x7f"
    assert clean_question(dirty) == "How long does shipping take today?"


def test_cleaned_length_is_what_counts(client):
    padded = "How long does standard shipping take?" + "​" * 500
    assert client.post("/api/evidence", json={"question": padded}).status_code == 200


def test_second_generation_is_refused_not_queued(settings, host):
    gate = threading.Event()
    host.model.release = gate
    host._generator = host.model  # already loaded
    app = create_app(settings, host, rate_per_minute=100)
    client = TestClient(app)
    result = {}

    def first():
        result["a"] = client.post("/api/answer", json={"question": Q, "system": "rag-base"})

    t = threading.Thread(target=first)
    t.start()
    for _ in range(100):
        if host.status()["phase"] == "generating":
            break
        threading.Event().wait(0.02)
    r = client.post("/api/answer", json={"question": Q, "system": "rag-lora"})
    assert r.status_code == 429 and r.headers["retry-after"]
    gate.set()
    t.join(5)
    assert result["a"].status_code == 200


def test_rate_limit_returns_retry_after(settings, host):
    client = TestClient(create_app(settings, host, rate_per_minute=2))
    assert client.post("/api/evidence", json={"question": Q}).status_code == 200
    assert client.post("/api/evidence", json={"question": Q}).status_code == 200
    r = client.post("/api/evidence", json={"question": Q})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_rate_limiter_window_slides():
    now = [0.0]
    lim = RateLimiter(2, 60, clock=lambda: now[0])
    lim.check()
    lim.check()
    with pytest.raises(RateLimited):
        lim.check()
    now[0] = 61
    lim.check()


def test_idle_models_unload_and_reload(settings):
    now = [0.0]
    model = FakeModel()
    host = ModelHost(
        settings,
        retriever_factory=lambda s: Retriever(s, embedder=FakeHashEmbedder(), gate=Gate(0.2, 0.3)),
        generator_factory=lambda s: model,
        idle_seconds=600,
        clock=lambda: now[0],
    )
    host.answer("rag-lora", Q)
    assert host.status()["retriever_loaded"] and host.status()["generator_loaded"]
    now[0] = 599
    assert host.unload_if_idle() is False
    now[0] = 601
    assert host.unload_if_idle() is True
    assert not host.status()["retriever_loaded"] and not host.status()["generator_loaded"]
    host.answer("rag-base", Q)  # lazily loads again
    assert host.loads == 2 and host.unloads == 1


def test_busy_exception_type(settings, host):
    host._gen_lock.acquire()
    with pytest.raises(Busy):
        host.answer("rag-lora", Q)


def test_benchmark_payload_comes_from_the_stored_trace(host):
    from src.config import Settings

    j = TestClient(create_app(Settings.from_env(ROOT), host)).get("/api/benchmark").json()
    assert j["recommendation"]["verdict"] == "REVISE"
    assert len(j["cases"]) == 14 and len(j["calibration"]["points"]) == 26
    assert j["aggregate"]["rag-base"]["status_counts"]["rejected"] == 12
    assert j["aggregate"]["rag-lora"]["status_counts"]["rejected"] == 8
    assert len(j["training"]["epoch_losses"]) == 8
    withheld = [
        c["rag-base"]["withheld"] for c in j["cases"] if c["rag-base"]["status"] == "rejected"
    ]
    assert withheld and all(withheld)
    json.dumps(j)


def test_metrics_endpoint(client):
    text = client.get("/metrics").text
    assert "twin_desk_up 1" in text and "twin_desk_model_loads_total" in text
