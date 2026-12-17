import json

import numpy as np
import pytest

from src.calibration import Signal, accuracy, check_frozen, choose, margin
from src.documents import chunk_documents, load_documents
from src.embeddings import FakeHashEmbedder
from src.gate import Gate
from src.lexical import LexicalEvidence
from src.models import SourceDocument
from src.retrieval import Retriever
from src.text import content_terms


def test_chunks_keep_document_title_position_text(settings):
    chunks = chunk_documents(load_documents(settings.knowledge_base_dir))
    refunds = [c for c in chunks if c.document_id == "refunds"]
    assert [c.position for c in refunds] == [0, 1, 2]
    assert refunds[0].title == "Refund and Duplicate Payment Policy"
    assert "30 calendar days" in refunds[0].text
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_long_paragraph_is_windowed_with_overlap():
    doc = SourceDocument(document_id="d", title="T", text=" ".join(f"w{i}" for i in range(200)))
    chunks = chunk_documents([doc], max_words=90, overlap_words=15)
    assert len(chunks) == 3
    assert chunks[0].text.split()[-15:] == chunks[1].text.split()[:15]
    assert chunks[-1].text.split()[-1] == "w199"


def test_metadata_survives_qdrant(retriever):
    hits = retriever.search("How long does standard shipping take?", top_k=3)
    assert hits and len(hits) == 3
    top = hits[0]
    assert top.document_id == "shipping" and top.title == "Shipping Policy"
    assert isinstance(top.position, int) and top.text and top.chunk_id.startswith("shipping-")
    assert retriever.store.count() == len(retriever.chunks)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_supported_question_passes_and_off_topic_abstains(retriever):
    _hits, ok = retriever.retrieve("How long does standard shipping take?")
    assert ok.answerable
    _hits, no = retriever.retrieve("Where can I find next week's cafeteria menu?")
    assert not no.answerable and "dense_min" in no.reason or "lexical_min" in no.reason


def test_gate_requires_both_signals(retriever):
    hits = retriever.search("How long does standard shipping take?")
    assert Gate(0.0, 0.0).decide(hits).answerable
    assert not Gate(0.99, 0.0).decide(hits).answerable
    assert not Gate(0.0, 1.01).decide(hits).answerable
    assert not Gate(0.0, 0.0).decide([]).answerable


def test_lexical_support_is_higher_for_matching_chunk(retriever):
    lex = LexicalEvidence(retriever.chunks)
    ship = next(c for c in retriever.chunks if c.document_id == "shipping" and c.position == 0)
    ref = next(c for c in retriever.chunks if c.document_id == "refunds" and c.position == 0)
    q = "usual standard shipping time"
    assert lex.support(q, ship)[0] > lex.support(q, ref)[0]
    assert lex.support("zzzz qqqq", ship)[0] == 0.0
    assert "zzzz" in lex.support("zzzz qqqq", ship)[1]


def test_content_terms_drop_stopwords_and_stem():
    assert content_terms("The customers pay") == ["pay"]
    assert "token" in content_terms("authentication tokens")


def _rows():
    mk = lambda i, d, lx, u: Signal(i, "q", u, [], d, lx, None, [])  # noqa: E731
    return [
        mk("s1", 0.7, 0.5, False),
        mk("s2", 0.5, 0.2, False),
        mk("u1", 0.65, 0.05, True),
        mk("u2", 0.2, 0.4, True),
    ]


def test_choose_uses_both_signals_to_separate():
    rows = _rows()
    pick = choose(rows)
    assert pick["accuracy"] == 1.0
    assert accuracy(rows, pick["dense_min"], pick["lexical_min"]) == 1.0
    assert margin(rows, pick["dense_min"], pick["lexical_min"]) > 0


def test_frozen_check_detects_changed_calibration_file(settings):
    from src.calibration import calibrate

    retriever = Retriever(settings, embedder=FakeHashEmbedder())
    record = calibrate(retriever, settings, freeze=True)
    assert settings.decision_file.exists()
    assert check_frozen(retriever, settings)["accuracy"] >= record["calibration_accuracy"] - 1e-9
    cal = json.loads(settings.calibration_file.read_text("utf-8"))
    cal.append(
        {"id": "cal-x", "question": "Any extra?", "expected_sources": [], "should_abstain": True}
    )
    settings.calibration_file.write_text(json.dumps(cal), "utf-8")
    with pytest.raises(ValueError, match="calibration file changed"):
        check_frozen(retriever, settings)


def test_missing_decision_file_is_explicit(settings):
    with pytest.raises(FileNotFoundError, match="calibrate --freeze"):
        Gate.from_decision_file(settings.decision_file)


def test_fake_embedder_is_deterministic_and_normalised():
    a = FakeHashEmbedder().encode(["refund policy"])
    b = FakeHashEmbedder().encode(["refund policy"])
    assert np.array_equal(a, b) and abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-6
