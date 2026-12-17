"""Shared fixtures. All tests are offline: retrieval uses FakeHashEmbedder (a labelled test double)."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from src.config import ROOT, Settings
from src.embeddings import FakeHashEmbedder
from src.gate import Gate
from src.retrieval import Retriever


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Real project data copied into a temp tree so tests may mutate it."""
    data = tmp_path / "data"
    shutil.copytree(ROOT / "data", data)
    base = Settings.from_env(ROOT)
    return dataclasses.replace(
        base,
        root=tmp_path,
        knowledge_base_dir=data / "knowledge_base",
        training_file=data / "training" / "instruction_examples.jsonl",
        evaluation_file=data / "evaluation" / "cases.json",
        calibration_file=data / "calibration" / "questions.json",
        decision_file=tmp_path / "reports" / "gate_decision.json",
        reports_dir=tmp_path / "reports",
        adapter_path=tmp_path / "artifacts" / "adapter",
        storage_path=None,
    )


@pytest.fixture
def retriever(settings: Settings) -> Retriever:
    return Retriever(
        settings, embedder=FakeHashEmbedder(), gate=Gate(dense_min=0.2, lexical_min=0.3)
    )


class ScriptedGenerator:
    """TEST DOUBLE ONLY: returns a canned reply (or one per question). Not a model."""

    label = "scripted test generator"

    def __init__(self, reply: str | dict[str, str]) -> None:
        self.reply = reply
        self.calls: list[str] = []

    def generate(self, question, hits):
        self.calls.append(question)
        return self.reply if isinstance(self.reply, str) else self.reply[question]
