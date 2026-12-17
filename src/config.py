"""Environment-backed settings. Model revisions are pinned by default."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@dataclass(frozen=True)
class Settings:
    root: Path
    knowledge_base_dir: Path
    training_file: Path
    evaluation_file: Path
    calibration_file: Path
    decision_file: Path
    reports_dir: Path
    adapter_path: Path
    storage_path: Path | None
    base_model: str
    base_model_revision: str | None
    embedding_model: str
    embedding_revision: str | None
    top_k: int
    max_sequence_length: int
    max_new_tokens: int
    train_epochs: int
    learning_rate: float
    random_seed: int

    def __post_init__(self) -> None:
        for name in ("top_k", "max_sequence_length", "max_new_tokens", "train_epochs"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.learning_rate > 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.random_seed < 2**32:
            raise ValueError("random_seed out of range")

    @classmethod
    def from_env(cls, root: Path = ROOT) -> Settings:
        load_dotenv(root / ".env")
        env = os.getenv
        base = env("BASE_MODEL", DEFAULT_BASE_MODEL)
        emb = env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        storage = env("VECTOR_STORAGE_PATH", "")
        return cls(
            root=root,
            knowledge_base_dir=root / "data" / "knowledge_base",
            training_file=root / "data" / "training" / "instruction_examples.jsonl",
            evaluation_file=root / "data" / "evaluation" / "cases.json",
            calibration_file=root / "data" / "calibration" / "questions.json",
            decision_file=root / "reports" / "gate_decision.json",
            reports_dir=root / "reports",
            adapter_path=root / env("ADAPTER_PATH", "artifacts/support-lora-adapter"),
            storage_path=root / storage if storage else None,
            base_model=base,
            base_model_revision=env("BASE_MODEL_REVISION")
            or (DEFAULT_BASE_REVISION if base == DEFAULT_BASE_MODEL else None),
            embedding_model=emb,
            embedding_revision=env("EMBEDDING_REVISION")
            or (DEFAULT_EMBEDDING_REVISION if emb == DEFAULT_EMBEDDING_MODEL else None),
            top_k=int(env("TOP_K", "3")),
            max_sequence_length=int(env("MAX_SEQUENCE_LENGTH", "256")),
            max_new_tokens=int(env("MAX_NEW_TOKENS", "80")),
            train_epochs=int(env("TRAIN_EPOCHS", "8")),
            learning_rate=float(env("LEARNING_RATE", "0.0002")),
            random_seed=int(env("RANDOM_SEED", "42")),
        )
