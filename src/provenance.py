"""Adapter provenance: what was trained, from what, and the check that refuses a stale adapter.

Torch-free on purpose so the refusal logic can be tested offline.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from .config import Settings
from .data import (
    effective_training_digest,
    effective_training_set,
    load_evaluation_cases,
    load_training_examples,
    sha256_bytes,
)

SUMMARY_NAME = "training_summary.json"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


class TrainingSummary(BaseModel):
    base_model: str
    base_model_revision: str | None
    prompt_format: str
    system_instruction: str
    lora_target_modules: list[str]
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    max_sequence_length: int
    epochs: int
    learning_rate: float
    batch_size: int
    optimizer: str
    random_seed: int
    trainable_parameters: int
    total_parameters: int
    trainable_percentage: float
    adapter_path: str
    training_sha256: str
    effective_training_sha256: str
    training_examples_used: int
    excluded_training_ids: list[str]
    step_losses: list[float]
    epoch_losses: list[float]
    device: str
    training_seconds: float
    peak_rss_mb: float | None
    versions: dict[str, str]


class AdapterProvenanceError(ValueError):
    """The adapter does not match the current base model, revision or training data."""


def current_training_fingerprint(settings: Settings) -> tuple[str, str, list[str]]:
    """(file sha256, effective-set sha256, excluded ids) for the data as it is now."""
    examples = load_training_examples(settings.training_file)
    cases = load_evaluation_cases(settings.evaluation_file)
    kept, overlaps = effective_training_set(examples, cases)
    return (
        sha256_bytes(settings.training_file.read_bytes()),
        effective_training_digest(kept),
        sorted({o.left for o in overlaps}),
    )


def validate_adapter(settings: Settings) -> TrainingSummary:
    """Raise AdapterProvenanceError unless the adapter was trained for exactly this setup."""
    path = settings.adapter_path
    summary_path = path / SUMMARY_NAME
    if not summary_path.exists():
        raise AdapterProvenanceError(f"{summary_path} is missing; run `python -m src train`")
    for name in ADAPTER_FILES:
        if not (path / name).exists():
            raise AdapterProvenanceError(f"adapter file {name} is missing in {path}")
    try:
        summary = TrainingSummary.model_validate_json(summary_path.read_bytes())
    except ValueError as error:
        raise AdapterProvenanceError("training_summary.json is invalid; retrain") from error
    config = json.loads((path / "adapter_config.json").read_text("utf-8"))
    if (summary.base_model, summary.base_model_revision) != (
        settings.base_model,
        settings.base_model_revision,
    ):
        raise AdapterProvenanceError("the base model or revision changed since training; retrain")
    if config.get("base_model_name_or_path") != summary.base_model:
        raise AdapterProvenanceError("adapter_config.json names a different base model")
    file_sha, effective_sha, _ = current_training_fingerprint(settings)
    if summary.training_sha256 != file_sha or summary.effective_training_sha256 != effective_sha:
        raise AdapterProvenanceError("the training data changed since training; retrain")
    if summary.max_sequence_length != settings.max_sequence_length:
        raise AdapterProvenanceError("MAX_SEQUENCE_LENGTH differs from training; retrain")
    return summary


def adapter_dir_for_report(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)
