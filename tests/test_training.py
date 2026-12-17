"""Training contracts and adapter provenance. No model weights are trained or loaded here."""

import json

import pytest

from src.data import validate_data
from src.prompts import FALLBACK_ANSWER, SYSTEM_INSTRUCTION, chat_messages
from src.provenance import (
    ADAPTER_FILES,
    SUMMARY_NAME,
    AdapterProvenanceError,
    TrainingSummary,
    current_training_fingerprint,
    validate_adapter,
)


def _write_adapter(settings, **overrides):
    file_sha, eff_sha, excluded = current_training_fingerprint(settings)
    summary = {
        "base_model": settings.base_model,
        "base_model_revision": settings.base_model_revision,
        "prompt_format": "x",
        "system_instruction": SYSTEM_INSTRUCTION,
        "lora_target_modules": ["q_proj", "v_proj"],
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "max_sequence_length": settings.max_sequence_length,
        "epochs": 8,
        "learning_rate": 2e-4,
        "batch_size": 1,
        "optimizer": "AdamW",
        "random_seed": 42,
        "trainable_parameters": 10,
        "total_parameters": 100,
        "trainable_percentage": 10.0,
        "adapter_path": "artifacts/adapter",
        "training_sha256": file_sha,
        "effective_training_sha256": eff_sha,
        "training_examples_used": 15,
        "excluded_training_ids": excluded,
        "step_losses": [1.0],
        "epoch_losses": [1.0],
        "device": "cpu",
        "training_seconds": 1.0,
        "peak_rss_mb": None,
        "versions": {},
    } | overrides
    settings.adapter_path.mkdir(parents=True, exist_ok=True)
    (settings.adapter_path / SUMMARY_NAME).write_text(json.dumps(summary), "utf-8")
    (settings.adapter_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": settings.base_model}), "utf-8"
    )
    (settings.adapter_path / "adapter_model.safetensors").write_bytes(b"x")
    return summary


def test_matching_provenance_is_accepted(settings):
    _write_adapter(settings)
    assert isinstance(validate_adapter(settings), TrainingSummary)


def test_missing_adapter_is_refused(settings):
    with pytest.raises(AdapterProvenanceError, match="missing"):
        validate_adapter(settings)


@pytest.mark.parametrize("name", ADAPTER_FILES)
def test_missing_adapter_file_is_refused(settings, name):
    _write_adapter(settings)
    (settings.adapter_path / name).unlink()
    with pytest.raises(AdapterProvenanceError, match=name):
        validate_adapter(settings)


def test_changed_training_data_is_refused(settings):
    _write_adapter(settings)
    with settings.training_file.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "train-new",
                    "reference_ids": ["refunds"],
                    "context": "[refunds] x",
                    "question": "Brand new question about nothing?",
                    "answer": "Answer. [refunds]",
                }
            )
            + "\n"
        )
    with pytest.raises(AdapterProvenanceError, match="training data changed"):
        validate_adapter(settings)


def test_changed_base_revision_is_refused(settings):
    _write_adapter(settings, base_model_revision="deadbeef")
    with pytest.raises(AdapterProvenanceError, match="base model or revision"):
        validate_adapter(settings)


def test_adapter_config_for_other_model_is_refused(settings):
    _write_adapter(settings)
    (settings.adapter_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "other/model"}), "utf-8"
    )
    with pytest.raises(AdapterProvenanceError, match="different base model"):
        validate_adapter(settings)


def test_corrupt_summary_is_refused(settings):
    _write_adapter(settings)
    (settings.adapter_path / SUMMARY_NAME).write_text("{not json", "utf-8")
    with pytest.raises(AdapterProvenanceError, match="invalid"):
        validate_adapter(settings)


def test_excluded_near_duplicate_is_part_of_the_fingerprint(settings):
    _file, _eff, excluded = current_training_fingerprint(settings)
    assert excluded == ["train-subscription-02"]
    assert validate_data(settings).report.effective_training_examples == 15


def test_prompt_contains_evidence_question_and_fallback_rule():
    messages = chat_messages("Q?", "[refunds] text")
    assert messages[0]["content"] == SYSTEM_INSTRUCTION and FALLBACK_ANSWER in SYSTEM_INSTRUCTION
    assert "[refunds] text" in messages[1]["content"] and messages[1]["content"].endswith("Q?")


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    from src.config import Settings

    s = Settings.from_env()
    try:
        return transformers.AutoTokenizer.from_pretrained(
            s.base_model, revision=s.base_model_revision, local_files_only=True
        )
    except OSError:
        pytest.skip("tokenizer not in the local Hugging Face cache")


def test_loss_is_masked_to_answer_tokens(tokenizer, settings):
    from src.data import load_training_examples
    from src.training import encode_example

    example = load_training_examples(settings.training_file)[0]
    ids, mask, labels = encode_example(tokenizer, example, 256)
    supervised = labels[0][labels[0] != -100]
    assert 0 < len(supervised) < ids.shape[1]
    decoded = tokenizer.decode(supervised, skip_special_tokens=True).strip()
    assert decoded == example.answer
    assert (labels[0][: ids.shape[1] - len(supervised)] == -100).all()


def test_overlength_example_is_rejected_not_truncated(tokenizer, settings):
    from src.data import load_training_examples
    from src.training import encode_example

    example = load_training_examples(settings.training_file)[0]
    with pytest.raises(ValueError, match="MAX_SEQUENCE_LENGTH"):
        encode_example(tokenizer, example, 20)
