"""Real local LoRA training with PEFT: masked answer-only loss, full provenance record."""

from __future__ import annotations

import random
from importlib.metadata import version
from time import perf_counter

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .config import Settings
from .data import validate_data
from .models import TrainingExample
from .prompts import PROMPT_FORMAT, SYSTEM_INSTRUCTION, inference_prompt, training_text
from .provenance import SUMMARY_NAME, TrainingSummary, adapter_dir_for_report
from .resources import peak_rss_mb

LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "v_proj"]
BATCH_SIZE = 1
GRAD_CLIP = 1.0


def encode_example(tokenizer, example: TrainingExample, max_length: int):
    """Token ids plus labels where every prompt token is -100 (loss only on the answer)."""
    full = tokenizer(
        training_text(tokenizer, example), return_tensors="pt", add_special_tokens=False
    )
    prompt = tokenizer(
        inference_prompt(tokenizer, example.question, example.context),
        return_tensors="pt",
        add_special_tokens=False,
    )
    ids = full["input_ids"]
    n_prompt = prompt["input_ids"].shape[1]
    if ids.shape[1] > max_length:
        raise ValueError(
            f"{example.id} has {ids.shape[1]} tokens > MAX_SEQUENCE_LENGTH {max_length}"
        )
    if not torch.equal(ids[:, :n_prompt], prompt["input_ids"]):
        raise ValueError("training text must begin with the exact inference prompt")
    labels = ids.clone()
    labels[:, :n_prompt] = -100
    if bool((labels == -100).all()):
        raise ValueError(f"{example.id} has no answer tokens")
    return ids, full["attention_mask"], labels


def train_adapter(settings: Settings) -> TrainingSummary:
    validated = validate_data(settings)  # contracts must hold before any optimisation
    examples = validated.effective_examples
    set_seed(settings.random_seed)
    rng = random.Random(settings.random_seed)
    tokenizer = AutoTokenizer.from_pretrained(
        settings.base_model, revision=settings.base_model_revision
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = [encode_example(tokenizer, e, settings.max_sequence_length) for e in examples]
    base = AutoModelForCausalLM.from_pretrained(
        settings.base_model, revision=settings.base_model_revision, dtype=torch.float32
    )
    base.config.use_cache = False
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
    )
    model = get_peft_model(base, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=settings.learning_rate,
        weight_decay=0.01,
    )
    step_losses: list[float] = []
    epoch_losses: list[float] = []
    started = perf_counter()
    model.train()
    for _epoch in range(settings.train_epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        running = 0.0
        for index in order:
            ids, mask, labels = (t.to(device) for t in encoded[index])
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad()
            step_losses.append(float(loss.detach().cpu()))
            running += step_losses[-1]
        epoch_losses.append(running / len(order))
    settings.adapter_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(settings.adapter_path))
    seconds = perf_counter() - started
    summary = TrainingSummary(
        base_model=settings.base_model,
        base_model_revision=settings.base_model_revision,
        prompt_format=PROMPT_FORMAT,
        system_instruction=SYSTEM_INSTRUCTION,
        lora_target_modules=TARGET_MODULES,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        max_sequence_length=settings.max_sequence_length,
        epochs=settings.train_epochs,
        learning_rate=settings.learning_rate,
        batch_size=BATCH_SIZE,
        optimizer="AdamW (weight decay 0.01, grad clip 1.0), per-epoch seeded shuffle",
        random_seed=settings.random_seed,
        trainable_parameters=trainable,
        total_parameters=total,
        trainable_percentage=round(100 * trainable / total, 4),
        adapter_path=adapter_dir_for_report(settings.adapter_path, settings.root),
        training_sha256=validated.report.training_sha256,
        effective_training_sha256=validated.report.effective_training_sha256,
        training_examples_used=len(examples),
        excluded_training_ids=validated.report.excluded_training_ids,
        step_losses=[round(x, 5) for x in step_losses],
        epoch_losses=[round(x, 5) for x in epoch_losses],
        device=str(device),
        training_seconds=round(seconds, 2),
        peak_rss_mb=peak_rss_mb(),
        versions={name: version(name) for name in ("torch", "transformers", "peft")},
    )
    (settings.adapter_path / SUMMARY_NAME).write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return summary
