"""Local greedy generation with the unchanged base model or the provenance-checked LoRA adapter."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Protocol

from .config import Settings
from .models import SearchHit
from .prompts import FALLBACK_ANSWER, evidence_text, inference_prompt
from .provenance import validate_adapter


class Generator(Protocol):
    @property
    def label(self) -> str: ...

    def generate(self, question: str, hits: Sequence[SearchHit]) -> str: ...


class LocalModelGenerator:
    """The only difference between rag-base and rag-lora is ``use_adapter``."""

    def __init__(self, settings: Settings, use_adapter: bool) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.settings = settings
        self.use_adapter = use_adapter
        if use_adapter:
            validate_adapter(settings)  # refuse before loading any weights
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.base_model, revision=settings.base_model_revision
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            settings.base_model, revision=settings.base_model_revision
        )
        if use_adapter:
            model = PeftModel.from_pretrained(model, str(settings.adapter_path))
        self.model = model.eval()
        self.device = next(self.model.parameters()).device

    @property
    def label(self) -> str:
        suffix = "LoRA adapter" if self.use_adapter else "unchanged base model"
        return f"{self.settings.base_model} with {suffix}"

    def view(self, adapter_enabled: bool) -> Generator:
        """A generator over the same loaded weights with the adapter switched on or off.

        With ``disable_adapter()`` PEFT skips the LoRA branch entirely, so the output equals the
        unchanged base model. One 135M model in memory instead of two (the web app relies on it).
        """
        return _AdapterView(self, adapter_enabled)

    def generate(
        self, question: str, hits: Sequence[SearchHit], adapter_enabled: bool = True
    ) -> str:
        prompt = inference_prompt(self.tokenizer, question, evidence_text(hits))
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if enc["input_ids"].shape[1] > self.settings.max_sequence_length:
            raise ValueError("prompt exceeds MAX_SEQUENCE_LENGTH; the question is never truncated")
        off = self.use_adapter and not adapter_enabled
        with self._torch.no_grad(), self.model.disable_adapter() if off else nullcontext():
            out = self.model.generate(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
                max_new_tokens=self.settings.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return text.strip() or FALLBACK_ANSWER


class _AdapterView:
    def __init__(self, parent: LocalModelGenerator, adapter_enabled: bool) -> None:
        self._parent = parent
        self._enabled = adapter_enabled

    @property
    def label(self) -> str:
        suffix = "LoRA adapter" if self._enabled else "unchanged base model"
        return f"{self._parent.settings.base_model} with {suffix}"

    def generate(self, question: str, hits: Sequence[SearchHit]) -> str:
        return self._parent.generate(question, hits, adapter_enabled=self._enabled)
