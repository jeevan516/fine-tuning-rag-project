"""Prompt serialization shared by training and inference (one format, two uses).

Rendered with the model's native chat template:

    system:    SYSTEM_INSTRUCTION
    user:      "Approved context:\\n[doc-id] text\\n[doc-id] text\\n\\nQuestion: <question>"
    assistant: <answer>        (training target; at inference the model writes it)

Training masks everything before the assistant answer, so the loss only covers answer tokens.
"""

from __future__ import annotations

from collections.abc import Sequence

from .models import SearchHit, TrainingExample

FALLBACK_ANSWER = "The approved material is insufficient. Escalate for manual review."
SYSTEM_INSTRUCTION = (
    "Answer only from the approved context. Start with the direct answer, then give the next "
    "action. Cite every policy claim with its source ID in square brackets, for example [refunds]. "
    f"If the context is insufficient, reply exactly: {FALLBACK_ANSWER}"
)
NO_EVIDENCE = "No approved policy evidence was supplied."
PROMPT_FORMAT = (
    "chat template: system=SYSTEM_INSTRUCTION; user='Approved context:\\n<[id] text lines>\\n\\n"
    "Question: <question>'; assistant=<answer>; loss on answer tokens only"
)


def evidence_text(hits: Sequence[SearchHit]) -> str:
    return "\n".join(f"[{h.document_id}] {h.text}" for h in hits)


def chat_messages(question: str, evidence: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": f"Approved context:\n{evidence or NO_EVIDENCE}\n\nQuestion: {question}",
        },
    ]


def _render(tokenizer, messages: list[dict[str, str]], generation_prompt: bool) -> str:
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation_prompt
    )
    if not isinstance(rendered, str):
        raise TypeError("chat template did not return text")
    return rendered


def inference_prompt(tokenizer, question: str, evidence: str) -> str:
    return _render(tokenizer, chat_messages(question, evidence), True)


def training_text(tokenizer, example: TrainingExample) -> str:
    messages = chat_messages(example.question, example.context)
    messages.append({"role": "assistant", "content": example.answer})
    return _render(tokenizer, messages, False)
