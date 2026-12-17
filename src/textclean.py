"""Remove invisible carriers from user text before it reaches a prompt or the page.

Control characters, zero-width characters and bidirectional overrides can hide or reorder text.
``clean_text`` keeps newlines and tabs; ``clean_question`` also folds all whitespace to single spaces.
"""

from __future__ import annotations

_RANGES = (
    (0x00, 0x08),
    (0x0B, 0x1F),
    (0x7F, 0x9F),  # C0/C1 controls except tab (09) and newline (0A)
    (0xAD, 0xAD),  # soft hyphen
    (0x200B, 0x200F),  # zero-width characters, LRM/RLM
    (0x202A, 0x202E),
    (0x2060, 0x2060),
    (0x2066, 0x2069),  # bidirectional embeddings, overrides, isolates
    (0xFEFF, 0xFEFF),  # word joiner, BOM
)
_STRIP = {cp: None for lo, hi in _RANGES for cp in range(lo, hi + 1)}

MAX_QUESTION_CHARS = 300


def clean_text(text: object) -> str:
    return str(text).translate(_STRIP)


def clean_question(text: object) -> str:
    return " ".join(clean_text(text).split())
