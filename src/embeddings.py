"""Embedders: a real Sentence Transformers model and a deterministic fake for offline tests."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

Matrix = np.ndarray


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str]) -> Matrix: ...


class SentenceTransformerEmbedder:
    """Dense semantic vectors (unit length, so inner product == cosine)."""

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, revision=revision)
        self._dimension = int(self._model.get_sentence_embedding_dimension() or 0)
        if self._dimension <= 0:
            raise ValueError("embedding model has no fixed dimension")

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> Matrix:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class FakeHashEmbedder:
    """TEST DOUBLE ONLY: hashed bag-of-words vectors. Never used for reported results."""

    def __init__(self, dimension: int = 1024) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(self, texts: list[str]) -> Matrix:
        out = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                col = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
                out[row, col % self._dimension] += 1.0
            norm = float(np.linalg.norm(out[row]))
            if norm:
                out[row] /= norm
        return out
