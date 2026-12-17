"""One retriever shared by every compared system: chunk, embed, index, search, gate."""

from __future__ import annotations

from .config import Settings
from .documents import chunk_documents, load_documents
from .embeddings import Embedder, SentenceTransformerEmbedder
from .gate import Gate
from .lexical import LexicalEvidence
from .models import Chunk, Decision, SearchHit
from .store import VectorStore


def embedding_input(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.text}"


class Retriever:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        gate: Gate | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model, settings.embedding_revision
        )
        self.gate = gate
        self.chunks = chunk_documents(load_documents(settings.knowledge_base_dir))
        self.lexical = LexicalEvidence(self.chunks)
        self.store = VectorStore(self.embedder.dimension, settings.storage_path)
        self.store.replace(
            self.chunks, self.embedder.encode([embedding_input(c) for c in self.chunks])
        )

    def search(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        vector = self.embedder.encode([question])[0].tolist()
        hits = self.store.search(vector, top_k or self.settings.top_k)
        for hit in hits:
            hit.lexical = self.lexical.support(question, hit)[0]
        return hits

    def retrieve(self, question: str) -> tuple[list[SearchHit], Decision]:
        """Top-k evidence plus the shared answerability decision."""
        if self.gate is None:
            raise RuntimeError("this retriever has no frozen gate")
        hits = self.search(question)
        return hits, self.gate.decide(hits)
