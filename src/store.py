"""Qdrant (local mode) collection whose payload keeps every citation field."""

from __future__ import annotations

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from .embeddings import Matrix
from .models import Chunk, SearchHit

COLLECTION = "northstar_finetuning_rag"


class VectorStore:
    def __init__(self, dimension: int, storage_path: Path | None = None) -> None:
        self.dimension = dimension
        self.client = (
            QdrantClient(path=str(storage_path)) if storage_path else QdrantClient(":memory:")
        )

    def replace(self, chunks: list[Chunk], vectors: Matrix) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("each chunk needs exactly one vector")
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=self.dimension, distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, c.chunk_id)),
                    vector=[float(x) for x in v],
                    payload=c.model_dump(),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )

    def count(self) -> int:
        return self.client.count(COLLECTION).count

    def search(self, vector: list[float], limit: int) -> list[SearchHit]:
        response = self.client.query_points(
            COLLECTION, query=vector, limit=limit, with_payload=True
        )
        return [
            SearchHit(**(point.payload or {}), score=float(point.score))
            for point in response.points
        ]
