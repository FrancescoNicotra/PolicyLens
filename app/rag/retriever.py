from dataclasses import dataclass
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from app.models.chunk import Chunk


class QueryEmbeddingService(Protocol):
    def embed_query(self, query: str) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(
        self,
        embedding_service: QueryEmbeddingService,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunks and embeddings must have the same length"
            )

        if not chunks:
            raise ValueError(
                "Cannot create retriever with no chunks"
            )

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise ValueError("Embeddings must be a non-empty matrix")
        if not np.isfinite(matrix).all():
            raise ValueError("Embeddings must contain finite values")

        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms == 0):
            raise ValueError("Embeddings cannot contain zero vectors")

        self.embedding_service = embedding_service
        self.chunks = list(chunks)
        self.embeddings = np.ascontiguousarray(matrix / norms[:, None])

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than 0"
            )

        query_embedding = np.asarray(
            self.embedding_service.embed_query(query),
            dtype=np.float32,
        )
        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be a vector")
        if query_embedding.size != self.embeddings.shape[1]:
            raise ValueError(
                "Query and document embeddings have different dimensions"
            )
        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding must contain finite values")

        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            raise ValueError("Query embedding cannot be a zero vector")

        scores = self.embeddings @ (query_embedding / query_norm)

        top_k = min(
            top_k,
            len(self.chunks),
        )

        candidate_indices = np.argpartition(
            scores,
            len(scores) - top_k,
        )[-top_k:]
        indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ]

        return [
            RetrievalResult(
                chunk=self.chunks[index],
                score=float(scores[index]),
            )
            for index in indices
        ]
