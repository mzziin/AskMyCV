from dataclasses import dataclass

import numpy as np

from app.retrieval.similarity import (
    calculate_similarity,
    rank_by_similarity
)


@dataclass
class SearchResult:
    chunk_id: int
    text: str
    score: float


class VectorStore:

    def __init__(self):
        self.chunks: list[str] = []
        self.embeddings: np.ndarray | None = None

    def add_documents(
        self,
        chunks: list[str],
        embeddings: np.ndarray
    ) -> None:

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        if not chunks:
            raise ValueError("No documents provided")

        self.chunks = chunks.copy()
        self.embeddings = embeddings.copy()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        threshold: float | None = None
    ) -> list[SearchResult]:

        if self.embeddings is None:
            raise ValueError("Vector store is empty")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        scores = calculate_similarity(
            query_embedding,
            self.embeddings
        )

        ranked_indices = rank_by_similarity(scores)

        top_indices = ranked_indices[:top_k]

        results = []

        for index in top_indices:

            score = float(scores[index])

            if threshold is not None and score < threshold:
                continue

            result = SearchResult(
                chunk_id=int(index),
                text=self.chunks[index],
                score=score
            )

            results.append(result)

        return results