from dataclasses import dataclass

import numpy as np

from langchain_core.documents import Document

from app.retrieval.similarity import (
    calculate_similarity,
    rank_by_similarity
)


@dataclass
class SearchResult:

    document: Document
    score: float

    @property
    def text(self) -> str:
        return self.document.page_content

    @property
    def chunk_id(self) -> str:
        return self.document.metadata["chunk_id"]

    @property
    def metadata(self) -> dict:
        return self.document.metadata


class VectorStore:

    def __init__(self):

        self.documents: list[Document] = []
        self.embeddings: np.ndarray | None = None

    def add_documents(
        self,
        documents: list[Document],
        embeddings: np.ndarray
    ) -> None:

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if len(documents) != len(embeddings):
            raise ValueError("Document and embedding count must match")

        if not documents:
            raise ValueError("No documents provided")

        self.documents = [
            document.model_copy(deep=True)
            for document in documents
        ]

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

        results = []

        for index in ranked_indices[:top_k]:

            score = float(scores[index])

            if threshold is not None and score < threshold:
                continue

            results.append(
                SearchResult(
                    document=self.documents[index],
                    score=score
                )
            )

        return results