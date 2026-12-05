import os

import torch
from sentence_transformers import CrossEncoder

from app.retrieval.vector_store import SearchResult


class Reranker:

    def __init__(self, model_name: str | None = None):

        self.model_name = model_name or os.getenv(
            "RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        )

        self.model = CrossEncoder(
            self.model_name,
            device="cpu",
            activation_fn=torch.nn.Sigmoid()
        )

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 3
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        if not results:
            return []

        pairs = [
            (query, result.text)
            for result in results
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        ranked_results = [
            SearchResult(document=result.document, score=float(score))
            for result, score in zip(results, scores)
        ]

        ranked_results.sort(key=lambda result: result.score, reverse=True)

        return ranked_results[:top_k]