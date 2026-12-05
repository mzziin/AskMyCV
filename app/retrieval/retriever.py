from app.embeddings.model import EmbeddingModel

from app.retrieval.vector_store import (
    VectorStore,
    SearchResult
)

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker


class Retriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        hybrid: bool = True,
        reranker: Reranker | None = None
    ):

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.hybrid = hybrid
        self.reranker = reranker

        self.bm25 = (
            BM25Retriever(vector_store.get_documents())
            if hybrid else None
        )

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        threshold: float | None = None
    ) -> list[SearchResult]:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        query_embedding = (
            self.embedding_model.embed_query(question)
        )

        candidate_k = (
            max(10, top_k)
            if self.hybrid or self.reranker is not None
            else top_k
        )

        # Stage 1: Dense retrieval
        dense_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            threshold=threshold
        )

        # Stage 2: Hybrid retrieval and fusion
        if self.hybrid and self.bm25 is not None:

            sparse_results = self.bm25.search(
                query=question,
                top_k=candidate_k
            )

            candidates = reciprocal_rank_fusion(
                rankings=[
                    dense_results,
                    sparse_results
                ],
                top_k=candidate_k,
                k=60
            )

        else:
            candidates = dense_results

        # Stage 3: Reranking
        if self.reranker is not None:

            return self.reranker.rerank(
                query=question,
                results=candidates,
                top_k=top_k
            )

        return candidates[:top_k]