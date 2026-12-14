from app.embeddings.model import EmbeddingModel

from app.retrieval.vector_store import (
    VectorStore,
    SearchResult
)

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker
from app.retrieval.query_expander import QueryExpander


class Retriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        hybrid: bool = True,
        reranker: Reranker | None = None,
        query_expander: QueryExpander | None = None
    ):

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.hybrid = hybrid
        self.reranker = reranker
        self.query_expander = query_expander

        self.bm25 = (
            BM25Retriever(vector_store.get_documents())
            if hybrid else None
        )

    def _retrieve_candidates(
        self,
        query: str,
        candidate_k: int,
        threshold: float | None = None
    ) -> list[SearchResult]:

        query_embedding = (
            self.embedding_model.embed_query(query)
        )

        # Dense retrieval
        dense_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            threshold=threshold
        )

        # Hybrid retrieval and fusion
        if self.hybrid and self.bm25 is not None:

            sparse_results = self.bm25.search(
                query=query,
                top_k=candidate_k
            )

            return reciprocal_rank_fusion(
                rankings=[
                    dense_results,
                    sparse_results
                ],
                top_k=candidate_k,
                k=60
            )

        return dense_results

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

        # Stage 1: Query expansion
        queries = (
            self.query_expander.expand(question)
            if self.query_expander is not None
            else [question]
        )

        candidate_k = (
            max(10, top_k)
            if (
                self.hybrid
                or self.reranker is not None
                or len(queries) > 1
            )
            else top_k
        )

        # Stage 2: Retrieve candidates for each query
        rankings = [
            self._retrieve_candidates(
                query=query,
                candidate_k=candidate_k,
                threshold=threshold
            )
            for query in queries
        ]

        # Stage 3: Multi-query fusion
        candidates = (
            reciprocal_rank_fusion(
                rankings=rankings,
                top_k=candidate_k,
                k=60
            )
            if len(rankings) > 1
            else rankings[0]
        )

        # Stage 4: Reranking
        if self.reranker is not None:

            return self.reranker.rerank(
                query=question,
                results=candidates,
                top_k=top_k
            )

        return candidates[:top_k]