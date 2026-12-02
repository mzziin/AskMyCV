from app.embeddings.model import EmbeddingModel

from app.retrieval.vector_store import (
    VectorStore,
    SearchResult
)

from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion


class Retriever:

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        hybrid: bool = True
    ):

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.hybrid = hybrid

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

        # Dense-only retrieval
        if not self.hybrid or self.bm25 is None:

            return self.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                threshold=threshold
            )

        candidate_k = max(10, top_k)

        # Dense retrieval
        dense_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            threshold=threshold
        )

        # Sparse retrieval
        sparse_results = self.bm25.search(
            query=question,
            top_k=candidate_k
        )

        # Fuse both ranked lists
        return reciprocal_rank_fusion(
            rankings=[
                dense_results,
                sparse_results
            ],
            top_k=top_k,
            k=60
        )