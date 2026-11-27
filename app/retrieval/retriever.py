from app.embeddings.model import EmbeddingModel

from app.retrieval.vector_store import (
    VectorStore,
    SearchResult
)


class Retriever:

    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        threshold: float | None = None
    ) -> list[SearchResult]:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        query_embedding = (
self.embedding_model.embed_query(question))

        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=threshold
        )