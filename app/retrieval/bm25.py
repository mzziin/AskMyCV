import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.retrieval.vector_store import SearchResult


def tokenize(text: str) -> list[str]:

    return re.findall(
        r"\.net\b|[a-z0-9]+(?:\+\+|#)?",
        text.lower()
    )


class BM25Retriever:

    def __init__(self, documents: list[Document]):

        if not documents:
            raise ValueError("No documents provided")

        self.documents = documents

        self.tokenized_documents = [
            tokenize(document.page_content)
            for document in documents
        ]

        if not any(self.tokenized_documents):
            raise ValueError("No searchable terms found")

        self.document_terms = [
            set(tokens)
            for tokens in self.tokenized_documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        tokens = tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        query_terms = set(tokens)

        # Only consider chunks sharing query terms
        candidates = [
            index
            for index, terms in enumerate(
                self.document_terms
            )
            if query_terms.intersection(terms)
        ]

        ranked_indices = sorted(
            candidates,
            key=lambda index: scores[index],
            reverse=True
        )

        return [
            SearchResult(
                document=self.documents[index],
                score=float(scores[index])
            )
            for index in ranked_indices[:top_k]
        ]