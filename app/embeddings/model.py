import os

import numpy as np

from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(self, model_name: str | None = None):

        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.model = SentenceTransformer(
            self.model_name,
            device="cpu"
        )

        self.query_prefix = ""
        self.document_prefix = ""

        if self.model_name == "intfloat/e5-small-v2":
            self.query_prefix = "query: "
            self.document_prefix = "passage: "

    @property
    def tokenizer(self):
        return self.model.tokenizer

    @property
    def max_seq_length(self) -> int:
        length = self.model.max_seq_length

        if length is None:
            raise ValueError("Model maximum sequence length is undefined")

        return length

    @property
    def dimensions(self) -> int:
        dimension = self.model.get_embedding_dimension()

        if dimension is None:
            raise ValueError("Embedding dimension is undefined")

        return dimension

    def _validate_length(self, text: str) -> None:

        token_count = len(
            self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False
            )
        )

        if self.max_seq_length is not None and token_count > self.max_seq_length:
            raise ValueError(
                f"Input exceeds embedding token limit: "
                f"{token_count}/{self.max_seq_length}"
            )

    def embed_documents(self, documents: list[Document]) -> np.ndarray:

        texts = [
            self.document_prefix + document.page_content
            for document in documents
        ]

        for text in texts:
            self._validate_length(text)

        return self.model.encode(
            texts,
            batch_size=8,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def embed_query(self, query: str) -> np.ndarray:

        text = self.query_prefix + query

        self._validate_length(text)

        return self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )