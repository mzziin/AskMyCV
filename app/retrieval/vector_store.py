import os
from dataclasses import dataclass

import chromadb
import numpy as np

from langchain_core.documents import Document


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

    def __init__(
        self,
        embedding_model_name: str,
        collection_name: str = "resumes"
    ):

        self.client = chromadb.PersistentClient(
            path=os.getenv("CHROMA_PATH", "data/chroma")
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            },
            metadata={
                "embedding_model": embedding_model_name
            }
        )

        stored_metadata = self.collection.metadata or {}

        if stored_metadata.get("embedding_model") != embedding_model_name:
            raise ValueError(
                "Embedding model mismatch. "
                "Create a new collection or rebuild the index."
            )

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: list[Document], embeddings: np.ndarray) -> None:

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if len(documents) != len(embeddings):
            raise ValueError(
                "Document and embedding count must match"
            )

        if not documents:
            raise ValueError("No documents provided")

        self.collection.upsert(
            ids=[
                doc.metadata["chunk_id"]
                for doc in documents
            ],
            documents=[
                doc.page_content
                for doc in documents
            ],
            embeddings=embeddings.tolist(),
            metadatas=[
                doc.metadata
                for doc in documents
            ]
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        threshold: float | None = None
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("Top K must be positive")

        if self.count() == 0:
            return []

        response = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count()),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        documents = response["documents"]
        metadatas = response["metadatas"]
        distances = response["distances"]

        if (
            documents is None
            or metadatas is None
            or distances is None
        ):
            return []

        results = []

        for text, metadata, distance in zip(
            documents[0],
            metadatas[0],
            distances[0]
        ):

            score = 1.0 - distance

            if threshold is not None and score < threshold:
                continue

            document = Document(
                page_content=text,
                metadata=metadata
            )

            results.append(
                SearchResult(
                    document=document,
                    score=score
                )
            )

        return results
    
    
    def list_collections(self) -> list[str]:

        return [
            collection.name
            for collection in self.client.list_collections()
        ]


    def cleanup_collections(self, prefix: str) -> int:

        deleted = 0

        for name in self.list_collections():

            if (
                name.startswith(f"{prefix}-")
                and name != self.collection.name
            ):

                self.client.delete_collection(name=name)

                deleted += 1

        return deleted


    def get_documents(self) -> list[Document]:

        response = self.collection.get(
            include=["documents", "metadatas"]
        )

        documents = response["documents"]
        metadatas = response["metadatas"]

        if documents is None or metadatas is None:
            return []

        return [
            Document(
                id=chunk_id,
                page_content=text,
                metadata=metadata
            )
            for chunk_id, text, metadata in zip(
                response["ids"],
                documents,
                metadatas
            )
        ]


    def clear(self) -> None:

        ids = self.collection.get(
            include=[]
        )["ids"]

        if ids:
            self.collection.delete(ids=ids)