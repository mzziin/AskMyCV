import os
from pathlib import Path

from app.ingestion.loader import load_pdf
from app.ingestion.chunker import chunk_documents
from app.ingestion.identity import (
    generate_document_id,
    generate_index_fingerprint
)
from app.embeddings.model import EmbeddingModel
from app.retrieval.vector_store import VectorStore


class Indexer:

    def __init__(self, embedding_model: EmbeddingModel):

        self.embedding_model = embedding_model

        self.chunk_size = 200
        self.chunk_overlap = 30
        self.index_version = "v2"

        self.collection_prefix = os.getenv(
            "CHROMA_COLLECTION",
            "resumes"
        )

    def index(
        self,
        file_path: str | Path,
        force: bool = False
    ) -> VectorStore:

        # Generate document identity
        document_id = generate_document_id(file_path)

        # Generate index fingerprint
        fingerprint = generate_index_fingerprint(
            document_id=document_id,
            model_name=self.embedding_model.model_name,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            index_version=self.index_version
        )

        collection_name = (
            f"{self.collection_prefix}-{fingerprint[:24]}"
        )

        # Open or create collection
        vector_store = VectorStore(
            embedding_model_name=self.embedding_model.model_name,
            collection_name=collection_name
        )

        # Index only when necessary
        if force or vector_store.count() == 0:

            print("Indexing document...")

            documents = load_pdf(file_path)

            if not documents:
                raise ValueError("No documents extracted")

            chunks = chunk_documents(
                documents=documents,
                tokenizer=self.embedding_model.tokenizer,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                max_tokens=self.embedding_model.max_seq_length
            )

            if not chunks:
                raise ValueError("No chunks generated")

            embeddings = self.embedding_model.embed_documents(
                chunks
            )

            if force:
                vector_store.clear()

            vector_store.add_documents(
                documents=chunks,
                embeddings=embeddings
            )

            print("Document indexed successfully")

        else:
            print("Using existing index")

        # Automatically remove inactive collections
        deleted = vector_store.cleanup_collections(
            prefix=self.collection_prefix
        )

        if deleted:
            print(f"Removed {deleted} old collections")

        return vector_store