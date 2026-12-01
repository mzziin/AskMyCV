from pathlib import Path

from dotenv import load_dotenv

import os
import hashlib

from app.ingestion.loader import load_pdf
from app.embeddings.model import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.retriever import Retriever
from app.generation.llm import LLM
from app.rag.pipeline import RAGPipeline
from app.ingestion.chunker import chunk_documents

def build_pipeline() -> RAGPipeline:

    load_dotenv()

    file_path = Path("data/resume.pdf")

    embedding_model = EmbeddingModel()

    # Index configuration
    chunk_size = 200
    chunk_overlap = 30
    index_version = "v1"

    # Identify the PDF and indexing configuration
    fingerprint = hashlib.sha256(
        file_path.read_bytes()
    )

    fingerprint.update(
        (
            f"|{embedding_model.model_name}"
            f"|{chunk_size}"
            f"|{chunk_overlap}"
            f"|{index_version}"
        ).encode("utf-8")
    )

    collection_name = (
        f"{os.getenv('CHROMA_COLLECTION', 'resumes')}"
        f"-{fingerprint.hexdigest()[:24]}"
    )

    vector_store = VectorStore(
        embedding_model_name=embedding_model.model_name,
        collection_name=collection_name
    )

    # Index only when the collection is empty
    if vector_store.count() == 0:

        print("Indexing resume...")

        documents = load_pdf(file_path)

        if not documents:
            raise ValueError("No documents extracted")

        chunks = chunk_documents(
            documents=documents,
            tokenizer=embedding_model.tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_tokens=embedding_model.max_seq_length
        )

        if not chunks:
            raise ValueError("No chunks generated")

        embeddings = embedding_model.embed_documents(chunks)

        vector_store.add_documents(
            documents=chunks,
            embeddings=embeddings
        )

        print("Resume indexed successfully")

    else:

        print("Using existing ChromaDB index")

    print(f"Total chunks: {vector_store.count()}")

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store
    )

    return RAGPipeline(
        retriever=retriever,
        llm=LLM()
    )


def main():

    rag_pipeline = build_pipeline()

    # QUERY PIPELINE
    while True:

        question = input("\nAsk a question (or 'exit'): ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            response = rag_pipeline.ask(
                question=question,
                top_k=3
            )

            print("\n--- Answer ---")
            print(response.answer)
            
        except Exception as error:

            print(f"\nRequest failed: {error}")


if __name__ == "__main__":
    main()