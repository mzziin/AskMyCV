from pathlib import Path

from app.ingestion.loader import load_pdf
from app.ingestion.chunker import chunk_text
from app.embeddings.model import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.retriever import Retriever


def main():

    # INDEXING PIPELINE

    file_path = Path("data/resume.pdf")

    markdown_text = load_pdf(file_path)

    if not markdown_text.strip():
        raise ValueError("No text extracted from PDF")

    Path("data/resume.md").write_text(
        markdown_text,
        encoding="utf-8"
    )

    chunks = chunk_text(
        text=markdown_text,
        chunk_size=500,
        chunk_overlap=100
    )

    if not chunks:
        raise ValueError("No chunks generated")

    embedding_model = EmbeddingModel()

    embeddings = embedding_model.embed_documents(chunks)

    vector_store = VectorStore()

    vector_store.add_documents(
        chunks=chunks,
        embeddings=embeddings
    )

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store
    )

    print("Resume indexed successfully")
    print(f"Total chunks: {len(chunks)}")


    # QUERY PIPELINE

    while True:

        question = input(
            "\nAsk a question (or 'exit'): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = retriever.retrieve(
            question=question,
            top_k=3
        )

        if not results:
            print("No relevant information found")
            continue

        print("\n--- Retrieved Chunks ---")

        for rank, result in enumerate(
            results,
            start=1
        ):
            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result.chunk_id}")
            print(f"Similarity: {result.score:.4f}")
            print("-" * 50)
            print(result.text)


if __name__ == "__main__":
    main()