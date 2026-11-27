from pathlib import Path

from app.ingestion.loader import load_pdf
from app.ingestion.chunker import chunk_text
from app.embeddings.model import EmbeddingModel


def main():
    file_path = Path("data/resume.pdf")

    # Extract Markdown
    markdown_text = load_pdf(file_path)

    if not markdown_text.strip():
        raise ValueError("No text extracted from PDF")

    Path("data/resume.md").write_text(
        markdown_text,
        encoding="utf-8"
    )

    # Generate chunks
    chunks = chunk_text(
        text=markdown_text,
        chunk_size=500,
        chunk_overlap=100
    )

    if not chunks:
        raise ValueError("No chunks generated")

    # Load embedding model
    embedding_model = EmbeddingModel()

    # Generate document embeddings
    embeddings = embedding_model.embed_documents(chunks)

    # Generate a query embedding
    question = input("\nAsk a question: ")

    query_embedding = embedding_model.embed_query(
        question
    )


if __name__ == "__main__":
    main()