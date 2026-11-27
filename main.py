from pathlib import Path

from app.ingestion.loader import load_pdf
from app.ingestion.chunker import chunk_text


def main():
    file_path = Path("data/resume.pdf")

    # Extract Markdown
    markdown_text = load_pdf(file_path)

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

    # Display chunks
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n--- Chunk {index} ---")
        print(chunk)

    print(f"\nTotal chunks: {len(chunks)}")


if __name__ == "__main__":
    main()