from pathlib import Path

from app.ingestion.loader import load_pdf


def main():
    file_path = Path("data/resume.pdf")
    output_path = Path("data/resume.md")

    markdown_text = load_pdf(file_path)

    output_path.write_text(
        markdown_text,
        encoding="utf-8"
    )

    print(markdown_text)

    print("\n--- Extraction Summary ---")
    print(f"Source: {file_path}")
    print(f"Output: {output_path}")
    print(f"Characters: {len(markdown_text)}")
    print(f"Words: {len(markdown_text.split())}")


if __name__ == "__main__":
    main()