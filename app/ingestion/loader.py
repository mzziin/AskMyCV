from pathlib import Path

import pymupdf


def load_pdf(file_path: str | Path) -> str:
    with pymupdf.open(file_path) as document:
        return document.to_markdown()