from pathlib import Path
from uuid import uuid4

import pymupdf
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:
    path = Path(file_path)
    documen_id = uuid4().hex

    with pymupdf.open(path) as pdf:
        pages = pdf.to_markdown(page_chunks=True)

    return [
        Document(
            page_content=page["text"],
            metadata={
                "document_id": documen_id,
                "source": path.name,
                "page": page["meta"]["page_number"],
            }
        )
        for page in pages
        if page["text"].strip()
    ]