from pathlib import Path
from app.ingestion.identity import generate_document_id

import pymupdf
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:

    path = Path(file_path)
    document_id = generate_document_id(path)
    
    with pymupdf.open(path) as pdf:
        pages = pdf.to_markdown(page_chunks=True)

    return [
        Document(
            page_content=page["text"],
            metadata={
                "document_id": document_id,
                "source": path.name,
                "page": page_number
            }
        )
        for page_number, page in enumerate(pages, start=1)
        if page["text"].strip()
    ]