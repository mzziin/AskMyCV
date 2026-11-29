from langchain_core.documents import Document

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter
)

from transformers import PreTrainedTokenizerBase


def chunk_documents(
    documents: list[Document],
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = 200,
    chunk_overlap: int = 30,
    max_tokens: int = 256
) -> list[Document]:

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#" * i, f"h{i}")
            for i in range(1, 7)
        ],
        strip_headers=True
    )

    recursive_splitter = (
        RecursiveCharacterTextSplitter
        .from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    )

    chunks = []

    for document in documents:

        sections = markdown_splitter.split_text(
            document.page_content
        )

        for section in sections:

            headings = " > ".join(
                section.metadata[f"h{i}"]
                for i in range(1, 7)
                if f"h{i}" in section.metadata
            )

            # Combine page and section metadata
            section.metadata = {
                **document.metadata,
                "section": headings
            }

            parts = recursive_splitter.split_documents(
                [section]
            )

            for part in parts:

                if headings:
                    part.page_content = (
                        f"{headings}\n\n{part.page_content}"
                    )

                token_count = len(
                    tokenizer.encode(
                        part.page_content,
                        add_special_tokens=True,
                        truncation=False
                    )
                )

                if token_count > max_tokens:
                    raise ValueError(
                        "Chunk exceeds embedding token limit"
                    )

                chunk_index = len(chunks)

                chunk_id = (
                    f"{part.metadata['document_id']}"
                    f"_{chunk_index}"
                )

                part.id = chunk_id

                part.metadata.update({
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "token_count": token_count
                })

                chunks.append(part)

    return chunks