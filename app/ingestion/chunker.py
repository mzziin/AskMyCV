from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter
)
from transformers import PreTrainedTokenizerBase


def chunk_text(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = 200,
    chunk_overlap: int = 30,
    max_tokens: int = 256
) -> list[str]:

    if not text.strip():
        return []

    # Split by Markdown headings
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
            ("####", "h4"),
            ("#####", "h5"),
            ("######", "h6")
        ],
        strip_headers=True
    )

    sections = markdown_splitter.split_text(text)

    # Create token-aware recursive splitter
    recursive_splitter = (
        RecursiveCharacterTextSplitter
        .from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    )

    chunks = []

    for section in sections:

        # Preserve heading hierarchy
        headings = " > ".join(
            section.metadata[f"h{i}"]
            for i in range(1, 7)
            if f"h{i}" in section.metadata
        )

        # Split oversized sections
        parts = recursive_splitter.split_text(
            section.page_content
        )

        for part in parts:

            chunk = (
                f"{headings}\n\n{part}"
                if headings else part
            )

            # Validate the actual embedding token limit
            token_count = len(
                tokenizer.encode(
                    chunk,
                    add_special_tokens=True,
                    truncation=False
                )
            )

            if token_count > max_tokens:
                raise ValueError(
                    f"Chunk exceeds token limit: "
                    f"{token_count}/{max_tokens}"
                )

            chunks.append(chunk)

    return chunks