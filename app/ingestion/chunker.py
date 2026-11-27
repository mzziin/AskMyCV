def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size"
        )

    chunks = []

    step = chunk_size - chunk_overlap

    for start in range(0, len(text), step):
        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(text):
            break

    return chunks