from app.retrieval.vector_store import SearchResult


def optimize_context(
    results: list[SearchResult],
    max_chars: int = 6000
) -> list[SearchResult]:

    if max_chars <= 0:
        raise ValueError("Context budget must be positive")

    selected = []
    seen_texts = set()
    total_chars = 0

    for result in results:

        text = result.text.strip()

        if not text:
            continue

        # Normalize whitespace for duplicate detection
        normalized = " ".join(text.split()).casefold()

        if normalized in seen_texts:
            continue

        # Enforce context budget
        if total_chars + len(text) > max_chars:
            continue

        selected.append(result)

        seen_texts.add(normalized)

        total_chars += len(text)

    return selected