from collections import defaultdict

from app.retrieval.vector_store import SearchResult


def reciprocal_rank_fusion(
    rankings: list[list[SearchResult]],
    top_k: int = 3,
    k: int = 60
) -> list[SearchResult]:

    if top_k <= 0 or k <= 0:
        raise ValueError("Top K and k must be positive")

    scores: dict[str, float] = defaultdict(float)

    documents = {}

    for ranking in rankings:

        seen = set()

        for rank, result in enumerate(
            ranking,
            start=1
        ):

            chunk_id = result.chunk_id

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            scores[chunk_id] += 1 / (k + rank)

            documents[chunk_id] = result.document

    ranked_ids = sorted(
        scores,
        key=scores.__getitem__,
        reverse=True
    )

    return [
        SearchResult(
            document=documents[chunk_id],
            score=scores[chunk_id]
        )
        for chunk_id in ranked_ids[:top_k]
    ]