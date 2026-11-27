import numpy as np

def calculate_similarity(query_embedding: np.ndarray, document_embeddings: np.ndarray) -> np.ndarray:

    if query_embedding.ndim != 1:
        raise ValueError("Query embedding must be a 1D vector")

    if document_embeddings.ndim != 2:
        raise ValueError("Document embeddings must be a 2D matrix")

    if query_embedding.shape[0] != document_embeddings.shape[1]:
        raise ValueError("Embedding dimensions must match")

    # Dot product is equivalent to cosine similarity
    # because both inputs are already normalized.
    scores = document_embeddings @ query_embedding

    return scores


def rank_by_similarity(scores: np.ndarray) -> np.ndarray:
    return np.argsort(scores)[::-1]