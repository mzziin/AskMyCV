import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    @property
    def tokenizer(self):
        return self.model.tokenizer
    
    
    @property
    def max_seq_length(self) -> int:
        max_seq_length = self.model.max_seq_length
        if max_seq_length is None:
            raise RuntimeError("Embedding model does not define a maximum sequence length")
        return max_seq_length

    def __init__(self,model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

    def embed_documents(self, chunks: list[str]) -> np.ndarray:

        return self.model.encode(
            chunks,
            batch_size=8,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def embed_query(self,query: str) -> np.ndarray:

        return self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )