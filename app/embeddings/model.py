import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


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

    def embed_documents(self, documents: list[Document]) -> np.ndarray:

        texts = [
            document.page_content
            for document in documents
        ]

        return self.model.encode(
            texts,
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