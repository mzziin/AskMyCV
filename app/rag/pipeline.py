from dataclasses import dataclass

from app.retrieval.context import optimize_context
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import SearchResult
from app.generation.llm import LLM
from app.generation.prompts import build_prompt


@dataclass
class RAGResponse:
    answer: str
    sources: list[SearchResult]


class RAGPipeline:

    def __init__(self, retriever: Retriever, llm: LLM):
        self.retriever = retriever
        self.llm = llm

    def ask(
        self,
        question: str,
        top_k: int = 3,
        threshold: float | None = None
    ) -> RAGResponse:

        # Retrieval
        results = self.retriever.retrieve(
            question=question,
            top_k=top_k,
            threshold=threshold
        )

        # Context optimization
        results = optimize_context(
            results=results,
            max_chars=6000
        )

        if not results:
            return RAGResponse(
                answer="No relevant information was retrieved.",
                sources=[]
            )

        # Augmentation
        prompt = build_prompt(
            question=question,
            results=results
        )

        # Generation
        answer = self.llm.generate(prompt)

        return RAGResponse(
            answer=answer,
            sources=results
        )