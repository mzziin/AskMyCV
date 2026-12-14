import argparse
from pathlib import Path

import os

from dotenv import load_dotenv

from app.embeddings.model import EmbeddingModel
from app.generation import llm
from app.ingestion.indexer import Indexer
from app.retrieval.retriever import Retriever
from app.generation.llm import LLM
from app.retrieval.reranker import Reranker
from app.rag.pipeline import RAGPipeline
from app.retrieval.query_expander import QueryExpander


def build_pipeline(force: bool = False) -> RAGPipeline:

    load_dotenv()

    # Initialize embedding model
    embedding_model = EmbeddingModel()

    # Initialize indexing pipeline
    indexer = Indexer(
        embedding_model=embedding_model
    )

    # Index or reuse existing collection
    vector_store = indexer.index(
        file_path=Path("data/resume.pdf"),
        force=force
    )

    llm = LLM()

    reranker = (
        Reranker()
        if os.getenv("RERANKING", "true").lower() == "true"
        else None
    )

    query_expander = (
        QueryExpander(llm=llm)
        if os.getenv("QUERY_EXPANSION", "false").lower() == "true"
        else None
    )

    # Initialize retriever
    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        hybrid=os.getenv(
            "HYBRID_SEARCH", "true"
        ).lower() == "true",
        reranker=reranker,
        query_expander=query_expander
    )

    print(f"Embedding model: {embedding_model.model_name}")
    print(f"Total chunks: {vector_store.count()}")
    print(f"Hybrid search: {retriever.hybrid}")
    print(f"Reranking: {reranker is not None}")
    print(f"Query expansion: {query_expander is not None}")


    # Initialize RAG pipeline
    return RAGPipeline(
        retriever=retriever,
        llm=LLM()
    )


def main():

    parser = argparse.ArgumentParser(
        description="Resume RAG Application"
    )

    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force document reindexing"
    )

    args = parser.parse_args()

    rag_pipeline = build_pipeline(
        force=args.reindex
    )

    print("Type 'exit' to quit.")

    while True:

        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            response = rag_pipeline.ask(
                question=question,
                top_k=3
            )

            print("\n--- Answer ---")
            print(response.answer)

        except Exception as error:

            print(f"\nRequest failed: {error}")


if __name__ == "__main__":
    main()