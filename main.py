from pathlib import Path

from dotenv import load_dotenv

from app.ingestion.loader import load_pdf
from app.ingestion.chunker import chunk_text
from app.embeddings.model import EmbeddingModel
from app.retrieval.vector_store import VectorStore
from app.retrieval.retriever import Retriever
from app.generation.llm import LLM
from app.rag.pipeline import RAGPipeline

def build_pipeline() -> RAGPipeline:

        load_dotenv()

        markdown_text = load_pdf(
            Path("data/resume.pdf")
        )

        if not markdown_text.strip():
            raise ValueError("No text extracted from PDF")

        embedding_model = EmbeddingModel()

        # Advanced chunking
        chunks = chunk_text(
            text=markdown_text,
            tokenizer=embedding_model.tokenizer,
            chunk_size=200,
            chunk_overlap=30,
            max_tokens=embedding_model.max_seq_length
        )

        if not chunks:
            raise ValueError("No chunks generated")
        

        embeddings = embedding_model.embed_documents(chunks)

        vector_store = VectorStore()

        vector_store.add_documents(
            chunks=chunks,
            embeddings=embeddings
        )

        retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=vector_store
        )

        return RAGPipeline(
            retriever=retriever,
            llm=LLM()
        )

def main():

    rag_pipeline = build_pipeline()

    # QUERY PIPELINE
    while True:

        question = input(
            "\nAsk a question (or 'exit'): "
        ).strip()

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