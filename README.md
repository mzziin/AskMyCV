# Resume RAG

A Retrieval-Augmented Generation (RAG) application that processes PDF resumes and answers natural language questions based on their content.

Built from scratch to explore the fundamentals of RAG, semantic search, vector embeddings, and context-based answer generation, with a focus on advanced retrieval techniques and production-grade improvements.

## Features

- PDF-to-Markdown extraction using PyMuPDF.
- Fixed-size text chunking with overlap.
- Local embedding generation using Sentence Transformers.
- In-memory vector storage using NumPy.
- Semantic search using cosine similarity.
- Top-K retrieval with optional similarity threshold filtering.
- Context-based answer generation using Google Gemini.
- Interactive CLI with retrieved chunks and similarity scores.
- Automatic retries with exponential backoff for transient LLM API failures.

## Tech Stack

- **Language:** Python 3.12
- **Document Processing:** PyMuPDF
- **Embedding Model:** all-MiniLM-L6-v2
- **Embedding Framework:** Sentence Transformers, PyTorch
- **Vector Storage:** NumPy
- **LLM:** Google Gemini
- **Environment Management:** python-dotenv

## Architecture

### Indexing Pipeline

```text
PDF Document
    ↓
Markdown Extraction
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
Vector Storage
```

### Query Pipeline

```text
User Question
    ↓
Query Embedding
    ↓
Similarity Search
    ↓
Top-K Retrieval
    ↓
Context Augmentation
    ↓
LLM Generation
    ↓
Answer
```

## Project Structure

```text
resume-rag/
├── app/
│   ├── ingestion/
│   │   ├── loader.py
│   │   └── chunker.py
│   ├── embeddings/
│   │   └── model.py
│   ├── retrieval/
│   │   ├── similarity.py
│   │   ├── vector_store.py
│   │   └── retriever.py
│   ├── generation/
│   │   ├── prompts.py
│   │   └── llm.py
│   └── rag/
│       └── pipeline.py
├── data/
│   └── resume.pdf
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Getting Started

### 1. Create a virtual environment

```bash
python3.12 -m venv env
source env/bin/activate
```

### 2. Install dependencies

Install the CPU version of PyTorch:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash-lite
```

Generate an API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 4. Run the application

Place a PDF resume inside the `data/` directory as `resume.pdf`.

```bash
python main.py
```

The embedding model is automatically downloaded and cached during the first execution.

Enter questions about the resume or type `exit` to quit.

## Future Enhancements

### Document Processing and Indexing

- Recursive, structure-aware and token-aware chunking.
- Document and chunk-level metadata management.
- Embedding model evaluation and optimization.
- Persistent vector storage using ChromaDB.
- Document deduplication and incremental indexing.

### Retrieval Optimization

- Hybrid search combining BM25 and dense vector search.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Query rewriting and multi-query retrieval.
- Context deduplication and token budgeting.

### Generation Improvements

- Advanced prompt engineering and answer grounding.
- Source citations and attribution.
- Conversational RAG with conversation history.
- Automatic LLM model fallback.

### Evaluation and Production Readiness

- RAG evaluation using Ragas.
- Retrieval and generation quality benchmarking.
- Performance and latency benchmarking.
- Embedding and response caching.
- Structured logging and observability.
- Prompt injection defence and document validation.
- Unit, integration and regression testing.

## Current Limitations

- Supports a single PDF resume at a time.
- Embeddings are stored in memory and lost when the application exits.
- Uses brute-force vector search.
- Does not support conversation history or source citations.
- Retrieved document content is sent to Google Gemini for answer generation.

API keys and private documents should not be committed to version control.