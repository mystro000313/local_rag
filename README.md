# local-rag

A modular, test-driven Retrieval-Augmented Generation (RAG) pipeline that runs entirely locally. Ingest PDFs or text files, perform hybrid retrieval, and generate grounded answers without external API calls.

![Demo](assets/demo.gif)

<details>
<summary>View static screenshot</summary>

![Screenshot](assets/demo.png)

</details>

## Design Philosophy

This project is built as an installable Python package rather than a monolithic script. It emphasizes strict module boundaries, testability, and local-first execution.

- **Decoupled architecture:** Each stage of the RAG pipeline (loading, chunking, embedding, retrieval, generation) is isolated.
- **Hybrid retrieval:** Combines dense semantic search (cosine vector space) with sparse keyword search (BM25) using a tunable fusion parameter (α).
- **Test-driven:** 37 unit and integration tests cover chunking logic, embedding constraints, database isolation, and fusion mathematics.

## Architecture

![Architecture](assets/architecture.png)

| Module | Responsibility |
|--------|----------------|
| `loader` | Extracts and cleans text from PDFs (PyMuPDF) or TXT files |
| `chunker` | Splits text into overlapping windows for context retention |
| `embedder` | Generates dense vectors using Qwen3-Embedding (1024-dim) |
| `store` | Manages ChromaDB persistence with explicitly configured cosine distance |
| `retriever` | Executes BM25 + vector queries and fuses the results |
| `pipeline` | Orchestrates the ingest and query workflows |
| `llm` | Streams generated text from the local Ollama instance |
| `app.py` | Streamlit web interface |

## Project Structure

```text
local-rag/
├── assets/                  # Demo GIF, screenshot, and architecture diagram
├── data/                    # Local databases and uploaded documents (gitignored)
├── src/
│   └── local_rag/
│       ├── config.py        # Global constants (models, chunk size, paths)
│       ├── loader.py        # PDF/TXT text extraction and cleaning
│       ├── chunker.py       # Overlapping text splitting
│       ├── embedder.py      # Qwen3-Embedding wrapper
│       ├── store.py         # ChromaDB persistence
│       ├── retriever.py     # Hybrid BM25 + vector search fusion
│       ├── llm.py           # Ollama streaming generation
│       └── pipeline.py      # Glue code (ingest and ask functions)
├── tests/                   # Pytest suite 
├── app.py                   # Streamlit UI entry point
├── pyproject.toml           # Dependencies and project metadata
└── README.md
```
## Features

- **RAG-Optimized Stack:** Uses Qwen3-Embedding-0.6B for high-precision retrieval and granite4:micro for instruction-following generation.
- **Tunable Hybrid Search:** Resolves the disconnect between semantic meaning and exact keyword matches.
- **Test Isolation:** The test suite runs against an ephemeral database (`RAG_STORE_PATH`), ensuring production data remains untouched during development.
- **Local & Secure:** Zero external network requests during inference. All data stays on the local machine.

## Quickstart

```bash
# 1. Install dependencies
uv sync

# 2. Start the local LLM server (requires Ollama installed)
ollama serve
ollama pull granite4:micro

# 3. Launch the interface
uv run streamlit run app.py
```

Access the UI at the URL provided by Streamlit (typically `http://localhost:8501`).

## Sample Queries

Evaluated against the 92-page *Cordis* paper (arXiv:2608.25512):

| Question | Expected Answer |
|----------|-----------------|
| What are the two orthogonal dimensions of the dynamic-composition problem? | Temporal (reverting side effects) and Spatial (managing dependencies). |
| How does Cordis handle side effects on removal? | It pairs each effect with an inverse, preventing propagation to dependents. |
| What is the definition of temporal composability? | Recovering the shared environment to its pre-composition state upon unloading. |
| How does spatial composability manage dependencies? | Addresses the dependency injection problem via type-level tracking and runtime coeffect mediation. |

## Configuration

Key settings are defined in `local_rag/config.py`:

| Setting | Purpose |
|---------|---------|
| `EMBED_MODEL` | Sentence-transformer model name (Qwen/Qwen3-Embedding-0.6B) |
| `OLLAMA_MODEL` | Local LLM used for generation (granite4:micro) |
| `OLLAMA_HOST` | Ollama server endpoint |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Text chunking parameters |
| `TOP_K` | Number of retrieved chunks sent to the LLM |
| `RAG_STORE_PATH` | ChromaDB storage path (overridden during tests) |

## Known Limitations

- **PDF Extraction:** While PyMuPDF handles prose exceptionally well, dense mathematical tables (e.g., the Transformer paper) can yield fragmented chunks.
- **Model Scale:** Granite 3B provides strong results for its size, but may occasionally fail on complex semantic inversions. Upgrading to `qwen2.5:3b` is supported via a single config change.
- **Evaluation:** The sample queries above are qualitative functional checks. A formal evaluation would require a labeled QA dataset and retrieval metrics (e.g., recall@k).

## Development

```bash
# Run the test suite (isolated database)
uv run pytest

# Static analysis
uv run ruff check .
```

## License

MIT
