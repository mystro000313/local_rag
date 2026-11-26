from pathlib import Path

from local_rag.chunker import chunk_text
from local_rag.embedder import embed_texts
from local_rag.llm import stream_answer
from local_rag.loader import load_text
from local_rag.retriever import retrieve
from local_rag.store import add_chunks

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, reply exactly with: "I don't know based on the provided documents."
Do not infer, invert, or extrapolate. Quote the text directly where possible.

Context:
{context}

Question: {question}

Answer:"""


def ingest(pdf_path):
    """Load, chunk, embed and store a document. Returns number of chunks stored."""
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    text = load_text(path)

    if not text or not text.strip():
        return 0

    chunks = chunk_text(text)

    if not chunks:
        return 0

    vectors = embed_texts(chunks)

    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Embedding count mismatch: {len(vectors)} vectors "
            f"for {len(chunks)} chunks"
        )

    doc_id = path.name

    metadata = {
        "document_name": doc_id,
        "source_path": str(path.resolve()),
    }

    add_chunks(
        doc_id=doc_id,
        chunks=chunks,
        vectors=vectors,
        metadata=metadata,
    )

    return len(chunks)


def build_prompt(question, hits):
    """Build the RAG prompt from the question and retrieved chunks."""
    if not hits:
        context = "No relevant context was found."
    else:
        context_parts = [
            f"[{idx}] {hit['text'].strip()}"
            for idx, hit in enumerate(hits, start=1)
        ]
        context = "\n\n".join(context_parts)

    return PROMPT_TEMPLATE.format(
        context=context,
        question=question.strip(),
    )


def ask(question, top_k= 3):
    """Retrieve relevant chunks, build prompt, and stream the answer."""
    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    # 1. Retrieve relevant context
    hits = retrieve(question, top_k=top_k)

    # 2. Build the grounded prompt
    #    build_prompt already handles the case when hits is empty
    prompt = build_prompt(question, hits)

    # 3. Stream the answer from the LLM
    return stream_answer(prompt)