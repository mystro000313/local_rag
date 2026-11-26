"""Tests for pipeline.py — no real LLM calls, no network."""
from unittest.mock import patch

import pytest

from local_rag.embedder import embed_texts
from local_rag.pipeline import ask, build_prompt, ingest
from local_rag.store import add_chunks, reset

# ---------- build_prompt: pure function ----------

def test_build_prompt_contains_context_and_question():
    hits = [
        {"text": "cats are mammals", "score": 0.9, "document_name": "a.txt"},
        {"text": "dogs bark", "score": 0.8, "document_name": "b.txt"},
    ]
    prompt = build_prompt("are cats mammals?", hits)

    assert "cats are mammals" in prompt
    assert "dogs bark" in prompt
    assert "are cats mammals?" in prompt


def test_build_prompt_numbers_chunks():
    hits = [
        {"text": "alpha", "score": 0.9, "document_name": "a.txt"},
        {"text": "beta",  "score": 0.8, "document_name": "b.txt"},
        {"text": "gamma", "score": 0.7, "document_name": "c.txt"},
    ]
    prompt = build_prompt("q", hits)
    assert "[1] alpha" in prompt
    assert "[2] beta" in prompt
    assert "[3] gamma" in prompt
    # ordering matters — alpha must come before beta before gamma
    assert prompt.index("[1]") < prompt.index("[2]") < prompt.index("[3]")


def test_build_prompt_preserves_grounding_rule():
    prompt = build_prompt("q", [{"text": "x", "score": 0.9, "document_name": "d"}])
    assert "ONLY the context" in prompt
    assert "I don't know" in prompt


def test_build_prompt_with_empty_hits():
    """No hits → prompt still renders, context block is empty. Must not crash."""
    prompt = build_prompt("what is X?", [])
    assert "what is X?" in prompt
    assert "ONLY the context" in prompt
    assert "[1]" not in prompt  # no citations when nothing retrieved


# ---------- ingest: real files, real embed, real store (no LLM) ----------

def test_ingest_returns_chunk_count(tmp_path):
    f = tmp_path / "note.txt"
    f.write_text("The sky is blue. Grass is green. Water is wet.", encoding="utf-8")
    reset()
    n = ingest(f)
    assert n >= 1
    assert isinstance(n, int)


def test_ingest_stores_document_name(tmp_path):
    """ingest() must tag every chunk with the source filename for attribution."""
    f = tmp_path / "handbook.txt"
    f.write_text("paragraph one. " * 100, encoding="utf-8")
    reset()
    ingest(f)

    from local_rag.retriever import retrieve
    hits = retrieve("paragraph one", top_k=1)
    assert hits
    assert hits[0]["document_name"] == "handbook.txt"


def test_ingest_empty_file_returns_zero(tmp_path):
    """Empty file → chunk_text returns [] → ingest returns 0 without touching store."""
    f = tmp_path / "empty.txt"
    f.write_text("", encoding="utf-8")
    reset()
    n = ingest(f)
    assert n == 0


def test_ingest_unsupported_suffix_raises(tmp_path):
    """Unsupported file types must propagate loader's ValueError."""
    f = tmp_path / "x.md"
    f.write_text("hi", encoding="utf-8")
    reset()
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest(f)


def test_ingest_large_file_multiple_chunks(tmp_path):
    """Force chunker to emit >1 chunk (size default = 500)."""
    f = tmp_path / "big.txt"
    f.write_text("word " * 500, encoding="utf-8")   # ~2500 chars → several chunks
    reset()
    n = ingest(f)
    assert n > 1


# ---------- ask: wiring test (mock the LLM) ----------

def test_ask_returns_generator():
    """ask() must return a generator, not a string."""
    reset()
    chunks = ["the cat is warm"]
    add_chunks("x.txt", chunks, embed_texts(chunks), {"document_name": "x.txt"})

    with patch("local_rag.pipeline.stream_answer") as mock_stream:
        mock_stream.return_value = iter(["ok"])
        gen = ask("is the cat warm?")
        # generator protocol
        assert hasattr(gen, "__iter__")
        assert hasattr(gen, "__next__")
        assert "".join(gen) == "ok"


def test_ask_retrieves_then_builds_prompt_then_streams():
    """Verify the exact wiring: retrieve → build_prompt → stream_answer."""
    reset()
    chunks = ["alpha beta gamma"]
    add_chunks("doc.txt", chunks, embed_texts(chunks), {"document_name": "doc.txt"})

    with patch("local_rag.pipeline.stream_answer") as mock_stream:
        mock_stream.return_value = iter(["answer"])
        list(ask("what about beta?"))

    # exactly one call to stream_answer
    mock_stream.assert_called_once()
    # the prompt passed to stream_answer must contain our chunk + the question
    prompt_arg = mock_stream.call_args.args[0]
    assert "alpha beta gamma" in prompt_arg
    assert "what about beta?" in prompt_arg
    assert "ONLY the context" in prompt_arg


def test_ask_respects_top_k():
    """top_k must flow through to retrieve() — not be silently ignored."""
    reset()
    chunks = [f"chunk number {i}" for i in range(10)]
    add_chunks("d.txt", chunks, embed_texts(chunks), {"document_name": "d.txt"})

    with patch("local_rag.pipeline.stream_answer") as mock_stream:
        mock_stream.return_value = iter(["x"])
        list(ask("chunk", top_k=2))

    prompt_arg = mock_stream.call_args.args[0]
    # with top_k=2, we should see [1] and [2] but NOT [3]
    assert "[1]" in prompt_arg
    assert "[2]" in prompt_arg
    assert "[3]" not in prompt_arg


def test_ask_on_empty_store_does_not_crash():
    """Empty store → retrieve returns [] → build_prompt handles it → stream still called."""
    reset()
    with patch("local_rag.pipeline.stream_answer") as mock_stream:
        mock_stream.return_value = iter(["I don't know based on the provided documents."])
        answer = "".join(ask("anything?"))
    assert "I don't know" in answer
    mock_stream.assert_called_once()


# ---------- integration: full ingest → ask path (mocked LLM) ----------

def test_full_ingest_then_ask(tmp_path):
    """End-to-end: write file → ingest → ask → verify LLM got the right context."""
    f = tmp_path / "facts.txt"
    f.write_text("The Eiffel Tower is 330 metres tall. It was built in 1889.",
                 encoding="utf-8")
    reset()
    n = ingest(f)
    assert n >= 1

    with patch("local_rag.pipeline.stream_answer") as mock_stream:
        mock_stream.return_value = iter(["330 metres."])
        answer = "".join(ask("How tall is the Eiffel Tower?"))

    assert answer == "330 metres."
    prompt_arg = mock_stream.call_args.args[0]
    assert "330 metres" in prompt_arg           # retrieved chunk reached the prompt
    assert "How tall" in prompt_arg              # user question reached the prompt