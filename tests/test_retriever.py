import pytest

from local_rag.retriever import _fuse


def test_fuse_empty_inputs():
    """Both retrievers return nothing → empty result, no crash."""
    assert _fuse([], [], alpha=0.5, top_k=3) == []


def test_fuse_vector_only():
    """No BM25 hits → pure vector ranking preserved, scaled by (1-alpha)."""
    vec = [{"text": "A", "document_name": "d", "score": 1.0}]
    out = _fuse(vec, [], alpha=0.5, top_k=3)
    assert len(out) == 1
    assert out[0]["text"] == "A"
    assert out[0]["score"] == pytest.approx(0.5)   # 0.5 * 1.0


def test_fuse_bm25_only():
    """No vector hits → pure BM25 ranking preserved, scaled by alpha."""
    kw = [{"text": "A", "document_name": "d", "score": 1.0}]
    out = _fuse([], kw, alpha=0.5, top_k=3)
    assert out[0]["score"] == pytest.approx(0.5)


def test_fuse_both_lists_same_chunk_scores_add():
    """Chunk in both retrievers → (1-a)*vec + a*bm25."""
    vec = [{"text": "A", "document_name": "d", "score": 0.8}]
    kw  = [{"text": "A", "document_name": "d", "score": 0.6}]
    out = _fuse(vec, kw, alpha=0.5, top_k=1)
    assert out[0]["score"] == pytest.approx(0.5 * 0.8 + 0.5 * 0.6)  # 0.7


def test_fuse_ranks_by_combined_score():
    """The worked example from the lesson — exact numbers."""
    vec = [
        {"text": "A", "document_name": "d", "score": 0.9},
        {"text": "B", "document_name": "d", "score": 0.6},
    ]
    kw = [
        {"text": "B", "document_name": "d", "score": 1.0},
        {"text": "C", "document_name": "d", "score": 0.8},
    ]
    out = _fuse(vec, kw, alpha=0.5, top_k=3)
    # B in both → highest; then A (0.45) > C (0.40)
    assert [h["text"] for h in out] == ["B", "A", "C"]
    assert out[0]["score"] == pytest.approx(0.5 * 0.6 + 0.5 * 1.0)  # 0.80
    assert out[1]["score"] == pytest.approx(0.45)
    assert out[2]["score"] == pytest.approx(0.40)


def test_fuse_alpha_zero_is_pure_vector():
    """alpha=0 → BM25 contributes nothing; only vector hits survive (weighted 1.0)."""
    vec = [{"text": "A", "document_name": "d", "score": 0.9}]
    kw  = [{"text": "B", "document_name": "d", "score": 1.0}]
    out = _fuse(vec, kw, alpha=0.0, top_k=5)
    assert len(out) == 1                 # B has score 0, dropped from results
    assert out[0]["text"] == "A"
    assert out[0]["score"] == pytest.approx(0.9)


def test_fuse_alpha_one_is_pure_bm25():
    """alpha=1 → vector contributes nothing; only BM25 hits survive (weighted 1.0)."""
    vec = [{"text": "A", "document_name": "d", "score": 0.9}]
    kw  = [{"text": "B", "document_name": "d", "score": 1.0}]
    out = _fuse(vec, kw, alpha=1.0, top_k=5)
    assert len(out) == 1
    assert out[0]["text"] == "B"
    assert out[0]["score"] == pytest.approx(1.0)


def test_fuse_top_k_limits_output():
    """top_k truncates — even if input has more hits."""
    vec = [{"text": f"v{i}", "document_name": "d", "score": 1.0 - i * 0.1}
           for i in range(5)]
    out = _fuse(vec, [], alpha=0.5, top_k=2)
    assert len(out) == 2


def test_fuse_dedupes_by_document_and_text():
    """Same (document_name, text) from both lists = one output row, not two."""
    vec = [{"text": "A", "document_name": "d", "score": 0.9}]
    kw  = [{"text": "A", "document_name": "d", "score": 0.5}]
    out = _fuse(vec, kw, alpha=0.5, top_k=5)
    assert len(out) == 1           # not duplicated


def test_fuse_different_documents_same_text_are_distinct():
    """Same text from two different documents = two separate rows."""
    vec = [{"text": "A", "document_name": "doc1", "score": 0.9}]
    kw  = [{"text": "A", "document_name": "doc2", "score": 0.9}]
    out = _fuse(vec, kw, alpha=0.5, top_k=5)
    assert len(out) == 2
    assert {h["document_name"] for h in out} == {"doc1", "doc2"}