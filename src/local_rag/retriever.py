from rank_bm25 import BM25Okapi

from local_rag.config import TOP_K
from local_rag.embedder import embed_texts
from local_rag.store import get_all_chunks
from local_rag.store import search as vector_search


def _vector_search(query, top_k):
    """Semantic search: embed the query, cosine-search ChromaDB."""
    query_vector = embed_texts([query])[0]
    return vector_search(query_vector, top_k=top_k)


def _bm25_search(query, top_k):
    """Keyword search: normalize BM25 scores, require ≥2 query tokens matched."""
    chunks = get_all_chunks()
    if not chunks:
        return []

    query_tokens = set(query.lower().split())
    tokenized = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())

    min_matches = min(2, len(query_tokens))
    candidates = [
        i for i in range(len(chunks))
        if scores[i] > 0
        and len(query_tokens & set(tokenized[i])) >= min_matches
    ]
    if not candidates:
        return []

    max_s = max((scores[i] for i in candidates), default=0.0) or 1.0
    order = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]

    return [
        {
            "text": chunks[i]["text"],
            "document_name": chunks[i]["document_name"],
            "score": float(scores[i] / max_s),
        }
        for i in order
    ]


def _fuse(vec_hits, kw_hits, alpha, top_k):
    """Blend vector (1-alpha) and BM25 (alpha) scores. Drop zero-score entries."""
    fused = {}

    for h in vec_hits:
        key = (h["document_name"], h["text"])
        fused[key] = {**h, "score": (1 - alpha) * h["score"]}

    for h in kw_hits:
        key = (h["document_name"], h["text"])
        if key in fused:
            fused[key]["score"] += alpha * h["score"]
        else:
            fused[key] = {**h, "score": alpha * h["score"]}

    nonzero = [h for h in fused.values() if h["score"] > 0]
    ranked = sorted(nonzero, key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def retrieve(query, top_k=TOP_K, alpha=0.5):
    """Hybrid retrieval. alpha=0 → pure vector; alpha=1 → pure BM25; 0.5 → equal."""
    if not query or not query.strip():
        return []

    alpha = max(0.0, min(1.0, alpha))

    return _fuse(
        _vector_search(query, top_k * 2),
        _bm25_search(query, top_k * 2),
        alpha,
        top_k,
    )