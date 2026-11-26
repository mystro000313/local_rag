from local_rag.embedder import embed_texts
from local_rag.store import add_chunks, count, reset, search


def test_roundtrip():
    reset()
    chunks = ["the cat sat", "the dog ran", "an airplane flew"]
    vecs = embed_texts(chunks)
    add_chunks("t1", chunks, vecs, {"document_name": "t1.txt"})

    assert count() == 3

    hits = search(embed_texts(["a kitten"])[0], top_k=1)
    assert len(hits) == 1
    assert hits[0]["text"] == "the cat sat"          # cat should match kitten
    assert hits[0]["document_name"] == "t1.txt"
    assert 0 <= hits[0]["score"] <= 1
    
def test_collection_uses_cosine_distance():
    from local_rag.store import _collection
    meta = _collection().metadata or {}
    assert meta.get("hnsw:space") == "cosine"