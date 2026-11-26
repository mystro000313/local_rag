import os

import chromadb
from chromadb.errors import NotFoundError

from local_rag.config import TOP_K

_client = None
_STORE_PATH = os.environ.get("RAG_STORE_PATH", "data/chroma")


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=_STORE_PATH)
    return _client

def _collection():
    return _get_client().get_or_create_collection(
        "docs",
        metadata={"hnsw:space": "cosine"},
    )
def add_chunks(doc_id, chunks, vectors, metadata):
    if len(chunks) != len(vectors):
        raise ValueError(
            f"chunks ({len(chunks)}) and vectors ({len(vectors)}) length mismatch"
        )

    ids = [f"{doc_id}::{i}" for i in range(len(chunks))]
    metas = [{**metadata, "chunk_index": i} for i in range(len(chunks))]

    _collection().upsert(          
        ids=ids,
        documents=chunks,
        embeddings=vectors,
        metadatas=metas,
    )

def search(query_vector, top_k = TOP_K):
    res = _collection().query(query_embeddings=[query_vector], n_results=top_k)
    return [
        {
            "text": res["documents"][0][i],
            "score": 1 - res["distances"][0][i],
            "document_name": res["metadatas"][0][i].get("document_name", "?"),
        }
        for i in range(len(res["ids"][0]))
    ]


def count():
    return _collection().count()


def reset():
    try:
        _get_client().delete_collection("docs")
    except NotFoundError:
        return


def list_documents():
    """Return [{document_name, chunk_count}, ...] for every doc in the store."""
    got = _collection().get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in got["metadatas"]:
        name = meta.get("document_name", "?")
        counts[name] = counts.get(name, 0) + 1
    return [{"document_name": k, "chunk_count": v} for k, v in sorted(counts.items())]


def delete_document(doc_id):
    """Remove every chunk whose document_name == doc_id."""
    _collection().delete(where={"document_name": doc_id})


def get_all_chunks():
    """Return every chunk with text + document_name. Used to build the BM25 index."""
    got = _collection().get(include=["documents", "metadatas"])
    return [
        {
            "text": got["documents"][i],
            "document_name": got["metadatas"][i].get("document_name", "?"),
        }
        for i in range(len(got["ids"]))
    ]