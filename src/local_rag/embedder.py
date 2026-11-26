"""Embed text with a cached sentence-transformer model."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from local_rag.config import EMBED_MODEL

DEVICE = "cuda"   

@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL, device=DEVICE, trust_remote_code=True)

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings → list of float lists."""
    if not texts:
        return []
    vectors = _get_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    return [v.tolist() for v in vectors]