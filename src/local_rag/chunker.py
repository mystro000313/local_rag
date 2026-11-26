from local_rag.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks of `size` chars, stepping by size - overlap."""
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be smaller than size ({size})")

    chunks = []
    step = size - overlap

    for start in range(0, len(text), step):
        piece = text[start:start + size]
        if piece:
            chunks.append(piece)

    return chunks