from local_rag.embedder import _get_model, embed_texts


def test_empty():
    assert embed_texts([]) == []


def test_shape_and_dim():
    out = embed_texts(["hello", "world"])
    assert len(out) == 2
    assert len(out[0]) == 384
    assert isinstance(out[0][0], float)


def test_similarity_sanity():
    a, b, c = embed_texts(["a cat", "a kitten", "an airplane"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert dot(a, b) > dot(a, c)


def test_model_is_cached():
    assert _get_model() is _get_model()