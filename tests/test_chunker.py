import pytest

from local_rag.chunker import chunk_text


def test_short_text_single_chunk():
    assert chunk_text("hello world", size=100, overlap=10) == ["hello world"]


def test_overlap():
    chunks = chunk_text("abcdefghij", size=4, overlap=2)
    assert chunks[0] == "abcd"
    assert chunks[1] == "cdef"
    assert all(len(c) <= 4 for c in chunks)


def test_empty_input():
    assert chunk_text("", size=100, overlap=10) == []


def test_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("abc", size=10, overlap=10)