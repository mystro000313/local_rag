from pathlib import Path

import pytest

from local_rag.loader import load_text


def test_load_txt(tmp_path: Path):
    f = tmp_path / "sample.txt"
    f.write_text("hello world", encoding="utf-8")
    assert load_text(f) == "hello world"


def test_unsupported_suffix(tmp_path: Path):
    f = tmp_path / "x.md"
    f.write_text("x")
    with pytest.raises(ValueError):
        load_text(f)