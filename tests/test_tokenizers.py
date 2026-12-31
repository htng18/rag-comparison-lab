"""Check that missing tokenizer vocabularies cannot trigger network retrieval."""

import sys
from types import SimpleNamespace

import pytest

from rag_lab.tokenizers import EMBEDDING_ENCODING, cached_encoding


def test_missing_vocab_fails_without_asking_tiktoken_to_fetch(tmp_path, monkeypatch):
    """Require a local cache error before tiktoken attempts to fetch a vocabulary."""

    def unexpected_fetch(name):
        """Fail immediately if the tokenizer attempts to fetch a missing vocabulary."""
        pytest.fail("Missing vocabulary triggered a request")

    monkeypatch.setitem(
        sys.modules, "tiktoken", SimpleNamespace(get_encoding=unexpected_fetch)
    )
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="explicit local provisioning"):
        cached_encoding(EMBEDDING_ENCODING)
