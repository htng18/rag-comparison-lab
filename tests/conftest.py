"""Supply deterministic byte-token fixtures to the releasable offline tests."""

import pytest


class ByteTokenizer:
    """Small deterministic test tokenizer, including split UTF-8 code points."""

    name = "test-utf8"

    def encode_ordinary(self, text):
        """Encode fixture text as UTF-8 byte values."""
        return list(text.encode("utf-8"))

    def decode_with_offsets(self, tokens):
        """Decode fixture bytes and map token positions back to character offsets."""
        text = bytes(tokens).decode("utf-8")
        return text, [
            index for index, char in enumerate(text) for _ in char.encode("utf-8")
        ]


@pytest.fixture
def tokenizer():
    """Provide an offline tokenizer with reproducible token counts and offsets."""
    return ByteTokenizer()
