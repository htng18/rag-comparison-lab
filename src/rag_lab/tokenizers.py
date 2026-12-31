"""Load the tokenizer vocabulary from the locally provisioned tiktoken cache."""

import hashlib
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

EMBEDDING_ENCODING = "cl100k_base"
READER_ENCODING = "o200k_base"
VOCABULARY_SHA256 = {
    EMBEDDING_ENCODING: "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    READER_ENCODING: "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}


def cached_encoding(name):
    """Open the exact tokenizer vocabulary from the verified cache without a download."""
    import tiktoken

    url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
    cache_dir = os.environ.get(
        "TIKTOKEN_CACHE_DIR",
        os.environ.get(
            "DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")
        ),
    )
    vocabulary = Path(cache_dir) / hashlib.sha1(url.encode()).hexdigest()
    if not cache_dir or not vocabulary.is_file():
        raise ValueError(
            f"Tokenizer vocabulary {name} needs explicit local provisioning"
        )
    if hashlib.sha256(vocabulary.read_bytes()).hexdigest() != VOCABULARY_SHA256[name]:
        raise ValueError(f"Tokenizer vocabulary {name} failed its checksum")
    return tiktoken.get_encoding(name), version("tiktoken")
