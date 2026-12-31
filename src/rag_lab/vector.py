"""Identity, workload and value validation for the original exact cosine index."""

import math
from array import array
from dataclasses import dataclass

from rag_lab.documents import Corpus, Tokenizer, stable_digest

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536


@dataclass(frozen=True)
class VectorIndex:
    """Bind a dense index fingerprint to its original corpus and embedding dimensions."""

    corpus_fingerprint: str
    fingerprint: str
    embedding_model: str
    dimensions: int


def checked_vector(values, dimensions):
    """Require a finite real embedding with the requested dimensions and nonzero magnitude."""
    if len(values) != dimensions:
        raise ValueError("Embedding has invalid dimensions")
    vector = array("f", values)
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding has invalid values")
    if not any(vector):
        raise ValueError("Cosine distance requires a nonzero embedding")
    return vector.tolist()


def original_index(corpus: Corpus) -> VectorIndex:
    """Derive the original dense index identity from the corpus and embedding configuration."""
    return VectorIndex(
        corpus.fingerprint,
        stable_digest(
            [corpus.fingerprint, "original", EMBEDDING_MODEL, EMBEDDING_DIMENSION]
        ),
        EMBEDDING_MODEL,
        EMBEDDING_DIMENSION,
    )


def build_workload(corpus: Corpus, tokenizer: Tokenizer):
    """Estimate the Stage 1 build using one embedding request per original passage."""
    index = original_index(corpus)
    return {
        "method": "vector",
        "corpus_version": corpus.version,
        "corpus_fingerprint": corpus.fingerprint,
        "index_fingerprint": index.fingerprint,
        "embedding_model": index.embedding_model,
        "embedding_dimensions": index.dimensions,
        "documents": len(corpus.sources),
        "passages": len(corpus.passages),
        "estimated_requests": len(corpus.passages),
        "estimated_input_tokens": sum(
            len(tokenizer.encode_ordinary(passage.text)) for passage in corpus.passages
        ),
    }
