"""Contextual index construction and retrieval-only prefixes."""

import json
from dataclasses import dataclass, replace

from rag_lab.database import (
    cache_context,
    cached_contexts,
    claim_build,
    index_ready,
    require_corpus,
    store_index,
)
from rag_lab.documents import Corpus, Passage, Tokenizer, stable_digest
from rag_lab.provider import (
    ENRICHMENT_CONFIG,
    ENRICHMENT_INSTRUCTIONS,
    LEGACY_PROFILE,
    MAX_EMBEDDING_INPUT,
    MAX_ENRICHMENT_OUTPUT_TOKENS,
    enrichment_model_config,
    open_provider,
)
from rag_lab.vector import VectorIndex, original_index

MAX_PREFIX_TOKENS = 256
CONTEXTUAL_CONFIG = {
    "enrichment": ENRICHMENT_CONFIG,
    "input_format": "document-section-chunk-v1",
    "prefix_separator": "\n\n",
    "max_prefix_embedding_tokens": MAX_PREFIX_TOKENS,
}


@dataclass(frozen=True)
class ContextJob:
    """Bind one original passage to its enrichment input and compatible cache key."""

    passage: Passage
    payload: str
    cache_key: str


def contextual_config(profile):
    """Return the contextual indexing configuration for the selected model profile."""
    return {**CONTEXTUAL_CONFIG, "enrichment": enrichment_model_config(profile)}


def contextual_index(corpus: Corpus, *, profile=LEGACY_PROFILE) -> VectorIndex:
    """Derive a contextual index identity from originals, enrichment settings and corpus scope."""
    original = original_index(corpus)
    return replace(
        original,
        fingerprint=stable_digest(
            [
                original.fingerprint,
                "contextual",
                contextual_config(profile),
                *(["corpus-scoped-prefix-v1"] if corpus.corpus_id is not None else []),
            ]
        ),
    )


def context_jobs(corpus: Corpus, *, profile=LEGACY_PROFILE) -> list[ContextJob]:
    """Build one enrichment payload and cache identity per original passage."""
    sources = {source.document_id: source for source in corpus.sources}
    jobs = []
    for passage in corpus.passages:
        source = sources[passage.document_id]
        payload = json.dumps(
            {
                "document_id": source.document_id,
                "document": source.text,
                "sections": passage.sections,
                "chunk_offsets": [passage.start, passage.end],
                "chunk": passage.text,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        key = stable_digest(
            [
                source.sha256,
                passage.passage_id,
                payload,
                contextual_config(profile),
                *([corpus.fingerprint] if corpus.corpus_id is not None else []),
            ]
        )
        jobs.append(ContextJob(passage, payload, key))
    return jobs


def _checked_prefix(prefix: str, tokenizer: Tokenizer) -> str:
    """Trim a prefix and reject empty, NUL-containing or over-budget enrichment text."""
    text = prefix.strip()
    if (
        not text
        or "\x00" in text
        or len(tokenizer.encode_ordinary(text)) > MAX_PREFIX_TOKENS
    ):
        raise ValueError(
            "Contextual prefix is empty, invalid or exceeds its token limit"
        )
    return text


def _retrieval_texts(jobs, prefixes, tokenizer) -> dict[str, str]:
    """Require validated cached prefixes and join them to originals for retrieval only."""
    if any(job.cache_key not in prefixes for job in jobs):
        raise ValueError("The contextual index is missing a matching cached prefix")
    separator = CONTEXTUAL_CONFIG["prefix_separator"]
    return {
        job.passage.passage_id: _checked_prefix(prefixes[job.cache_key], tokenizer)
        + separator
        + job.passage.text
        for job in jobs
    }


async def contextual_retrieval_texts(
    connection, corpus, tokenizer, *, profile=LEGACY_PROFILE
):
    """Load the profile-specific prefix cache and produce contextual lexical inputs."""
    jobs = context_jobs(corpus, profile=profile)
    prefixes = await cached_contexts(connection, [job.cache_key for job in jobs])
    return _retrieval_texts(jobs, prefixes, tokenizer)


def contextual_workload(
    corpus, embedding_tokenizer, reader_tokenizer, *, profile=LEGACY_PROFILE
):
    """Estimate a cold build locally; provider counts gate actual generation."""
    index = contextual_index(corpus, profile=profile)
    jobs = context_jobs(corpus, profile=profile)
    passage_count = len(jobs)
    return {
        "method": "contextual",
        "corpus_fingerprint": corpus.fingerprint,
        "index_fingerprint": index.fingerprint,
        "embedding_model": index.embedding_model,
        "embedding_dimensions": index.dimensions,
        "documents": len(corpus.sources),
        "passages": passage_count,
        "estimated_requests": 3 * passage_count,
        "estimated_enrichment_input_tokens": sum(
            len(reader_tokenizer.encode_ordinary(ENRICHMENT_INSTRUCTIONS + job.payload))
            for job in jobs
        ),
        "enrichment_output_token_allowance": passage_count
        * MAX_ENRICHMENT_OUTPUT_TOKENS,
        "original_passage_tokens": sum(
            len(embedding_tokenizer.encode_ordinary(job.passage.text)) for job in jobs
        ),
        "max_prefix_embedding_tokens_per_passage": MAX_PREFIX_TOKENS,
        "enrichment": enrichment_model_config(profile),
    }


async def build_contextual(connection, corpus, index, tokenizer, meter, record):
    """Cache successful prefix calls then atomically publish the contextual vectors."""
    profile = getattr(meter, "model_profile", LEGACY_PROFILE)
    if index != contextual_index(corpus, profile=profile):
        raise ValueError("Contextual build settings do not match the index identity")
    await claim_build(connection, index)
    status = await index_ready(connection, index)
    if status is False:
        raise ValueError(
            "An incomplete or incompatible contextual index already exists"
        )
    await require_corpus(connection, corpus)
    jobs = context_jobs(corpus, profile=profile)
    prefixes = await cached_contexts(connection, [job.cache_key for job in jobs])
    if status is True:
        _retrieval_texts(jobs, prefixes, tokenizer)
        record("context_cache", hits=len(jobs), misses=0)
        return {"status": "reused", "passages": len(jobs)}

    missing = [job for job in jobs if job.cache_key not in prefixes]
    for prefix in prefixes.values():
        _checked_prefix(prefix, tokenizer)
    record("context_cache", hits=len(jobs) - len(missing), misses=len(missing))
    meter.require(
        len(jobs) + 2 * len(missing),
        len(jobs) + len(missing) * (MAX_ENRICHMENT_OUTPUT_TOKENS + 1),
    )

    vectors = {}
    async with open_provider(meter) as provider:
        for job in missing:
            generated = _checked_prefix(await provider.enrich(job.payload), tokenizer)
            prefix = await cache_context(connection, job.cache_key, generated)
            prefixes[job.cache_key] = _checked_prefix(prefix, tokenizer)
            record(
                "context_cached",
                passage_id=job.passage.passage_id,
                cache_key=job.cache_key,
                context_fingerprint=stable_digest(prefixes[job.cache_key]),
            )

        inputs = {
            passage_id: tokenizer.encode_ordinary(text)
            for passage_id, text in _retrieval_texts(jobs, prefixes, tokenizer).items()
        }
        if any(
            not 1 <= len(tokens) <= MAX_EMBEDDING_INPUT for tokens in inputs.values()
        ):
            raise ValueError("A contextual passage exceeds the embedding input limit")
        meter.require(len(inputs), sum(map(len, inputs.values())))
        for passage_id, tokens in inputs.items():
            vector = await provider.embed(tokens)
            vectors[passage_id] = vector
            record("passage_embedded", passage_id=passage_id, vector=vector)

    await store_index(connection, index, vectors)
    record("index_committed", passages=len(vectors))
    return {"status": "built", "passages": len(vectors)}
