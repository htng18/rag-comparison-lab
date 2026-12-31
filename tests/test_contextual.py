"""Test contextual identities, prefix caching and separation from original evidence."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from rag_lab import contextual
from rag_lab.documents import Corpus, chunk_source, parse_source
from rag_lab.provider import BudgetExceeded, Meter, ProviderError
from rag_lab.vector import original_index


@pytest.fixture
def corpus(tokenizer):
    """Build a small chunked corpus for the contextual index tests."""
    sources = (
        parse_source(
            "D01", "first.md", b"## Spring release\n\nFirst original passage."
        ),
        parse_source(
            "D02", "second.md", b"## Autumn release\n\nSecond original passage."
        ),
    )
    passages = tuple(p for source in sources for p in chunk_source(source, tokenizer))
    return Corpus("test", "current-corpus", sources, passages)


def test_contextual_cache_and_index_identities_track_inputs(corpus, monkeypatch):
    """Check that relevant input changes invalidate the correct identities."""
    index = contextual.contextual_index(corpus)
    assert index != original_index(corpus)
    assert index.embedding_model == original_index(corpus).embedding_model
    assert index.corpus_fingerprint == corpus.fingerprint
    jobs = contextual.context_jobs(corpus)
    payload = json.loads(jobs[0].payload)
    assert payload["document"] == corpus.sources[0].text
    assert payload["chunk"] == corpus.passages[0].text
    assert payload["sections"] == ["Spring release"]

    source = replace(
        corpus.sources[0], text=corpus.sources[0].text + " New release notes."
    )
    changed = replace(
        corpus, sources=(source, corpus.sources[1]), fingerprint="changed-corpus"
    )
    changed_jobs = contextual.context_jobs(changed)
    assert changed_jobs[0].cache_key != jobs[0].cache_key
    assert changed_jobs[1].cache_key == jobs[1].cache_key
    assert contextual.contextual_index(changed) != index

    passage = replace(corpus.passages[0], text="Changed chunk")
    rechunked = replace(corpus, passages=(passage, corpus.passages[1]))
    assert contextual.context_jobs(rechunked)[0].cache_key != jobs[0].cache_key
    monkeypatch.setitem(
        contextual.ENRICHMENT_CONFIG, "prompt_fingerprint", "new-prompt"
    )
    assert contextual.context_jobs(corpus)[0].cache_key != jobs[0].cache_key
    assert contextual.contextual_index(corpus) != index


@pytest.fixture
def fake_build(monkeypatch):
    """Replace database and provider boundaries with observable in-memory doubles."""
    cached = {}
    events = []
    provider = AsyncMock()
    provider.embed.return_value = [1.0, 0.0]
    provider.enrich.return_value = "Generated prefix."
    connection = object()

    async def load_cache(_connection, keys):
        """Read known prefix keys from the fixture cache."""
        return {key: cached[key] for key in keys if key in cached}

    async def save_cache(_connection, key, prefix):
        """Retain the first successful fixture prefix for the cache key."""
        return cached.setdefault(key, prefix)

    @asynccontextmanager
    async def open_provider(meter):
        """Yield the provider double used by contextual build operations."""
        events.append(("open", meter))
        yield provider

    def record(event, **fields):
        """Collect full build event records for assertions."""
        events.append((event, fields))

    monkeypatch.setattr(contextual, "cached_contexts", load_cache)
    monkeypatch.setattr(contextual, "cache_context", save_cache)
    monkeypatch.setattr(contextual, "open_provider", open_provider)
    for name in ("claim_build", "index_ready", "require_corpus", "store_index"):
        monkeypatch.setattr(contextual, name, AsyncMock(return_value=None))
    return connection, cached, provider, events, record


def test_partial_enrichment_is_cached_and_retry_builds_only_contextual_vectors(
    fake_build, corpus, tokenizer
):
    """Verify retry reuses successful enrichment and stores vectors for original passage IDs."""
    connection, cached, provider, events, record = fake_build
    index = contextual.contextual_index(corpus)
    jobs = contextual.context_jobs(corpus)
    provider.enrich.side_effect = [
        "Already generated.",
        ProviderError("Enrichment interrupted"),
    ]

    with pytest.raises(ProviderError, match="Enrichment interrupted"):
        asyncio.run(
            contextual.build_contextual(
                connection, corpus, index, tokenizer, Meter(6, 4000, record), record
            )
        )
    assert cached == {jobs[0].cache_key: "Already generated."}
    provider.embed.assert_not_awaited()
    contextual.store_index.assert_not_awaited()

    provider.enrich.reset_mock(side_effect=True)
    result = asyncio.run(
        contextual.build_contextual(
            connection, corpus, index, tokenizer, Meter(4, 4000, record), record
        )
    )
    assert result == {"status": "built", "passages": 2}
    provider.enrich.assert_awaited_once_with(jobs[1].payload)
    assert [
        tokenizer.decode_with_offsets(call.args[0])[0]
        for call in provider.embed.await_args_list
    ] == [
        "Already generated.\n\n" + corpus.passages[0].text,
        "Generated prefix.\n\n" + corpus.passages[1].text,
    ]
    contextual.store_index.assert_awaited_once_with(
        connection,
        index,
        {passage.passage_id: [1.0, 0.0] for passage in corpus.passages},
    )
    assert ("context_cache", {"hits": 1, "misses": 1}) in events
    assert "Already generated." not in repr(events)


def test_contextual_preflight_and_ready_index_require_complete_prefixes(
    fake_build, corpus, tokenizer
):
    """Check that reuse validates its prefixes and cold builds respect preflight limits."""
    connection, cached, provider, events, record = fake_build
    index = contextual.contextual_index(corpus)

    async def build(requests):
        """Invoke contextual build with the requested fixture allowance."""
        return await contextual.build_contextual(
            connection, corpus, index, tokenizer, Meter(requests, 4000, record), record
        )

    with pytest.raises(BudgetExceeded, match="request limit"):
        asyncio.run(build(5))
    contextual.index_ready.return_value = True
    with pytest.raises(ValueError, match="missing a matching cached prefix"):
        asyncio.run(build(1))
    cached.update(
        {job.cache_key: "Saved prefix." for job in contextual.context_jobs(corpus)}
    )
    assert asyncio.run(build(1)) == {"status": "reused", "passages": 2}
    provider.enrich.assert_not_awaited()
    provider.embed.assert_not_awaited()
    contextual.store_index.assert_not_awaited()
    assert not any(event == "open" for event, _ in events)
