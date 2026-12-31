"""Offline-only GraphRAG excerpt from the original project regression tests."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rag_lab import graph
from rag_lab.documents import Corpus, chunk_source, parse_source
from rag_lab.graph_provenance import map_graph_chunks
from rag_lab.provider import BudgetExceeded, Meter
from rag_lab.vector import original_index


def _corpus(tokenizer, identity):
    """Build a labelled fixture corpus with original graph provenance."""
    sources = (
        parse_source(
            f"{identity}-1",
            "guild.md",
            b"## Guild\n\nThe Sable Guild trains harbour workers.\n",
        ),
        parse_source(
            f"{identity}-2",
            "port.md",
            b"## Port\n\nHarbour workers operate the Port of Ash.\n",
        ),
    )
    passages = tuple(
        passage for source in sources for passage in chunk_source(source, tokenizer)
    )
    return Corpus("fixture", identity, sources, passages)


def _chunk(content, filename="guild.md", chunk_id="chunk-1"):
    """Create a native-style GraphRAG chunk result for the mapping tests."""
    return {"chunk_id": chunk_id, "file_path": filename, "content": content}


def test_mapping_keeps_offsets_sections_and_raw_ranks(tokenizer):
    """Check that provenance mapping retains original metadata and uncompressed raw ranks."""
    corpus = _corpus(tokenizer, "fixture")
    guild, port = corpus.sources
    corpus = replace(corpus, sources=(guild, replace(port, text="aaaa")))
    sentence = "The Sable Guild trains harbour workers."
    hits = map_graph_chunks(
        [
            {},
            _chunk(sentence, "unapproved/guild.md"),
            _chunk("Generated description"),
            _chunk("aaa", "port.md"),
            _chunk(sentence),
            _chunk(sentence, chunk_id="chunk-2"),
        ],
        corpus,
    )
    assert [hit.rank for hit in hits] == list(range(1, 7))
    assert [hit.status for hit in hits] == [
        "invalid_chunk",
        "unknown_source",
        "unmapped_text",
        "ambiguous_text",
        "mapped",
        "duplicate_span",
    ]
    original = hits[4].passage
    assert original.span == (guild.document_id, guild.sha256, 10, 49)
    assert original.text == guild.text[original.start : original.end] == sentence
    assert original.sections == ("Guild",)
    assert hits[5].passage == original
    assert map_graph_chunks([_chunk(sentence)] * 40, corpus)[-1].rank == 30
    assert graph.graph_index(corpus).fingerprint != original_index(corpus).fingerprint
    revised = replace(corpus, fingerprint="changed-corpus")
    assert (
        graph.graph_index(corpus).fingerprint != graph.graph_index(revised).fingerprint
    )


def test_graph_callback_latches_budget_exhaustion():
    """Verify a latched callback failure prevents later provider activity."""
    calls = graph._GraphCalls(None)
    attempts = []

    async def over_limit():
        """Raise the budget failure the next callback must observe."""
        attempts.append("started")
        raise BudgetExceeded("request limit")

    async def run():
        """Exercise the first failing callback and verify subsequent admission is closed."""
        for _ in range(2):
            with pytest.raises(BudgetExceeded, match="request limit"):
                await calls.run(over_limit)

    asyncio.run(run())
    assert attempts == ["started"]


def test_incomplete_graph_build_preserves_trace_and_refuses_reuse(
    tokenizer, monkeypatch, tmp_path
):
    """Check that a partial build is diagnosable and cannot serve a later run."""
    corpus = _corpus(tokenizer, "incomplete")
    index = graph.graph_index(corpus)
    events = []

    def record(event, **fields):
        """Capture graph events without writing a live trace."""
        events.append((event, fields))

    @contextmanager
    def environment():
        """Stand in for the isolated PostgreSQL graph environment."""
        yield SimpleNamespace(count=0)

    @asynccontextmanager
    async def open_provider(meter):
        """Yield the inert provider used by the incomplete-build fixture."""
        yield SimpleNamespace(
            embed=AsyncMock(side_effect=BudgetExceeded("limit in startup"))
        )

    def create_rag(index, directory, tokenizer, calls):
        """Build an incomplete native graph double with observable cleanup."""

        async def probe():
            """Return the fixture's simulated native status data."""
            assert calls.phase == "startup"
            try:
                await calls.run(
                    calls.provider.embed, [1], operation="graph_startup_embedding"
                )
            except BudgetExceeded:
                # The startup probe itself may catch and downgrade an embedding error.
                return

        async def finalize():
            """Record native graph cleanup for the failure assertions."""
            assert calls.phase == "finalize"
            with pytest.raises(BudgetExceeded, match="limit in startup"):
                await calls.run(
                    calls.provider.embed, [2], operation="graph_finalize_embedding"
                )
            calls.provider.embed.assert_awaited_once()

        return SimpleNamespace(initialize_storages=probe, finalize_storages=finalize)

    monkeypatch.setattr(graph, "GRAPH_DIRECTORY", tmp_path)
    monkeypatch.setattr(graph, "claim_build", AsyncMock())
    monkeypatch.setattr(graph, "require_corpus", AsyncMock())
    monkeypatch.setattr(graph, "_graph_environment", environment)
    monkeypatch.setattr(graph, "_create_rag", create_rag)
    monkeypatch.setattr(graph, "open_provider", open_provider)

    async def run():
        """Run the interrupted graph build and its rejected reuse attempt."""
        meter = Meter(1, 1, record)
        with pytest.raises(BudgetExceeded, match="limit in startup"):
            await graph.build_graph(None, corpus, index, tokenizer, meter, record)
        assert (tmp_path / index.fingerprint).is_dir()
        with pytest.raises(graph.GraphError, match="missing, stale or incomplete"):
            graph.require_graph_index(index)
        with pytest.raises(graph.GraphError, match="partial storage"):
            await graph.build_graph(None, corpus, index, tokenizer, meter, record)

    asyncio.run(run())
    assert events == [("graph_runtime", {"error_logs": 0})]
