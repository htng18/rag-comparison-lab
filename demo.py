"""Exercise five existing reader paths with entirely synthetic local fixtures."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

from rag_lab import cli, contextual, graph
from rag_lab.documents import Corpus, chunk_source, parse_source, stable_digest
from rag_lab.evidence import ANSWER_CONTRACT_VERSION
from rag_lab.provider import EXPANDED_PROFILE, Meter
from rag_lab.vector import EMBEDDING_DIMENSION

METHODS = ("vector", "hybrid", "contextual", "graph", "agentic")
QUESTION = "How many keys are in the cabinet marked on the amber gallery plan?"
MISSING = "What date was the cabinet last cleaned?"
PREFIX = "Fixture prefix for retrieval only."


class FixtureTokenizer:
    """Count ASCII bytes reproducibly in this miniature fixture."""

    name = "demo-ascii"

    def encode_ordinary(self, text):
        """Encode text as ASCII bytes for predictable fixture token counts."""
        return list(text.encode("ascii"))

    def decode_with_offsets(self, tokens):
        """Decode fixture ASCII tokens and return their offsets in the text."""
        return bytes(tokens).decode("ascii"), list(range(len(tokens)))


class FixtureConnection:
    """Return deterministic rows at the PostgreSQL boundary."""

    def __init__(self, corpus, index, prefixes):
        """Retain the fixture corpus, index identity and contextual prefix cache."""
        self.corpus = corpus
        self.index = index
        self.prefixes = prefixes
        self.dense_queries = 0

    async def fetchval(self, sql, *args):
        """Return values only for the readiness and inventory queries used by the demo."""
        if "FROM rag_lab_vector_indexes" in sql:
            assert args[:2] == (self.corpus.fingerprint, self.index.fingerprint)
        elif "pg_try_advisory_lock" not in sql:
            raise AssertionError("Unexpected database operation in fixture")
        return True

    async def fetch(self, sql, *args):
        """Serve fixture rows for the dense index, original inventory or prefix cache."""
        if "FROM rag_lab_context_cache" in sql:
            assert set(args[0]) == set(self.prefixes)
            return [
                {"cache_key": key, "context_text": self.prefixes[key]}
                for key in args[0]
            ]
        if "FROM rag_lab_embeddings" in sql:
            self.dense_queries += 1
            assert args[:2] == (self.corpus.fingerprint, self.index.fingerprint)
        elif "FROM rag_lab_chunks" not in sql:
            raise AssertionError("Unexpected database operation in fixture")
        return [
            {
                "passage_id": passage.passage_id,
                "document_id": passage.document_id,
                "source_sha256": passage.source_sha256,
                "start_offset": passage.start,
                "end_offset": passage.end,
                "original_text": passage.text,
                "page": passage.page,
                "sections": passage.sections,
                "distance": (rank + 1) / 10,
            }
            for rank, passage in enumerate(self.corpus.passages)
        ]


class FixtureReader:
    """Provide scripted provider payloads and check original-source delivery."""

    model_profile = EXPANDED_PROFILE

    def __init__(self, corpus):
        """Bind the reader double to the fixture corpus."""
        self.originals = {passage.passage_id: passage for passage in corpus.passages}
        self.assessments = 0

    async def embed(self, tokens):
        """Return a deterministic vector with the production embedding dimensions."""
        assert tokens
        return [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)

    async def assess(self, question, evidence):
        """Request one targeted follow-up when the fixture identifies an evidence gap."""
        self.assessments += 1
        assert PREFIX not in evidence.payload
        return json.dumps(
            {
                "sufficient": question == QUESTION,
                "missing_information": None
                if question == QUESTION
                else "Cleaning date",
                "follow_up_query": None
                if question == QUESTION
                else "Cabinet Cedar cleaning record",
            }
        )

    async def answer(self, question, evidence):
        """Return the fixture answer with a delivered ID or abstain if no fixture evidence matches."""
        assert all(self.originals[p.passage_id] == p for p in evidence.passages)
        assert PREFIX not in evidence.payload
        ids = [
            p.passage_id
            for p in evidence.passages
            if p.document_id in {"demo-plan", "demo-inventory"}
        ]
        abstained = question == MISSING or len(ids) != 2
        return json.dumps(
            {
                "answer": "" if abstained else "Seven brass keys.",
                "citations": [] if abstained else ids,
                "abstained": abstained,
            }
        )


class FixtureGraph:
    """Substitute deterministic LightRAG responses at its storage/session boundary."""

    def __init__(self, corpus):
        """Bind fixture LightRAG results to the original demo sources."""
        self.corpus = corpus

    async def aget_docs_by_ids(self, ids):
        """Return original fixture documents in the order of the requested IDs."""
        return {
            source.document_id: {
                "status": "processed",
                "file_path": source.filename,
                "chunks_list": [source.document_id],
            }
            for source in self.corpus.sources
            if source.document_id in ids
        }

    async def aquery_data(self, question, *, param):
        """Supply deterministic native-style graph chunks for the provenance adapter."""
        assert question in {QUESTION, MISSING} and param.mode == "mix"
        filenames = {
            source.document_id: source.filename for source in self.corpus.sources
        }
        return {
            "status": "success",
            "data": {
                "chunks": [
                    {
                        "chunk_id": "generated",
                        "file_path": "gallery.md",
                        "content": "This generated decoy has no original match.",
                    },
                    *[
                        {
                            "chunk_id": passage.document_id,
                            "file_path": filenames[passage.document_id],
                            "content": passage.text,
                        }
                        for passage in self.corpus.passages
                    ],
                ],
                "entities": [],
                "relationships": [],
                "references": [],
            },
        }


def fixture_corpus(tokenizer):
    """Parse and chunk the small authored source set using the supplied fixture tokenizer."""
    sources = tuple(
        parse_source(document, filename, text.encode("ascii"))
        for document, filename, text in (
            (
                "demo-plan",
                "gallery.md",
                "The amber gallery plan labels the cabinet as Cabinet Cedar.",
            ),
            (
                "demo-inventory",
                "inventory.md",
                "Cabinet Cedar contains seven brass keys.",
            ),
            ("demo-label", "labels.md", "The green gallery uses paper labels."),
        )
    )
    return Corpus(
        "synthetic-release-demo",
        stable_digest([source.sha256 for source in sources]),
        sources,
        tuple(
            passage for source in sources for passage in chunk_source(source, tokenizer)
        ),
    )


async def run_demo():
    """Exercise all five retrieval paths on answerable and unanswerable fixtures with local doubles."""
    tokenizer = FixtureTokenizer()
    corpus = fixture_corpus(tokenizer)
    prefixes = {
        job.cache_key: PREFIX
        for job in contextual.context_jobs(corpus, profile=EXPANDED_PROFILE)
    }
    output = []
    for method in METHODS:
        for case, question in (
            ("two-source answer", QUESTION),
            ("missing fact", MISSING),
        ):
            index = cli.index_for_method(corpus, method, profile=EXPANDED_PROFILE)
            connection = FixtureConnection(corpus, index, prefixes)
            provider = FixtureReader(corpus)
            events = []

            def record(event, _events=events, **fields):
                """Retain each fixture trace event for the local provenance assertions."""
                _events.append((event, fields))

            @asynccontextmanager
            async def fixture_provider(_meter, _provider=provider):
                """Yield the deterministic reader double without opening a provider connection."""
                yield _provider

            @asynccontextmanager
            async def fixture_graph_session(*_args, **_kwargs):
                """Yield fixture native graph results without opening graph storage."""
                yield FixtureGraph(corpus)

            meter = Meter(10, 10_000, record, model_profile=EXPANDED_PROFILE)
            with (
                patch.object(cli, "cached_encoding", return_value=(tokenizer, "demo")),
                patch.object(cli, "open_provider", fixture_provider),
                patch.object(cli, "require_graph_index", return_value=Path("fixture")),
                patch.object(
                    graph, "require_graph_index", return_value=Path("fixture")
                ),
                patch.object(graph, "_graph_session", fixture_graph_session),
            ):
                answer = await cli._ask(
                    connection,
                    corpus,
                    index,
                    question,
                    tokenizer,
                    meter,
                    record,
                    method=method,
                    contract_version=ANSWER_CONTRACT_VERSION,
                )
            assert meter.requests == 0
            if method == "graph":
                trace = next(
                    fields for event, fields in events if event == "graph_retrieval"
                )
                assert [row["status"] for row in trace["chunk_mapping"]] == [
                    "unmapped_text",
                    "mapped",
                    "mapped",
                    "mapped",
                ]
            output.append(
                {
                    "method": method,
                    "fixture": case,
                    "answer": answer["answer"],
                    "abstained": answer["abstained"],
                    "citations": [c["filename"] for c in answer["citations"]],
                    "dense_rounds": connection.dense_queries,
                    "fixture_assessments": provider.assessments,
                }
            )
    return {
        "mode": "scripted provider and storage fixtures",
        "provider_api_calls": 0,
        "paths": output,
    }


if __name__ == "__main__":
    from offline_guard import deny_external_io

    sys.addaudithook(deny_external_io)
    print(json.dumps(asyncio.run(run_demo()), indent=2, ensure_ascii=True))
