"""Dedicated PostgreSQL storage for original sources and the Vector RAG index."""

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

from rag_lab.documents import Corpus, Passage
from rag_lab.evidence import CANDIDATE_LIMIT
from rag_lab.vector import EMBEDDING_DIMENSION, VectorIndex, checked_vector

DB_HOST = "127.0.0.1"
DB_PORT = 55432
DB_USER = "raglab"
DB_NAME = "rag_lab"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS rag_lab_corpora (
    fingerprint text PRIMARY KEY,
    corpus_version text NOT NULL,
    passage_count integer NOT NULL CHECK (passage_count > 0)
);
CREATE TABLE IF NOT EXISTS rag_lab_documents (
    corpus_fingerprint text NOT NULL REFERENCES rag_lab_corpora (fingerprint),
    document_id text NOT NULL,
    filename text NOT NULL,
    source_sha256 text NOT NULL,
    original_text text NOT NULL,
    PRIMARY KEY (corpus_fingerprint, document_id)
);
CREATE TABLE IF NOT EXISTS rag_lab_chunks (
    corpus_fingerprint text NOT NULL,
    passage_id text NOT NULL,
    document_id text NOT NULL,
    start_offset integer NOT NULL CHECK (start_offset >= 0),
    end_offset integer NOT NULL CHECK (end_offset > start_offset),
    original_text text NOT NULL,
    page integer,
    sections text[] NOT NULL,
    PRIMARY KEY (corpus_fingerprint, passage_id),
    FOREIGN KEY (corpus_fingerprint, document_id)
        REFERENCES rag_lab_documents (corpus_fingerprint, document_id)
);
CREATE TABLE IF NOT EXISTS rag_lab_vector_indexes (
    corpus_fingerprint text NOT NULL REFERENCES rag_lab_corpora (fingerprint),
    index_fingerprint text NOT NULL,
    embedding_model text NOT NULL,
    dimensions integer NOT NULL CHECK (dimensions = {EMBEDDING_DIMENSION}),
    PRIMARY KEY (corpus_fingerprint, index_fingerprint)
);
CREATE TABLE IF NOT EXISTS rag_lab_embeddings (
    corpus_fingerprint text NOT NULL,
    index_fingerprint text NOT NULL,
    passage_id text NOT NULL,
    embedding vector({EMBEDDING_DIMENSION}) NOT NULL,
    PRIMARY KEY (corpus_fingerprint, index_fingerprint, passage_id),
    FOREIGN KEY (corpus_fingerprint, index_fingerprint)
        REFERENCES rag_lab_vector_indexes (corpus_fingerprint, index_fingerprint),
    FOREIGN KEY (corpus_fingerprint, passage_id)
        REFERENCES rag_lab_chunks (corpus_fingerprint, passage_id)
);
CREATE TABLE IF NOT EXISTS rag_lab_context_cache (
    cache_key text PRIMARY KEY,
    context_text text NOT NULL CHECK (length(context_text) > 0)
);
"""


def database_password() -> str:
    """Read the lab password from process configuration or its dotenv fallback."""
    from dotenv import dotenv_values

    password = os.environ.get("POSTGRES_PASSWORD") or dotenv_values(".env").get(
        "POSTGRES_PASSWORD"
    )
    if not password:
        raise ValueError("Set POSTGRES_PASSWORD for the dedicated rag_lab database")
    return password


@asynccontextmanager
async def connect(*, initialize: bool = False):
    """Open a dedicated lab connection and optionally initialize its schema."""
    import asyncpg
    from pgvector.asyncpg import register_vector

    try:
        connection = await asyncpg.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            database=DB_NAME,
            password=database_password(),
            ssl=False,
            timeout=5,
            command_timeout=30,
            server_settings={"search_path": "public"},
        )
        try:
            if connection.get_server_version().major != 16:
                raise ValueError("The lab requires PostgreSQL 16")
            if initialize:
                async with connection.transaction():
                    await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    await connection.execute(SCHEMA)
            else:
                await register_vector(connection)
            yield connection
        finally:
            await connection.close(timeout=5)
    except asyncpg.PostgresError as error:
        raise ValueError(
            f"PostgreSQL operation failed ({type(error).__name__})"
        ) from None


async def ingest_corpus(connection, corpus: Corpus):
    """Persist the supplied corpus identity and original passages in one transaction."""
    async with connection.transaction():
        await connection.execute(
            "INSERT INTO rag_lab_corpora VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
            corpus.fingerprint,
            corpus.version,
            len(corpus.passages),
        )
        await connection.executemany(
            "INSERT INTO rag_lab_documents VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
            [
                (corpus.fingerprint, s.document_id, s.filename, s.sha256, s.text)
                for s in corpus.sources
            ],
        )
        await connection.executemany(
            """
            INSERT INTO rag_lab_chunks VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT DO NOTHING
            """,
            [
                (
                    corpus.fingerprint,
                    p.passage_id,
                    p.document_id,
                    p.start,
                    p.end,
                    p.text,
                    p.page,
                    list(p.sections),
                )
                for p in corpus.passages
            ],
        )


def _passage(row):
    """Reconstruct an original Passage from a database result row."""
    return Passage(
        row["passage_id"],
        row["document_id"],
        row["source_sha256"],
        row["start_offset"],
        row["end_offset"],
        row["original_text"],
        row["page"],
        tuple(row["sections"]),
    )


async def require_corpus(connection, corpus: Corpus):
    """Reject an operation if the stored originals differ from the supplied corpus."""
    rows = await connection.fetch(
        """
        SELECT p.*, d.source_sha256
        FROM rag_lab_chunks p
        JOIN rag_lab_documents d USING (corpus_fingerprint, document_id)
        JOIN rag_lab_corpora c ON c.fingerprint = p.corpus_fingerprint
        WHERE p.corpus_fingerprint = $1 AND c.passage_count = $2
        """,
        corpus.fingerprint,
        len(corpus.passages),
    )
    if {_passage(row) for row in rows} != set(corpus.passages):
        raise ValueError(
            "Stored corpus passages differ from the approved corpus; check ingestion"
        )


async def claim_build(connection, index: VectorIndex):
    """Hold a per-index build lock for the lifetime of the dedicated connection."""
    key = int.from_bytes(bytes.fromhex(index.fingerprint[:16]), signed=True)
    if not await connection.fetchval("SELECT pg_try_advisory_lock($1::bigint)", key):
        raise ValueError("Another build is in progress for this vector index")


async def cached_contexts(connection, keys: list[str]) -> dict[str, str]:
    """Load any retained contextual prefixes matching the requested cache keys."""
    rows = await connection.fetch(
        "SELECT cache_key, context_text FROM rag_lab_context_cache WHERE cache_key = ANY($1::text[])",
        keys,
    )
    return {row["cache_key"]: row["context_text"] for row in rows}


async def cache_context(connection, key: str, context: str) -> str:
    """Keep the first prefix for a key and return the persisted text."""
    inserted = await connection.fetchval(
        """
        INSERT INTO rag_lab_context_cache (cache_key, context_text) VALUES ($1, $2)
        ON CONFLICT (cache_key) DO NOTHING RETURNING context_text
        """,
        key,
        context,
    )
    if inserted is not None:
        return inserted
    existing = (await cached_contexts(connection, [key])).get(key)
    if existing is None:
        raise ValueError("Contextual cache entry disappeared before it could be read")
    return existing


async def store_index(connection, index: VectorIndex, embeddings):
    """Publish a complete index in one transaction; leave an existing index intact."""
    rows = [
        (
            index.corpus_fingerprint,
            index.fingerprint,
            passage_id,
            checked_vector(vector, index.dimensions),
        )
        for passage_id, vector in embeddings.items()
    ]
    async with connection.transaction():
        created = await connection.fetchval(
            """
            INSERT INTO rag_lab_vector_indexes VALUES ($1, $2, $3, $4)
            ON CONFLICT DO NOTHING RETURNING TRUE
            """,
            index.corpus_fingerprint,
            index.fingerprint,
            index.embedding_model,
            index.dimensions,
        )
        if created:
            await connection.executemany(
                "INSERT INTO rag_lab_embeddings VALUES ($1, $2, $3, $4)", rows
            )
        await require_index(connection, index)


async def index_ready(connection, index: VectorIndex):
    """Return None for an absent index and False for an incompatible or incomplete one."""
    return await connection.fetchval(
        """
        SELECT i.embedding_model = $3 AND i.dimensions = $4 AND c.passage_count =
            (SELECT COUNT(*) FROM rag_lab_embeddings e
             WHERE e.corpus_fingerprint = i.corpus_fingerprint
               AND e.index_fingerprint = i.index_fingerprint)
        FROM rag_lab_vector_indexes i
        JOIN rag_lab_corpora c ON c.fingerprint = i.corpus_fingerprint
        WHERE i.corpus_fingerprint = $1 AND i.index_fingerprint = $2
        """,
        index.corpus_fingerprint,
        index.fingerprint,
        index.embedding_model,
        index.dimensions,
    )


async def require_index(connection, index: VectorIndex):
    """Reject an absent or incompatible index before retrieval."""
    if not await index_ready(connection, index):
        raise ValueError("The exact vector index is missing, stale or incomplete")


@dataclass(frozen=True)
class VectorHit:
    """Pair an original passage with its dense rank and distance."""

    passage: Passage
    rank: int
    distance: float


async def retrieve(
    connection, index: VectorIndex, query_vector, *, limit=CANDIDATE_LIMIT
) -> list[VectorHit]:
    """Return nearest original passages for a ready index and validated query vector."""
    await require_index(connection, index)
    rows = await connection.fetch(
        """
        SELECT p.*, d.source_sha256, e.embedding <=> $3 AS distance
        FROM rag_lab_embeddings e
        JOIN rag_lab_chunks p USING (corpus_fingerprint, passage_id)
        JOIN rag_lab_documents d USING (corpus_fingerprint, document_id)
        WHERE e.corpus_fingerprint = $1 AND e.index_fingerprint = $2
        ORDER BY distance, p.passage_id COLLATE "C"
        LIMIT $4
        """,
        index.corpus_fingerprint,
        index.fingerprint,
        checked_vector(query_vector, index.dimensions),
        limit,
    )
    return [
        VectorHit(_passage(row), rank, row["distance"])
        for rank, row in enumerate(rows, 1)
    ]
