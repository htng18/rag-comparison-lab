"""Map LightRAG chunks to unambiguous coordinates in approved original text."""

import json
from dataclasses import dataclass

from rag_lab.documents import Corpus, Passage, passage_from_span
from rag_lab.evidence import CANDIDATE_LIMIT


@dataclass(frozen=True)
class GraphHit:
    """Retain a mapped original passage, its native rank and graph chunk ID."""

    rank: int
    chunk_id: str | None
    passage: Passage | None
    status: str


def map_graph_chunks(
    chunks: list, corpus: Corpus, *, limit: int = CANDIDATE_LIMIT
) -> list[GraphHit]:
    """Keep the upstream rank and diagnose every hit within the candidate budget."""
    sources = {source.filename: source for source in corpus.sources}
    seen = set()
    hits = []
    for rank, row in enumerate(chunks[:limit], 1):
        if not isinstance(row, dict):
            hits.append(GraphHit(rank, None, None, "invalid_chunk"))
            continue
        content, filename, chunk_id = (
            row.get(key) for key in ("content", "file_path", "chunk_id")
        )
        if (
            not isinstance(chunk_id, str)
            or not chunk_id
            or not isinstance(content, str)
            or not content.strip()
        ):
            hits.append(GraphHit(rank, None, None, "invalid_chunk"))
            continue
        source = sources.get(filename) if isinstance(filename, str) else None
        if source is None:
            hits.append(GraphHit(rank, chunk_id, None, "unknown_source"))
            continue
        start = source.text.find(content)
        if start < 0:
            hits.append(GraphHit(rank, chunk_id, None, "unmapped_text"))
            continue
        if source.text.find(content, start + 1) != -1:
            hits.append(GraphHit(rank, chunk_id, None, "ambiguous_text"))
            continue
        passage = passage_from_span(source, start, start + len(content))
        if passage.span in seen:
            hits.append(GraphHit(rank, chunk_id, passage, "duplicate_span"))
            continue
        seen.add(passage.span)
        hits.append(GraphHit(rank, chunk_id, passage, "mapped"))
    return hits


def graph_locations(corpus, documents, chunks):
    """Require a complete one-to-one link between document statuses and stored chunks."""
    filenames = {source.document_id: source.filename for source in corpus.sources}
    if (
        len(documents) != len(filenames)
        or {row["id"]: row["file_path"] for row in documents} != filenames
        or any(row["status"] != "processed" for row in documents)
    ):
        raise ValueError("Graph source status differs from the approved corpus")

    owners = {}
    for row in documents:
        chunk_ids = row["chunks_list"]
        if isinstance(chunk_ids, str):
            chunk_ids = json.loads(chunk_ids)
        if not isinstance(chunk_ids, list) or not chunk_ids:
            raise ValueError("Graph source has no stored chunk inventory")
        for chunk_id in chunk_ids:
            if not isinstance(chunk_id, str) or not chunk_id or chunk_id in owners:
                raise ValueError(
                    "Graph source status has invalid or duplicate chunk IDs"
                )
            owners[chunk_id] = row["id"]
    if (
        len(chunks) != len(owners)
        or {row["chunk_id"]: row["full_doc_id"] for row in chunks} != owners
    ):
        raise ValueError("Graph sources reference a different set of stored chunks")

    hits = map_graph_chunks([dict(row) for row in chunks], corpus, limit=len(chunks))
    if any(
        hit.status != "mapped" or hit.passage.document_id != owners[hit.chunk_id]
        for hit in hits
    ):
        raise ValueError("Stored graph chunks lack unique original provenance")
    return {hit.chunk_id: hit.passage for hit in hits}


def verify_graph_hits(corpus, hits, locations):
    """Check returned chunks as a subset of the complete build-time mapping."""
    for hit in hits:
        if hit.passage is None or locations.get(hit.chunk_id) != list(
            corpus.span_key(hit.passage)
        ):
            raise ValueError(
                "Returned graph chunk differs from its build-time original mapping"
            )
