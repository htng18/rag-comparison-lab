"""Lexical and reciprocal rank fusion retrieval over original passages."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

from rag_lab.database import VectorHit
from rag_lab.documents import Passage
from rag_lab.evidence import CANDIDATE_LIMIT

RRF_K = 60
LEXICAL_TOKEN = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*")
BM25_PARAMETERS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
HYBRID_CONFIG = {
    "lexical_backend": "rank-bm25==0.2.2/BM25Okapi",
    "lexical_tokenizer": "unicode-casefold-compounds-v1",
    "lexical_token_pattern": LEXICAL_TOKEN.pattern,
    "bm25_parameters": BM25_PARAMETERS,
    "lexical_candidates": "shared_token",
    "candidate_limit_per_list": CANDIDATE_LIMIT,
    "rrf_k": RRF_K,
}


@dataclass(frozen=True)
class LexicalHit:
    """Keep the original passage and its one-based BM25 rank and score."""

    passage: Passage
    rank: int
    score: float


@dataclass(frozen=True)
class HybridHit:
    """Pair an original passage with its reciprocal rank fusion score."""

    passage: Passage
    score: float


def _lexical_tokens(text: str) -> list[str]:
    """Case-fold and tokenize text while retaining matching compound identifiers."""
    return LEXICAL_TOKEN.findall(text.casefold())


def retrieve_bm25(
    passages: tuple[Passage, ...],
    question: str,
    *,
    retrieval_texts: dict[str, str] | None = None,
    limit=CANDIDATE_LIMIT,
) -> list[LexicalHit]:
    """Score retrieval text but return only original passages."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        raise ValueError(
            "Hybrid retrieval requires the locked rank-bm25 dependency"
        ) from None

    query_tokens = _lexical_tokens(question)
    query_terms = set(query_tokens)
    documents = [
        _lexical_tokens(
            passage.text
            if retrieval_texts is None
            else retrieval_texts[passage.passage_id]
        )
        for passage in passages
    ]
    matching_indices = [
        index
        for index, document in enumerate(documents)
        if not query_terms.isdisjoint(document)
    ]
    if not matching_indices:
        return []

    scores = BM25Okapi(documents, **BM25_PARAMETERS).get_scores(query_tokens)
    matching_indices.sort(
        key=lambda index: (-scores[index], passages[index].passage_id)
    )
    return [
        LexicalHit(passages[index], rank, float(scores[index]))
        for rank, index in enumerate(matching_indices[:limit], 1)
    ]


def fuse_rrf(
    dense: list[VectorHit],
    lexical: list[LexicalHit],
    *,
    dense_depth=CANDIDATE_LIMIT,
    lexical_depth=CANDIDATE_LIMIT,
    k=RRF_K,
) -> list[HybridHit]:
    """Fuse dense and lexical rankings with their configured per-list depths and RRF constant."""
    return fuse_ranked_passages(
        ((hit.passage, hit.rank) for hit in dense),
        ((hit.passage, hit.rank) for hit in lexical),
        depths=(dense_depth, lexical_depth),
        k=k,
    )


def fuse_ranked_passages(
    *rankings: Iterable[tuple[Passage, int]],
    depth=CANDIDATE_LIMIT,
    depths=None,
    k=RRF_K,
) -> list[HybridHit]:
    """Fuse ranked lists, using at most one contribution per source span per list."""
    scores_by_span = {}
    originals_by_span = {}
    limits = (depth,) * len(rankings) if depths is None else depths
    for ranking, limit in zip(rankings, limits, strict=True):
        seen_in_ranking = set()
        for passage, rank in islice(ranking, limit):
            span = passage.span
            if span in seen_in_ranking:
                continue
            seen_in_ranking.add(span)
            scores_by_span[span] = scores_by_span.get(span, 0.0) + 1 / (k + rank)
            if (
                span not in originals_by_span
                or passage.passage_id < originals_by_span[span].passage_id
            ):
                originals_by_span[span] = passage
    hits = [
        HybridHit(originals_by_span[span], score)
        for span, score in scores_by_span.items()
    ]
    return sorted(hits, key=lambda hit: (-hit.score, hit.passage.passage_id))
