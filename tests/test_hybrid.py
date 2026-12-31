"""Test BM25 lexical matches, deterministic tie-breaking and reciprocal rank fusion."""

from dataclasses import replace

import pytest

from rag_lab.database import VectorHit
from rag_lab.documents import Passage
from rag_lab.evidence import CANDIDATE_LIMIT
from rag_lab.hybrid import LexicalHit, fuse_rrf, retrieve_bm25


def passage(passage_id, text="Original passage"):
    """Make an original span with the requested passage ID and text."""
    return Passage(passage_id, passage_id, "source-hash", 0, len(text), text, None, ())


def test_bm25_preserves_casefolded_identifiers_and_breaks_score_ties_by_id():
    """Check matching for compound identifiers and deterministic ordering of equal scores."""
    passages = (
        passage("z", "Exact RXT-42."),
        passage("a", "Exact rxt-42."),
        passage("split", "RXT 42"),
        passage("near", "RXT-41"),
        passage("other", "Freight volume"),
    )

    hits = retrieve_bm25(passages, "(RXT-42)?")

    assert [hit.passage for hit in hits] == [passages[1], passages[0]]
    assert [hit.rank for hit in hits] == [1, 2]
    assert hits[0].score == hits[1].score > 0


@pytest.mark.parametrize("question", ["missing terms", "?!"])
def test_bm25_returns_no_arbitrary_candidates_without_token_overlap(question):
    """Check lexical search returns nothing when no candidate shares a query token."""
    assert retrieve_bm25((passage("first", "Original"),), question) == []


def test_rrf_uses_one_based_ranks_and_deduplicates_spans():
    """Check the reciprocal contribution and span deduplication rules."""
    both_first = passage("c")
    both_second = passage("b")
    original_alias = replace(both_first, passage_id="c-copy")
    dense = [
        VectorHit(both_first, 1, 0.04),
        VectorHit(passage("a"), 2, 0.05),
        VectorHit(original_alias, 3, 0.05),
        VectorHit(both_second, 4, 0.07),
    ]
    lexical = [
        LexicalHit(both_second, 1, 200),
        LexicalHit(passage("z"), 2, 10),
        LexicalHit(original_alias, 3, 1),
    ]

    hits = fuse_rrf(dense, lexical)

    assert [hit.passage.passage_id for hit in hits] == ["c", "b", "a", "z"]
    assert [hit.score for hit in hits] == pytest.approx(
        [1 / 61 + 1 / 63, 1 / 64 + 1 / 61, 1 / 62, 1 / 62]
    )


def test_rrf_keeps_dense_order_without_matches_and_caps_each_input_list():
    """Check dense-only order and independent truncation of the two input rankings."""
    passages = [passage(str(index)) for index in range(CANDIDATE_LIMIT + 1)]
    dense = [VectorHit(item, rank, 0.1) for rank, item in enumerate(passages, 1)]
    lexical = [LexicalHit(item, rank, 0.1) for rank, item in enumerate(passages, 1)]

    assert [hit.passage for hit in fuse_rrf(dense, [])] == passages[:CANDIDATE_LIMIT]
    assert [hit.passage for hit in fuse_rrf([], lexical)] == passages[:CANDIDATE_LIMIT]
