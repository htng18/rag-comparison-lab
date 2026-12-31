"""One evidence assessment and at most one follow-up Hybrid retrieval."""

import re
import unicodedata
from time import perf_counter
from typing import TypedDict

from pydantic import ValidationError

from rag_lab.documents import stable_digest
from rag_lab.evidence import (
    CANDIDATE_LIMIT,
    EVIDENCE_TOKEN_LIMIT,
    PASSAGE_LIMIT,
    evidence_record,
    select_evidence,
)
from rag_lab.hybrid import HYBRID_CONFIG, HybridHit, fuse_ranked_passages
from rag_lab.provider import ASSESSMENT_CONFIG, Assessment

MAX_FOLLOW_UP_CHARS = 300
AGENTIC_CONFIG = {
    "orchestration": "langgraph==1.3.6/StateGraph",
    "assessment": ASSESSMENT_CONFIG,
    "assessment_passage_limit": PASSAGE_LIMIT,
    "assessment_evidence_token_limit": EVIDENCE_TOKEN_LIMIT,
    "assessment_calls": 1,
    "max_hybrid_rounds": 2,
    "max_follow_up_chars": MAX_FOLLOW_UP_CHARS,
    "query_equivalence": "nfkc-casefold-alphanumeric-words-v1",
    "round_fusion": "rrf-over-hybrid-ranks",
    "hybrid": HYBRID_CONFIG,
}


class _AgenticState(TypedDict, total=False):
    """Carry the question, ranked originals and optional follow-up through the bounded graph."""

    question: str
    ranked: list[HybridHit]
    follow_up_query: str | None


def _normalized_query_words(query: str) -> list[str]:
    """Normalize query words for comparison without treating punctuation as new evidence."""
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", query).casefold())


def _follow_up(output: str, question: str) -> tuple[str, str | None]:
    """Validate an assessment and classify whether it permits one distinct local query."""
    try:
        decision = Assessment.model_validate_json(output)
    except ValidationError:
        return "malformed", None

    evidence_gap = decision.missing_information
    follow_up_query = decision.follow_up_query
    if decision.sufficient:
        return (
            "sufficient"
            if evidence_gap is None and follow_up_query is None
            else "malformed"
        ), None
    if not evidence_gap or not _normalized_query_words(evidence_gap):
        return "malformed", None
    if follow_up_query is None:
        return "no_follow_up", None
    follow_up_words = _normalized_query_words(follow_up_query)
    if (
        len(follow_up_query) > MAX_FOLLOW_UP_CHARS
        or not follow_up_query.isprintable()
        or not follow_up_words
    ):
        return "invalid_follow_up", None
    if follow_up_words == _normalized_query_words(question):
        return "repeated_follow_up", None
    return "follow_up", follow_up_query


async def retrieve_agentic(
    question, retrieve_round, assess, tokenizer, record, *, round_depth=CANDIDATE_LIMIT
):
    """Assess packed original evidence once and optionally fuse one follow-up Hybrid round.

    Use the supplied retrieval and assessment callables and record each decision.
    Apply the original packing limits to assessment evidence and cap each fusion input
    at round_depth. The returned hits still require packing for the final reader.
    """
    try:
        from langgraph.graph import END, START, StateGraph
        from langsmith import tracing_context
    except ImportError:
        raise ValueError(
            "Agentic retrieval requires the locked LangGraph dependency"
        ) from None

    async def initial(state: _AgenticState) -> _AgenticState:
        """Retrieve the first Hybrid ranking for the original question."""
        return {"ranked": await retrieve_round(state["question"], 1)}

    async def assessment(state: _AgenticState) -> _AgenticState:
        """Pack first-round originals, record the assessment and return its accepted follow-up."""
        evidence = select_evidence([hit.passage for hit in state["ranked"]], tokenizer)
        record("assessment_evidence_selected", **evidence_record(evidence))
        started = perf_counter()
        output = await assess(state["question"], evidence)
        status, query = _follow_up(output, state["question"])
        record(
            "assessment_decision",
            status=status,
            elapsed_seconds=perf_counter() - started,
            follow_up_query_fingerprint=stable_digest(query) if query else None,
        )
        return {"follow_up_query": query}

    async def route(state: _AgenticState) -> str:
        """Run the follow-up node only when assessment left an accepted query."""
        return "follow_up" if state["follow_up_query"] is not None else "finished"

    async def follow_up(state: _AgenticState) -> _AgenticState:
        """Retrieve the approved query and fuse the two rankings by their one-based positions."""
        query = state["follow_up_query"]
        assert query is not None
        second = await retrieve_round(query, 2)
        return {
            "ranked": fuse_ranked_passages(
                ((hit.passage, rank) for rank, hit in enumerate(state["ranked"], 1)),
                ((hit.passage, rank) for rank, hit in enumerate(second, 1)),
                depth=round_depth,
            )
        }

    graph = StateGraph(_AgenticState)
    graph.add_node("initial", initial)
    graph.add_node("assessment", assessment)
    graph.add_node("follow_up", follow_up)
    graph.add_edge(START, "initial")
    graph.add_edge("initial", "assessment")
    graph.add_conditional_edges(
        "assessment", route, {"follow_up": "follow_up", "finished": END}
    )
    graph.add_edge("follow_up", END)
    # Keep internal state local even when LangSmith tracing is enabled in the shell.
    with tracing_context(enabled=False):
        result = await graph.compile().ainvoke({"question": question})
    return result["ranked"]
