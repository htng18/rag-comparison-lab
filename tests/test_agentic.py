"""Test assessment validation, evidence packing and Agentic Hybrid stop limits offline."""

import asyncio
import json

import pytest

from rag_lab.agentic import _follow_up, retrieve_agentic
from rag_lab.documents import Passage
from rag_lab.evidence import EVIDENCE_TOKEN_LIMIT, PASSAGE_LIMIT, select_evidence
from rag_lab.hybrid import HybridHit


@pytest.mark.parametrize(
    ("sufficient", "gap", "query", "status"),
    [
        (False, "Missing origin", None, "no_follow_up"),
        (False, "Missing origin", " ＦＩＲＳＴ ! ", "repeated_follow_up"),
        (False, "Missing origin", "Second\norigin", "invalid_follow_up"),
        (False, "Missing origin", "a" * 301, "invalid_follow_up"),
        (False, None, "Second origin", "malformed"),
        ("false", "Missing origin", "Second origin", "malformed"),
        (True, None, "Second origin", "malformed"),
    ],
)
def test_assessment_rejects_unusable_follow_up(sufficient, gap, query, status):
    """Check that unsafe, redundant and malformed assessments never trigger retrieval."""
    output = json.dumps(
        {"sufficient": sufficient, "missing_information": gap, "follow_up_query": query}
    )
    assert _follow_up(output, "First?") == (status, None)


def test_agentic_assesses_only_packed_original_evidence(tokenizer, monkeypatch):
    """Exercise the bounded follow-up path and ensure it stays local."""
    from langsmith import Client
    from langsmith.utils import tracing_is_enabled

    def unexpected_trace(*args, **kwargs):
        """Fail if LangGraph attempts to send a trace to an external service."""
        raise AssertionError("Agentic state was sent to a tracing client")

    def unexpected_executor(*args, **kwargs):
        """Fail if local assessment schedules an external tracing executor."""
        pytest.fail("The async graph dispatched a step to the default executor")

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(Client, "create_run", unexpected_trace)
    monkeypatch.setattr(asyncio.BaseEventLoop, "run_in_executor", unexpected_executor)
    texts = ["x" * EVIDENCE_TOKEN_LIMIT, *[f"Original {index}" for index in range(6)]]
    passages = [
        Passage(f"p{index}", f"D{index}", "hash", 0, len(text), text, None, ())
        for index, text in enumerate(texts)
    ]
    ranked = [
        HybridHit(passage, 1 / (61 + rank)) for rank, passage in enumerate(passages)
    ]
    records = []

    async def retrieve_round(question, number):
        """Supply independent deterministic rankings for the two admitted retrieval rounds."""
        assert number == 1
        return ranked

    async def assess(question, evidence):
        """Capture actual packed assessment evidence and request the fixture follow-up."""
        assert not tracing_is_enabled()
        assert evidence == select_evidence(passages, tokenizer)
        assert evidence.passages == tuple(passages[1 : 1 + PASSAGE_LIMIT])
        assert evidence.tokens <= EVIDENCE_TOKEN_LIMIT
        return (
            '{"sufficient": true, "missing_information": null, "follow_up_query": null}'
        )

    result = asyncio.run(
        retrieve_agentic(
            "Evidence?",
            retrieve_round,
            assess,
            tokenizer,
            lambda event, **fields: records.append((event, fields)),
        )
    )
    assert result == ranked
    assert [event for event, _ in records] == [
        "assessment_evidence_selected",
        "assessment_decision",
    ]
