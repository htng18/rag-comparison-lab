"""Test ranking-preserving evidence packing and the answer contract versions."""

import json
import sys
from dataclasses import replace

import pytest

from rag_lab.documents import Passage
from rag_lab.evidence import (
    EVIDENCE_TOKEN_LIMIT,
    AnswerValidationError,
    reader_input,
    select_evidence,
    validate_answer,
)


def passage(index, text):
    """Make a deterministic original passage for evidence selection tests."""
    return Passage(
        f"span-{index}",
        "D01",
        "hash",
        index * 100,
        index * 100 + len(text),
        text,
        None,
        (),
    )


def test_evidence_skips_overflow_and_duplicate_spans_and_preserves_rank(tokenizer):
    """Verify packing skips whole over-budget or repeated spans and keeps retrieval order."""
    ranked = [
        passage(0, "x" * EVIDENCE_TOKEN_LIMIT),
        passage(1, 'Exact "original" text'),
    ]
    ranked.append(replace(ranked[1], passage_id="same-span"))
    ranked.extend(passage(i, "short") for i in range(2, 8))
    evidence = select_evidence(ranked, tokenizer)
    assert [p.passage_id for p in evidence.passages] == [
        f"span-{i}" for i in range(1, 6)
    ]
    payload = json.loads(reader_input('Check "the source"', evidence))
    assert payload["question"] == 'Check "the source"'
    assert payload["evidence"][0] == {"id": "span-1", "text": 'Exact "original" text'}
    assert (
        evidence.tokens
        == len(tokenizer.encode_ordinary(evidence.payload))
        <= EVIDENCE_TOKEN_LIMIT
    )


@pytest.mark.parametrize(
    "output",
    [
        {"answer": "fact", "citations": ["unknown"], "abstained": False},
        {"answer": "fact", "citations": ["span-1", "span-1"], "abstained": False},
        {"answer": "fact", "citations": [], "abstained": False},
        {"answer": "", "citations": ["span-1"], "abstained": True},
        {"answer": "fact", "citations": ["span-1"], "abstained": "false"},
    ],
)
def test_citation_validation_rejects_invalid_reader_responses(tokenizer, output):
    """Check that invalid answer shapes and citations fail validation."""
    evidence = select_evidence([passage(1, "fact")], tokenizer)
    with pytest.raises(ValueError):
        validate_answer(json.dumps(output), evidence)


def test_answer_and_abstention_contract(tokenizer):
    """Verify successful answer and abstention responses use distinct valid shapes."""
    evidence = select_evidence([passage(1, "fact")], tokenizer)
    answer = validate_answer(
        '{"answer":"fact","citations":["span-1"],"abstained":false}', evidence
    )
    abstention = validate_answer(
        '{"answer":"","citations":[],"abstained":true}', evidence
    )
    assert answer.citations == ("span-1",)
    assert abstention.abstained


def test_parser_value_error_is_a_typed_rejection(tokenizer):
    """Check that a parser ValueError becomes a stable validation failure."""
    evidence = select_evidence([passage(1, "fact")], tokenizer)
    configured_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(4300)
        with pytest.raises(AnswerValidationError) as rejection:
            validate_answer("1" * 4301, evidence)
    finally:
        sys.set_int_max_str_digits(configured_limit)
    assert rejection.value.code == "invalid_json"


def test_duplicate_json_keys_rejected_only_by_contract_v2(tokenizer):
    """Check strict duplicate-key handling without altering the legacy parser contract."""
    evidence = select_evidence([passage(1, "fact")], tokenizer)
    output = '{"answer":"ignored","answer":"","citations":[],"abstained":true}'
    assert validate_answer(output, evidence).abstained
    with pytest.raises(AnswerValidationError) as rejection:
        validate_answer(output, evidence, contract_version=2)
    assert rejection.value.code == "duplicate_json_key"
    with pytest.raises(ValueError, match="answer contract version"):
        validate_answer(output, evidence, contract_version=3)
