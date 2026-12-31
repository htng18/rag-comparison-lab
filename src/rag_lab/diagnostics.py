"""Stage 6 reader controls, isolated from all production retrieval paths."""

import argparse
import asyncio
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from rag_lab.documents import (
    MARKDOWN_HEADING,
    load_corpus,
    passage_from_span,
    stable_digest,
)
from rag_lab.evidence import (
    EVIDENCE_TOKEN_LIMIT,
    LEGACY_ANSWER_CONTRACT_VERSION,
    PASSAGE_LIMIT,
    AnswerValidationError,
    answer_contract_record,
    assemble_evidence,
    evidence_record,
    record_answer_rejection,
    validate_answer,
)
from rag_lab.provider import (
    ATTEMPT_TIMEOUT,
    LEGACY_PROFILE,
    CompletedAnswerError,
    Meter,
    open_provider,
    operation_limits,
    profile_record,
    reader_model_config,
)
from rag_lab.run_log import RUN_DIRECTORY, open_run
from rag_lab.tokenizers import EMBEDDING_ENCODING, READER_ENCODING, cached_encoding

MANIFEST = Path("data/corpus-manifest.json")
EVALUATION = Path("data/questions.eval.jsonl")
DATASET_HASHES = {
    MANIFEST: "5070ca4caa73e84de78ea4dcd824d8a6a1b6d2e67954e84c4663cba5090789cb",
    EVALUATION: "39da3957962d4533125be91a2ea78a1dde6376c8e6b383d825427e659a7769f2",
    Path(
        "data/questions.dev.jsonl"
    ): "bb384ac406066fabc517ea66a193c29e37d147354d3ea9681d7e059a7ad8bd2b",
    Path(
        "data/README.md"
    ): "c6b205dea71465c6904253145b4252f94e1cbfe50695c56e7bf0143073e24d92",
}
CONTROL_LIMITS = {
    "closed-book": {"requests": 2, "tokens": 2500},
    "full-document": {"requests": 2, "tokens": 12000},
    "reference-evidence": {"requests": 2, "tokens": 6000},
}
FULL_DOCUMENT_EVIDENCE_LIMIT = 8000


def reader_config(arm, *, profile=LEGACY_PROFILE):
    """Select the profile-specific configuration for the diagnostic reader arm."""
    return reader_model_config(profile, closed_book=arm == "closed-book")


def evaluation_cases(*, annotations=False):
    """Load the approved questions and optionally their evaluation annotations."""
    raw = EVALUATION.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATASET_HASHES[EVALUATION]:
        raise ValueError("Held-out questions differ from the approved hash")
    fields = ("question_id", "question")
    cases = [json.loads(line) for line in raw.splitlines()]
    if annotations:
        return cases
    return [{field: row[field] for field in fields} for row in cases]


def approved_corpus():
    """Load the hash-pinned legacy diagnostic corpus with its frozen tokenizer."""
    encoding, version = cached_encoding(EMBEDDING_ENCODING)
    return load_corpus(
        MANIFEST,
        encoding,
        tokenizer_version=version,
        expected_sha256=DATASET_HASHES[MANIFEST],
    )


def resolve_excerpt(sources, annotation):
    """Find the single verbatim excerpt inside its named original section."""
    source = sources[annotation["document_id"]]
    headings = list(MARKDOWN_HEADING.finditer(source.text))
    sections = [
        (
            heading.end(),
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(source.text),
        )
        for index, heading in enumerate(headings)
        if heading[1].strip() == annotation["section"]
    ]
    excerpt = annotation["excerpt"]
    if len(sections) != 1 or not excerpt.strip():
        raise ValueError(
            "Reference must name one original section and a nonempty excerpt"
        )
    left, right = sections[0]
    start = source.text.find(excerpt, left, right)
    if start < 0 or source.text.find(excerpt, start + 1, right) >= 0:
        raise ValueError(
            "Reference excerpt must occur exactly once in the original section"
        )
    return passage_from_span(source, start, start + len(excerpt))


def control_evidence(arm, corpus, case, tokenizer):
    """Assemble the original evidence specified by a closed-book, full-document or reference control."""
    if arm == "closed-book":
        return assemble_evidence((), tokenizer)
    if arm == "full-document":
        passages = tuple(
            passage_from_span(source, 0, len(source.text)) for source in corpus.sources
        )
        evidence = assemble_evidence(passages, tokenizer)
        if evidence.tokens > FULL_DOCUMENT_EVIDENCE_LIMIT:
            raise ValueError("The full-document control exceeds its evidence budget")
        return evidence
    if arm != "reference-evidence" or not case["answerable"]:
        raise ValueError("Reference evidence is defined only for answerable cases")
    sources = {source.document_id: source for source in corpus.sources}
    return reference_evidence(
        (
            resolve_excerpt(sources, anchor)
            for group in case["required_evidence_groups"]
            for anchor in group["alternatives"][0]["spans"]
        ),
        tokenizer,
    )


def reference_evidence(passages, tokenizer):
    """Serialize verified reference spans and enforce the reference control's bounds."""
    originals = {passage.span: passage for passage in passages}
    evidence = assemble_evidence(
        tuple(originals[key] for key in sorted(originals)), tokenizer
    )
    if (
        not evidence.passages
        or len(evidence.passages) > PASSAGE_LIMIT
        or evidence.tokens > EVIDENCE_TOKEN_LIMIT
    ):
        raise ValueError(
            "The complete reference evidence does not fit the shared reader budget"
        )
    return evidence


async def run_control(
    arm,
    case,
    corpus,
    evidence,
    limits,
    *,
    evaluation=None,
    trace_directory=None,
    profile=LEGACY_PROFILE,
    active_deadline=None,
    contract_version=LEGACY_ANSWER_CONTRACT_VERSION,
):
    """Run one diagnostic case with the same measured reader and answer contract.

    Use the explicitly supplied evidence and limits, and keep the trace for both
    accepted responses and contract rejections. Closed-book outputs use the
    closed-book prompt and do not carry evidence citations.
    """
    question = case["question"]
    closed_book = arm == "closed-book"
    with open_run(
        trace_directory if trace_directory is not None else RUN_DIRECTORY,
        command="diagnostic",
        method=arm,
        case_id=case["question_id"],
        corpus_fingerprint=corpus.fingerprint,
        question_fingerprint=stable_digest(question),
        reader=reader_config(arm, profile=profile),
        max_requests=limits["requests"],
        max_model_tokens=limits["tokens"],
        attempt_timeout_seconds=ATTEMPT_TIMEOUT,
        retries=0,
        **answer_contract_record(contract_version),
        **profile_record(profile),
        **({"evaluation": evaluation} if evaluation is not None else {}),
    ) as (path, record):
        meter = Meter(
            limits["requests"],
            limits["tokens"],
            record,
            model_profile=profile,
            operations=operation_limits("diagnostic", arm, limits["requests"]),
            active_deadline=active_deadline,
        )
        meter.verify_service_tier = evaluation is not None
        try:
            record("evidence_selected", **evidence_record(evidence))
            async with open_provider(meter) as provider:
                try:
                    output = await provider.answer(
                        question, evidence, closed_book=closed_book
                    )
                except CompletedAnswerError:
                    record_answer_rejection(
                        record,
                        "unusable_completed_response",
                        contract_version=contract_version,
                    )
                    raise
            try:
                answer = validate_answer(
                    output,
                    evidence,
                    closed_book=closed_book,
                    contract_version=contract_version,
                )
            except AnswerValidationError as error:
                record_answer_rejection(
                    record, error.code, output, contract_version=contract_version
                )
                raise
            record(
                "answer_validated",
                abstained=answer.abstained,
                citation_ids=answer.citations,
                answer_fingerprint=stable_digest(answer.answer),
            )
        except BaseException:
            print(f"Partial run saved at {path}", file=sys.stderr)
            raise
        finally:
            record("provider_summary", **meter.summary())
    files = {source.document_id: source.filename for source in corpus.sources}
    locations = {}
    for passage in evidence.passages:
        location = asdict(passage)
        del location["text"]
        locations[passage.passage_id] = {
            **location,
            **(
                {"span_key": corpus.span_key(passage)}
                if corpus.corpus_id is not None
                else {}
            ),
            "filename": files[passage.document_id],
        }
    return {
        "status": "answered",
        "answer": answer.answer,
        "abstained": answer.abstained,
        "citations": [locations[citation] for citation in answer.citations],
        "usage": meter.summary(),
        "run_file": str(path),
    }


def main(argv=None):
    """Parse a legacy diagnostic request and execute its selected control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=CONTROL_LIMITS, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--allow-api", action="store_true", required=True)
    parser.add_argument("--max-requests", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    args = parser.parse_args(argv)
    limits = {"requests": args.max_requests, "tokens": args.max_tokens}
    if limits != CONTROL_LIMITS[args.arm]:
        parser.error("Use the frozen per-case limits for this diagnostic arm")
    try:
        cases = evaluation_cases(annotations=args.arm == "reference-evidence")
        case = next((row for row in cases if row["question_id"] == args.case_id), None)
        if case is None:
            raise ValueError("Unknown held-out case")
        corpus = approved_corpus()
        reader, _ = cached_encoding(READER_ENCODING)
        evidence = control_evidence(args.arm, corpus, case, reader)
        result = asyncio.run(run_control(args.arm, case, corpus, evidence, limits))
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, TimeoutError) as error:
        parser.exit(1, f"diagnostic: {error}\n")


if __name__ == "__main__":
    main()
