"""Offline Stage 6 protocol freeze and reproducibility check."""

import argparse
import hashlib
import json
import os
from collections import Counter
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from rag_lab.agentic import AGENTIC_CONFIG
from rag_lab.contextual import CONTEXTUAL_CONFIG, contextual_index
from rag_lab.diagnostics import (
    CONTROL_LIMITS,
    DATASET_HASHES,
    FULL_DOCUMENT_EVIDENCE_LIMIT,
    approved_corpus,
    control_evidence,
    evaluation_cases,
    evidence_record,
    reader_config,
    resolve_excerpt,
)
from rag_lab.documents import stable_digest
from rag_lab.evidence import (
    CANDIDATE_LIMIT,
    EVIDENCE_TOKEN_LIMIT,
    PASSAGE_LIMIT,
    reader_input,
)
from rag_lab.graph import GRAPH_CONFIG, graph_index, graph_workload
from rag_lab.hybrid import HYBRID_CONFIG
from rag_lab.pricing import EMBEDDING_RATE, RATES, TERRA_MODEL, generation_price
from rag_lab.provider import (
    ATTEMPT_TIMEOUT,
    COUNT_GENERATION,
    EXPANDED_PROFILE,
    LEGACY_PROFILE,
    READER_CONFIG,
    READER_SERVICE_TIER,
    operation_model,
    profile_record,
)
from rag_lab.tokenizers import (
    READER_ENCODING,
    VOCABULARY_SHA256,
    cached_encoding,
)
from rag_lab.vector import original_index

PROTOCOL = Path("doc/stage6-protocol.md")
EXPERIMENT = "stage6-held-out-v1"
RAG_LIMITS = {
    "vector": {"requests": 3, "tokens": 6000},
    "hybrid": {"requests": 3, "tokens": 6000},
    "contextual": {"requests": 3, "tokens": 6000},
    "graph": {"requests": 16, "tokens": 12000},
    "agentic": {"requests": 6, "tokens": 12000},
}
LIMITS = {**RAG_LIMITS, **CONTROL_LIMITS}
INDEXES = {
    **dict.fromkeys(
        ("vector", "hybrid", "agentic"),
        "e3cbee314b6c7316845bcd7c0569aaf1da7a0d6af3bf2d45b1f6c776e12b8f02",
    ),
    "contextual": "1c909a9ed916578378c059e0b0e5a3945a6d74b2229b66650dfc75ea764c679b",
    "graph": "da78ca58e862bdbc3414da57808d7115133d6fae47a5e34af4b3401006d8b7f3",
}
PRICES = {"embedding": EMBEDDING_RATE, **RATES[TERRA_MODEL]}


def covered_groups(groups, passages):
    """Match original coordinates, allowing a continuous union across passages."""

    def covers(anchor):
        """Check whether a continuous union of delivered intervals covers the original anchor."""
        cursor = anchor.start
        for span in sorted(passages, key=lambda passage: passage.start):
            if span.span[:2] == anchor.span[:2] and span.start <= cursor < span.end:
                cursor = span.end
        return cursor >= anchor.end

    return tuple(
        group_id
        for group_id, alternatives in groups.items()
        if any(
            all(covers(anchor) for anchor in alternative)
            for alternative in alternatives
        )
    )


def precision_bounds(judgments):
    """Labels for unique ranked passages. Missing ranks are empty, not unjudged."""
    if len(judgments) > 5 or set(judgments) - {"relevant", "irrelevant", "unjudged"}:
        raise ValueError("Expected at most five passage relevance labels")
    relevant = judgments.count("relevant")
    return relevant / 5, (relevant + judgments.count("unjudged")) / 5


COUNT_OPERATIONS = frozenset(COUNT_GENERATION)
EMBEDDING_OPERATIONS = frozenset(
    {
        "embedding",
        "graph_startup_embedding",
        "graph_build_embedding",
        "graph_query_embedding",
        "graph_finalize_embedding",
    }
)
GENERATION_OPERATIONS = frozenset(COUNT_GENERATION.values())


def estimate_request_cost(operation, usage, *, ordinary_input=False, model=TERRA_MODEL):
    """Price validated usage, preserving the legacy default for Stage 6."""
    if usage is None:
        return None
    used_in = usage.get("input_tokens")
    used_out = usage.get(
        "output_tokens", 0 if operation in EMBEDDING_OPERATIONS else None
    )
    if any(type(value) is not int or value < 0 for value in (used_in, used_out)):
        return None
    if operation in COUNT_OPERATIONS:
        return Decimal(0) if used_in == used_out == 0 else None
    if operation in EMBEDDING_OPERATIONS:
        return (
            Decimal(PRICES["embedding"]) * used_in / 1_000_000
            if used_out == 0
            else None
        )
    if operation not in GENERATION_OPERATIONS:
        return None
    return generation_price(model, usage, ordinary_input=ordinary_input)


def price_provider_result(result, *, ordinary_input=False, profile=LEGACY_PROFILE):
    """Price a result only when its operation, model and tier match the profile."""
    profile_record(profile)
    operation = result["operation"]
    expected_model = operation_model(profile, operation)
    if profile == EXPANDED_PROFILE and (
        result.get("requested_model") != expected_model
        or result.get("requested_service_tier")
        != (READER_SERVICE_TIER if operation in GENERATION_OPERATIONS else None)
    ):
        return None
    if (
        operation in EMBEDDING_OPERATIONS
        and result.get("response_model") != expected_model
    ):
        return None
    if operation in GENERATION_OPERATIONS and (
        result.get("response_model"),
        result.get("response_service_tier"),
    ) != (expected_model, READER_SERVICE_TIER):
        return None
    if result["status"] not in {"completed", "usage_mismatch"}:
        return None
    return estimate_request_cost(
        operation, result["usage"], ordinary_input=ordinary_input, model=expected_model
    )


def reconcile_build_prices(rows):
    """Sum matched attempt/result pairs; retain known costs on incomplete builds."""
    rows = tuple(rows)
    start = next((row for row in rows if row["event"] == "run_started"), {})
    profile = start.get("model_profile", LEGACY_PROFILE)
    profile_identity = profile_record(profile)
    if any(start.get(key) != value for key, value in profile_identity.items()):
        raise ValueError("Build price schedule differs from its model profile")
    attempts = {}
    results = {}
    for row in rows:
        if row["event"] not in {"provider_attempt", "provider_result"}:
            continue
        target = attempts if row["event"] == "provider_attempt" else results
        number = row["request_number"]
        if number in target:
            raise ValueError(
                "Provider request appears more than once in the build trace"
            )
        target[number] = row
    if not results.keys() <= attempts.keys():
        raise ValueError("Build provider result has no matching attempt")
    observed = ordinary = Decimal(0)
    missing = []
    for number, attempt in attempts.items():
        result = results.get(number)
        compare = ["operation"]
        if profile == EXPANDED_PROFILE:
            compare.extend(("requested_model", "requested_service_tier", "graph_phase"))
        if result is not None and any(
            result.get(key) != attempt.get(key) for key in compare
        ):
            raise ValueError("Build provider result differs from its attempt")
        cost = (
            price_provider_result(result, profile=profile)
            if result is not None
            else None
        )
        if cost is None:
            missing.append(number)
        else:
            observed += cost
            ordinary += price_provider_result(
                result, ordinary_input=True, profile=profile
            )
    return {
        "requests": len(attempts),
        "known_spend_usd": str(observed),
        "ordinary_input_sensitivity_usd": str(ordinary),
        "unpriced_requests": missing,
        "price_complete": not missing,
    }


def _schedule(cases):
    """Generate the ordered default comparison of retrieval arms and reader controls."""
    ordered = sorted(
        cases, key=lambda row: stable_digest([EXPERIMENT, row["question_id"]])
    )
    schedule = []
    for arms in (tuple(RAG_LIMITS), tuple(CONTROL_LIMITS)):
        for position, case in enumerate(ordered):
            offset = position % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                if arm != "reference-evidence" or case["answerable"]:
                    schedule.append([case["question_id"], arm])
    return schedule


def _arguments(arm):
    """Build the CLI argument list for one retrieval or diagnostic arm."""
    if arm in RAG_LIMITS:
        command = [
            ".venv/bin/rag-lab",
            "ask",
            "--method",
            arm,
            "--question",
            "{question}",
        ]
    else:
        command = [
            ".venv/bin/python",
            "-m",
            "rag_lab.diagnostics",
            "--arm",
            arm,
            "--case-id",
            "{case_id}",
        ]
    return [
        *command,
        "--allow-api",
        "--max-requests",
        str(LIMITS[arm]["requests"]),
        "--max-tokens",
        str(LIMITS[arm]["tokens"]),
    ]


def _control_contexts(cases, corpus, reader):
    """Estimate the evidence supplied to each diagnostic control before execution."""
    controls = []
    sources = {source.document_id: source for source in corpus.sources}
    for case in cases:
        groups = {
            group["group_id"]: [
                [resolve_excerpt(sources, span) for span in option["spans"]]
                for option in group["alternatives"]
            ]
            for group in case["required_evidence_groups"]
        }
        for span in case["abstention_context"]:
            resolve_excerpt(sources, span)
        for arm in CONTROL_LIMITS:
            if arm == "reference-evidence" and not case["answerable"]:
                continue
            evidence = control_evidence(arm, corpus, case, reader)
            if arm in {"reference-evidence", "full-document"} and covered_groups(
                groups, evidence.passages
            ) != tuple(groups):
                raise ValueError(
                    "A diagnostic context omits an annotated evidence group"
                )
            # The input-count endpoint will verify the actual wire count before generation.
            local_tokens = len(
                reader.encode_ordinary(reader_input(case["question"], evidence))
            )
            config = reader_config(arm)
            if local_tokens + config["max_output_tokens"] >= LIMITS[arm]["tokens"]:
                raise ValueError(
                    "A diagnostic payload cannot fit its proposed token allowance"
                )
            controls.append(
                {
                    "case_id": case["question_id"],
                    "arm": arm,
                    "local_user_input_tokens": local_tokens,
                    **evidence_record(evidence),
                }
            )
    return controls


def make_plan():
    """Bind corpus, cases, inputs and runtime settings into the legacy benchmark plan."""

    def digest(path):
        """Hash the bytes of one required benchmark input."""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    for path, expected in DATASET_HASHES.items():
        if digest(path) != expected:
            raise ValueError(f"Dataset identity mismatch for {path}")
    cases = evaluation_cases(annotations=True)
    counts = Counter(case["category"] for case in cases)
    if (
        counts
        != {
            "simple_factual": 5,
            "exact_identifier": 5,
            "context_temporal": 5,
            "multi_hop": 5,
            "unanswerable": 4,
        }
        or [case["question_id"] for case in cases]
        != [f"EVAL-{n:02d}" for n in range(1, 25)]
        or any(
            case["answerable"] != (case["category"] != "unanswerable") for case in cases
        )
    ):
        raise ValueError("Held-out split does not match the approved protocol")
    corpus = approved_corpus()
    original = original_index(corpus)
    indexes = {
        **dict.fromkeys(("vector", "hybrid", "agentic"), original.fingerprint),
        "contextual": contextual_index(corpus).fingerprint,
        "graph": graph_index(corpus).fingerprint,
    }
    if indexes != INDEXES:
        raise ValueError(
            "Index identities do not match the accepted development indexes"
        )
    reader, _ = cached_encoding(READER_ENCODING)
    schedule = _schedule(cases)
    arms = Counter(arm for _, arm in schedule)
    totals = {
        arm: {key: cap * arms[arm] for key, cap in limits.items()}
        for arm, limits in LIMITS.items()
    }
    paths = [
        *DATASET_HASHES,
        PROTOCOL,
        Path("uv.lock"),
        Path("pyproject.toml"),
        Path("compose.yaml"),
        *sorted(Path("src/rag_lab").glob("*.py")),
    ]
    return {
        "experiment": EXPERIMENT,
        "paid_execution_authorized": False,
        "sha256": {str(path): digest(path) for path in paths},
        "corpus_fingerprint": corpus.fingerprint,
        "indexes": indexes,
        "embedding": {
            "model": original.embedding_model,
            "dimensions": original.dimensions,
        },
        "reader": READER_CONFIG,
        "closed_book_reader": reader_config("closed-book"),
        "hybrid": HYBRID_CONFIG,
        "contextual": CONTEXTUAL_CONFIG,
        "graph": GRAPH_CONFIG,
        "graph_workload": graph_workload(corpus),
        "agentic": AGENTIC_CONFIG,
        "limits": {
            "candidates": CANDIDATE_LIMIT,
            "rag_and_reference_passages": PASSAGE_LIMIT,
            "rag_and_reference_evidence_tokens": EVIDENCE_TOKEN_LIMIT,
            "full_document_passages": len(corpus.sources),
            "full_document_evidence_tokens": FULL_DOCUMENT_EVIDENCE_LIMIT,
            "closed_book_source_tokens": 0,
            "provider_attempt_timeout_seconds": ATTEMPT_TIMEOUT,
            "invocation_timeout_seconds": 240,
            "retries": 0,
        },
        "tokenizer_vocabularies": VOCABULARY_SHA256,
        "packages": {
            name: version(name)
            for name in (
                "openai",
                "asyncpg",
                "pgvector",
                "lightrag-hku",
                "rank-bm25",
                "langgraph",
                "langsmith",
                "pydantic",
                "tiktoken",
            )
        },
        "cases": [
            {
                **{key: case[key] for key in ("question_id", "category", "answerable")},
                "question_fingerprint": stable_digest(case["question"]),
            }
            for case in cases
        ],
        "schedule_fields": ["case_id", "arm"],
        "schedule": schedule,
        "planned_per_arm": arms,
        "command_templates": {arm: _arguments(arm) for arm in LIMITS},
        "per_case_limits": LIMITS,
        "per_arm_limits": totals,
        "overall_limits": {
            key: sum(arm[key] for arm in totals.values())
            for key in ("requests", "tokens")
        },
        "pricing_usd_per_million_tokens": PRICES,
        "control_contexts": _control_contexts(cases, corpus, reader),
    }


def main(argv=None):
    """Parse the benchmark planning command and write its result without dispatching runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path, metavar="PLAN")
    mode.add_argument("--check", type=Path, metavar="PLAN")
    mode.add_argument("--plan-run", type=Path, metavar="RUN_SPEC")
    parser.add_argument("--spec-sha256", help="approved SHA-256 for --plan-run")
    args = parser.parse_args(argv)
    if (args.plan_run is None) != (args.spec_sha256 is None):
        parser.error("--plan-run and --spec-sha256 must be supplied together")
    try:
        if args.plan_run is not None:
            from rag_lab.run_spec import prepare_run

            run = prepare_run(args.plan_run, args.spec_sha256)
            print(json.dumps(run.record, indent=2, allow_nan=False))
            return
        # Compare JSON-native types, including tuples serialized by existing configurations.
        payload = json.dumps(make_plan(), indent=2, allow_nan=False) + "\n"
        if args.freeze:
            args.freeze.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor = os.open(
                args.freeze, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(payload)
        elif args.check.read_text(encoding="utf-8") != payload:
            raise ValueError("Recomputed protocol differs from the frozen plan")
        plan = json.loads(payload)
        print(
            f"{plan['experiment']}: {len(plan['schedule'])} planned cases, 0 provider requests"
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"benchmark: {error}\n")


if __name__ == "__main__":
    main()
