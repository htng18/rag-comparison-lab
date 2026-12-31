"""Plan versioned offline evaluations using the lab adapters."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import Field

from rag_lab.cli import (
    adapter_configuration,
    index_for_method,
    load_command_corpus,
    query_identity,
)
from rag_lab.diagnostics import (
    DATASET_HASHES,
    FULL_DOCUMENT_EVIDENCE_LIMIT,
    reader_config,
)
from rag_lab.documents import (
    SHA256,
    Corpus,
    Tokenizer,
    local_path,
    matches,
    stable_digest,
    verified_bytes,
)
from rag_lab.evaluation import (
    Case,
    Digest,
    FileRef,
    Label,
    Record,
    Split,
    VersionedRecord,
    load_dataset,
    question_key,
    read_record,
)
from rag_lab.evidence import (
    CANDIDATE_LIMIT,
    EVIDENCE_TOKEN_LIMIT,
    PASSAGE_LIMIT,
    answer_contract_record,
)
from rag_lab.graph import graph_build_config, graph_query_options
from rag_lab.provider import (
    ATTEMPT_TIMEOUT,
    EXPANDED_PROFILE,
    LEGACY_PROFILE,
    ModelProfile,
    profile_record,
)
from rag_lab.settings import DEFAULT_CHUNKS, DEFAULT_QUERY, ChunkSettings, QuerySettings
from rag_lab.tokenizers import EMBEDDING_ENCODING, cached_encoding

Arm = Literal[
    "vector",
    "hybrid",
    "contextual",
    "graph",
    "agentic",
    "closed-book",
    "full-document",
    "reference-evidence",
]
INDEX_KIND = {
    "vector": "original",
    "hybrid": "original",
    "agentic": "original",
    "contextual": "contextual",
    "graph": "graph",
}
INDEX_METHOD = {"original": "vector", "contextual": "contextual", "graph": "graph"}
INVOCATION_TIMEOUT = 240
QUESTION_ONLY_EXECUTION = "stage11-question-only-v1"


class Limits(Record):
    """Require positive request and inference-token caps for an arm."""

    requests: int = Field(gt=0)
    tokens: int = Field(gt=0)


class ArmSpec(Record):
    """Declare a comparison arm, configuration version, limits and optional query settings."""

    arm: Arm
    configuration: Literal["default-v1", "parameters-v1"]
    limits: Limits
    query: QuerySettings | None = None


class Comparison(Record):
    """Name a planned comparison between two declared arms."""

    comparison_id: Label
    challenger: Arm
    baseline: Arm


class Condition(Record):
    """Bind one corpus, dataset, optional receipt and selected questions to a condition."""

    condition_id: Label
    corpus: FileRef
    dataset: FileRef
    inventory: FileRef | None = None
    cases: list[Label] | None = Field(default=None, min_length=1)


class CaseRef(Record):
    """Identify one case within a named condition for a paired comparison."""

    condition_id: Label
    case_id: Label


class ScalePair(Record):
    """Identify a question family represented in at least two corpus conditions."""

    pair_id: Label
    cases: list[CaseRef] = Field(min_length=2)


class RunSpec(Record):
    """Describe a versioned offline schedule with bounded arms and frozen input identities."""

    schema_version: int = Field(ge=1, le=2)
    run_id: Label
    split: Split
    conditions: list[Condition] = Field(min_length=1)
    arms: list[ArmSpec] = Field(min_length=1)
    comparisons: list[Comparison] = Field(default_factory=list)
    scale_pairs: list[ScalePair] = Field(default_factory=list)
    purpose: Literal["evaluation", "tuning"] = "evaluation"
    chunks: ChunkSettings = DEFAULT_CHUNKS
    graph_chunks: ChunkSettings = DEFAULT_CHUNKS
    model_profile: ModelProfile = LEGACY_PROFILE
    implementation_sha256: Digest | None = None


class IndexReceipt(Record):
    """Bind an index fingerprint, storage digest and optional GraphRAG instance to a corpus."""

    corpus_fingerprint: Digest
    fingerprint: Digest
    embedding_model: Label
    dimensions: int = Field(gt=0)
    storage_sha256: Digest
    graph_instance: Digest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class InventoryReceipt(VersionedRecord):
    """Bind the accepted index receipts to a specific corpus manifest and version."""

    corpus_id: Label
    corpus_version: Label
    manifest_sha256: Digest
    indexes: dict[Literal["original", "contextual", "graph"], IndexReceipt] = Field(
        min_length=1
    )


@dataclass(frozen=True)
class PreparedCondition:
    """Keep verified in-memory corpus, cases and receipt data for one condition."""

    corpus: Corpus
    dataset_key: tuple[str, str, str]
    split_sha256: str
    cases: dict[str, Case]
    inventory: InventoryReceipt | None
    inventory_sha256: str | None


@dataclass(frozen=True)
class PreparedRun:
    """Hold the derived schedule, validated conditions and pinned tokenizer for execution."""

    record: dict
    conditions: dict[str, PreparedCondition]
    tokenizer: Tokenizer


def distinct(keys, description):
    """Reject duplicate entries in a specified identifier collection."""
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate {description}")


def corpus_identity(corpus):
    """Return the corpus identifiers and digests recorded in a schedule or receipt."""
    return {
        "corpus_id": corpus.corpus_id,
        "corpus_version": corpus.version,
        "manifest_sha256": corpus.manifest_sha256,
    }


def check_inventory_receipt(receipt, corpus, kinds, *, profile=LEGACY_PROFILE):
    """Require every requested index receipt to match the expected corpus and configuration."""
    if receipt.model_dump(exclude={"schema_version", "indexes"}) != corpus_identity(
        corpus
    ):
        raise ValueError("Inventory receipt belongs to a different corpus manifest")
    if not kinds <= receipt.indexes.keys():
        raise ValueError("Inventory receipt is missing a scheduled index")
    for kind, stored in receipt.indexes.items():
        if stored.graph_instance is not None and (
            kind != "graph" or profile != EXPANDED_PROFILE
        ):
            raise ValueError(
                "Physical instance is scoped to the expanded GraphRAG index"
            )
        index = index_for_method(corpus, INDEX_METHOD[kind], profile=profile)
        if stored.model_dump(exclude={"storage_sha256", "graph_instance"}) != asdict(
            index
        ):
            raise ValueError("Inventory receipt has an incompatible index identity")


def _prepare_condition(condition, parent, spec, kinds, tokenizer, tokenizer_version):
    """Resolve and validate all frozen inputs for one condition before scheduling cases."""
    split = spec.split
    corpus = load_command_corpus(
        condition.corpus.resolve(parent),
        condition.corpus.sha256,
        tokenizer,
        tokenizer_version,
        layout=spec.chunks,
        graph_layout=spec.graph_chunks,
    )
    dataset, splits = load_dataset(
        condition.dataset.resolve(parent),
        condition.dataset.sha256,
        corpus,
        development_only=spec.purpose == "tuning"
        or spec.model_profile == EXPANDED_PROFILE,
    )
    if split not in splits:
        raise ValueError("Scheduled split is missing from the dataset")
    cases = splits[split]
    if condition.cases is not None:
        distinct(condition.cases, "case ID in condition")
        if not set(condition.cases) <= cases.keys():
            raise ValueError("Scheduled case is absent from its declared split")
        cases = {key: cases[key] for key in condition.cases}
    inventory = None
    if condition.inventory is not None:
        raw = verified_bytes(
            condition.inventory.resolve(parent),
            condition.inventory.sha256,
            description="inventory receipt",
        )
        inventory = read_record(InventoryReceipt, raw, "inventory receipt")
        check_inventory_receipt(inventory, corpus, kinds, profile=spec.model_profile)
    return (
        PreparedCondition(
            corpus,
            (dataset.dataset_id, dataset.dataset_version, condition.dataset.sha256),
            dataset.splits[split].sha256,
            cases,
            inventory,
            condition.inventory.sha256 if condition.inventory is not None else None,
        ),
        splits,
    )


def _declared_scale_pairs(spec, conditions):
    """Check explicit question pairings against condition membership and case identities."""
    cases = {
        (key, case.question_id): case
        for key, condition in conditions.items()
        for case in condition.cases.values()
    }
    by_question = {}
    for key, case in cases.items():
        by_question.setdefault(question_key(case.question), set()).add(key)

    declared = {}
    distinct([pair.pair_id for pair in spec.scale_pairs], "scale pair ID")
    for pair in spec.scale_pairs:
        refs = [(ref.condition_id, ref.case_id) for ref in pair.cases]
        distinct([condition for condition, _ in refs], "condition in scale pair")
        if not set(refs) <= cases.keys() or any(key in declared for key in refs):
            raise ValueError("Unknown or repeated case in scale pair")
        first = cases[refs[0]]
        signature = (first.question, first.family_id, first.category, first.answerable)
        if set(refs) != by_question[question_key(first.question)] or any(
            (
                cases[key].question,
                cases[key].family_id,
                cases[key].category,
                cases[key].answerable,
            )
            != signature
            for key in refs
        ):
            raise ValueError("A scale pair must bind every occurrence of the same case")
        if len({conditions[key].corpus.fingerprint for key, _ in refs}) != len(refs):
            raise ValueError("A scale pair must use distinct corpus identities")
        declared.update(dict.fromkeys(refs, pair.pair_id))

    if any(
        len(refs) > 1 and not refs <= declared.keys() for refs in by_question.values()
    ):
        raise ValueError("Repeated question needs a declared within-split scale pair")
    return declared


def _configuration(arm, graph_layout, profile, *, schema_version):
    """Resolve an arm's effective defaults, overrides and identity-bearing configuration."""
    method, query = arm.arm, arm.query
    evidence = (
        {
            "passage_limit": query.passage_limit if query else PASSAGE_LIMIT,
            "evidence_token_limit": query.evidence_token_limit
            if query
            else EVIDENCE_TOKEN_LIMIT,
        }
        if method in INDEX_KIND or method == "reference-evidence"
        else {
            "evidence_token_limit": (
                FULL_DOCUMENT_EVIDENCE_LIMIT if method == "full-document" else 0
            )
        }
    )
    return {
        "version": arm.configuration,
        "reader": reader_config(method, profile=profile),
        **answer_contract_record(schema_version),
        **profile_record(profile),
        "attempt_timeout_seconds": ATTEMPT_TIMEOUT,
        "invocation_timeout_seconds": INVOCATION_TIMEOUT,
        "retries": 0,
        **evidence,
        **(
            {"candidate_limit": CANDIDATE_LIMIT}
            if method in INDEX_KIND and query is None
            else {}
        ),
        **({"query_settings": query.effective(method)} if query is not None else {}),
        **(
            {
                "graph_build": graph_build_config(graph_layout, profile=profile),
                "graph_query": graph_query_options(
                    (query or DEFAULT_QUERY).graph_top_k,
                    (query or DEFAULT_QUERY).graph_chunk_top_k,
                ),
            }
            if method == "graph"
            else {}
        ),
        **adapter_configuration(
            method, query, graph_layout, profile=profile, schema_version=schema_version
        ),
    }


def _schedule(spec, conditions, scale_pairs, *, question_only=False):
    """Create ordered run positions and pair records from the validated conditions and arms."""
    configurations = {}
    entries = []
    comparisons = []
    for arm in spec.arms:
        config = _configuration(
            arm,
            spec.graph_chunks,
            spec.model_profile,
            schema_version=spec.schema_version,
        )
        configurations[arm.arm] = {"sha256": stable_digest(config), **config}
    for name, condition in sorted(conditions.items()):
        order = sorted(
            condition.cases, key=lambda key: stable_digest([spec.run_id, name, key])
        )
        for count, case_id in enumerate(order):
            case = condition.cases[case_id]
            positions = {}
            offset = count % len(spec.arms)
            for arm in spec.arms[offset:] + spec.arms[:offset]:
                kind = INDEX_KIND.get(arm.arm)
                position = len(entries) + 1
                positions[arm.arm] = position
                eligible = arm.arm != "reference-evidence" or case.answerable
                index = (
                    asdict(
                        index_for_method(
                            condition.corpus, arm.arm, profile=spec.model_profile
                        )
                    )
                    if kind
                    else None
                )
                query = (
                    query_identity(
                        index,
                        arm.arm,
                        arm.query,
                        adapter_configuration(
                            arm.arm,
                            arm.query,
                            spec.graph_chunks,
                            profile=spec.model_profile,
                            schema_version=spec.schema_version,
                        ),
                        profile=spec.model_profile,
                        schema_version=spec.schema_version,
                    )
                    if arm.query is not None
                    else {}
                )
                entries.append(
                    {
                        "position": position,
                        "run_id": spec.run_id,
                        "condition_id": name,
                        "corpus": {
                            **corpus_identity(condition.corpus),
                            "fingerprint": condition.corpus.fingerprint,
                        },
                        "case_key": [*condition.dataset_key, spec.split, case_id],
                        "split_sha256": condition.split_sha256,
                        **({} if question_only else {"family_id": case.family_id}),
                        "question_fingerprint": stable_digest(case.question),
                        "arm": arm.arm,
                        "configuration_sha256": configurations[arm.arm]["sha256"],
                        "inventory_sha256": condition.inventory_sha256
                        if kind
                        else None,
                        "index": index,
                        **(
                            {"query_fingerprint": query["query_fingerprint"]}
                            if query
                            else {}
                        ),
                        "limits": arm.limits.model_dump(),
                        "eligible": eligible,
                        "ineligible_reason": None
                        if eligible
                        else "reference requires an answerable case",
                        "scale_pair_id": scale_pairs.get((name, case_id)),
                    }
                )
            for comparison in spec.comparisons:
                comparisons.append(
                    {
                        "condition_id": name,
                        "case_key": [*condition.dataset_key, spec.split, case_id],
                        "comparison_id": comparison.comparison_id,
                        "challenger_position": positions[comparison.challenger],
                        "baseline_position": positions[comparison.baseline],
                    }
                )
    return configurations, entries, comparisons


def tuning_implementation():
    """Hash the local application, experiment scripts and lockfile for tuning identity."""
    root = Path(__file__).resolve().parents[2]
    paths = [
        *sorted((root / "src/rag_lab").glob("*.py")),
        *sorted((root / "scripts").glob("*.py")),
        root / "uv.lock",
    ]
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def check_tuning_condition(condition, cases):
    """Enforce a tuning condition's development-only case and corpus requirements."""
    if condition.corpus.version == "synthetic-v1":
        raise ValueError(
            "Inspected historical corpus and splits are excluded from tuning"
        )
    # Repackaging the retained questions under a new dataset ID must not admit them.
    for case in cases:
        if question_key(case.question) in historical_questions():
            raise ValueError("Inspected historical questions are excluded from tuning")


@lru_cache(maxsize=1)
def historical_questions():
    """Load normalized questions from the historical reference set for overlap checks."""
    from rag_lab.documents import json_object

    return frozenset(
        question_key(case["question"])
        for path, digest in DATASET_HASHES.items()
        if path.suffix == ".jsonl"
        for line in verified_bytes(
            path, digest, description="historical split"
        ).splitlines()
        for case in [json_object(line)]
    )


def prepare_run(path: Path, expected_sha256: str) -> PreparedRun:
    """Verify the run spec and its implementation and data bindings before building a schedule.

    Resolve local paths, validate corpus and dataset identities, and apply the
    profile-specific schedule and overlap rules. This preparation does not run
    retrieval, query a provider or build indexes.
    """
    if not matches(expected_sha256, SHA256):
        raise ValueError("A run specification requires an approved SHA-256")
    raw = verified_bytes(path, expected_sha256, description="run specification")
    spec = read_record(RunSpec, raw, "run specification")
    if spec.model_profile == EXPANDED_PROFILE and spec.split != "dev":
        raise ValueError(
            "The expanded model profile is restricted to development until final-test release"
        )
    implementation = (
        tuning_implementation()
        if spec.purpose == "tuning" or spec.implementation_sha256 is not None
        else None
    )
    if (
        spec.implementation_sha256 is not None
        and stable_digest(implementation) != spec.implementation_sha256
    ):
        raise ValueError("Implementation differs from the approved specification")
    distinct([condition.condition_id for condition in spec.conditions], "condition ID")
    distinct([arm.arm for arm in spec.arms], "arm")
    distinct([item.comparison_id for item in spec.comparisons], "comparison ID")
    arms = {arm.arm for arm in spec.arms}
    if any(
        pair.challenger == pair.baseline or not {pair.challenger, pair.baseline} <= arms
        for pair in spec.comparisons
    ):
        raise ValueError("Comparison must name two distinct scheduled arms")
    kinds = {INDEX_KIND[arm] for arm in arms if arm in INDEX_KIND}
    if "chunks" in spec.model_fields_set and not (kinds - {"graph"}):
        raise ValueError("Original chunk settings require a local retrieval arm")
    if "graph_chunks" in spec.model_fields_set and "graph" not in kinds:
        raise ValueError("Graph chunk settings require a graph arm")
    specifications = {arm.arm: arm for arm in spec.arms}
    for arm in spec.arms:
        if (arm.configuration == "parameters-v1") != (arm.query is not None):
            raise ValueError("parameters-v1 requires a query settings object")
        if arm.query is not None:
            if arm.arm not in INDEX_KIND:
                raise ValueError("Query settings require a RAG arm")
            arm.query.effective(arm.arm)
    for pair in spec.comparisons:
        first, second = (
            specifications[name] for name in (pair.challenger, pair.baseline)
        )
        if (
            first.arm in INDEX_KIND
            and second.arm in INDEX_KIND
            and (first.query or DEFAULT_QUERY).packing()
            != (second.query or DEFAULT_QUERY).packing()
        ):
            raise ValueError("Compared RAG arms require the same evidence limits")
        if {first.arm, second.arm} == {"hybrid", "agentic"} and (
            (first.query or DEFAULT_QUERY).hybrid()
            != (second.query or DEFAULT_QUERY).hybrid()
        ):
            raise ValueError("Paired Agentic Hybrid must reuse Hybrid query settings")
    if spec.purpose == "tuning" and (spec.split != "dev" or arms - INDEX_KIND.keys()):
        raise ValueError("Tuning accepts only development cases and RAG arms")

    tokenizer, version = cached_encoding(EMBEDDING_ENCODING)
    conditions = {}
    members = {"dev": set(), "eval": set()}
    for item in spec.conditions:
        condition, by_split = _prepare_condition(
            item, local_path(path).parent, spec, kinds, tokenizer, version
        )
        conditions[item.condition_id] = condition
        if spec.purpose == "tuning":
            check_tuning_condition(condition, by_split["dev"].values())
        namespace = condition.dataset_key[0]
        for split, cases in by_split.items():
            for case in cases.values():
                members[split].update(
                    (
                        ("question", question_key(case.question)),
                        ("case", namespace, case.question_id),
                        ("family", namespace, case.family_id),
                    )
                )
    if members["dev"] & members["eval"]:
        raise ValueError(
            "Case, family or question overlap between development and held-out datasets"
        )
    scale_pairs = _declared_scale_pairs(spec, conditions)
    configurations, entries, comparisons = _schedule(spec, conditions, scale_pairs)
    return PreparedRun(
        {
            "schema_version": spec.schema_version,
            "run_id": spec.run_id,
            "spec_sha256": expected_sha256,
            "split": spec.split,
            **profile_record(spec.model_profile),
            **(
                {"implementation_sha256": spec.implementation_sha256}
                if spec.implementation_sha256 is not None
                else {}
            ),
            **(
                {"purpose": spec.purpose, "implementation": implementation}
                if spec.purpose == "tuning"
                else {}
            ),
            **(
                {
                    "chunks": spec.chunks.model_dump(),
                    "graph_chunks": spec.graph_chunks.model_dump(),
                }
                if spec.purpose == "tuning"
                or spec.chunks != DEFAULT_CHUNKS
                or spec.graph_chunks != DEFAULT_CHUNKS
                else {}
            ),
            "conditions": [item.condition_id for item in spec.conditions],
            "configurations": configurations,
            "schedule": entries,
            "comparisons": comparisons,
            "overall_limits": {
                key: sum(entry["limits"][key] for entry in entries if entry["eligible"])
                for key in ("requests", "tokens")
            },
        },
        conditions,
        tokenizer,
    )
