"""Commands for local source ingestion and metered RAG."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from rag_lab.agentic import AGENTIC_CONFIG, retrieve_agentic
from rag_lab.contextual import (
    build_contextual,
    contextual_config,
    contextual_index,
    contextual_retrieval_texts,
    contextual_workload,
)
from rag_lab.database import (
    claim_build,
    connect,
    index_ready,
    ingest_corpus,
    require_corpus,
    require_index,
    retrieve,
    store_index,
)
from rag_lab.documents import json_object, load_corpus, stable_digest
from rag_lab.evidence import (
    LEGACY_ANSWER_CONTRACT_VERSION,
    AnswerValidationError,
    answer_contract_record,
    evidence_record,
    record_answer_rejection,
    select_evidence,
    validate_answer,
)
from rag_lab.graph import (
    GRAPH_CONFIG,
    build_graph,
    graph_build_config,
    graph_index,
    graph_instance_binding,
    graph_query_options,
    graph_workload,
    require_graph_index,
    retrieve_graph,
)
from rag_lab.hybrid import HYBRID_CONFIG, fuse_rrf, retrieve_bm25
from rag_lab.provider import (
    ATTEMPT_TIMEOUT,
    EXPANDED_PROFILE,
    LEGACY_PROFILE,
    MAX_OUTPUT_TOKENS,
    CompletedAnswerError,
    Meter,
    graph_model_config,
    open_provider,
    operation_limits,
    profile_record,
    reader_model_config,
)
from rag_lab.run_log import RUN_DIRECTORY, open_run
from rag_lab.settings import DEFAULT_CHUNKS, DEFAULT_QUERY, ChunkSettings, QuerySettings
from rag_lab.tokenizers import (
    EMBEDDING_ENCODING,
    READER_ENCODING,
    VOCABULARY_SHA256,
    cached_encoding,
)
from rag_lab.vector import build_workload, original_index

MANIFEST = Path("data/corpus-manifest.json")
MANIFEST_SHA256 = "5070ca4caa73e84de78ea4dcd824d8a6a1b6d2e67954e84c4663cba5090789cb"
DOCUMENTS = Path("data/documents/synthetic-v1")


async def _ingest(corpus):
    """Open the dedicated database and persist the verified originals for this corpus."""
    async with connect() as connection:
        await ingest_corpus(connection, corpus)


async def _initialize():
    """Create the lab schema in the configured database."""
    async with connect(initialize=True):
        return {"database": "rag_lab", "status": "initialized"}


async def _build(connection, corpus, index, tokenizer, meter, record):
    """Build or reuse an original dense index after checking corpus identity and allowance."""
    await claim_build(connection, index)
    status = await index_ready(connection, index)
    if status is False:
        raise ValueError(
            "An incomplete or incompatible index already exists for this fingerprint"
        )
    await require_corpus(connection, corpus)
    if status is True:
        return {"status": "reused", "passages": len(corpus.passages)}

    inputs = {
        passage.passage_id: tokenizer.encode_ordinary(passage.text)
        for passage in corpus.passages
    }
    meter.require(len(inputs), sum(len(tokens) for tokens in inputs.values()))
    vectors = {}
    async with open_provider(meter) as provider:
        for passage_id, tokens in inputs.items():
            vector = await provider.embed(tokens)
            record("passage_embedded", passage_id=passage_id, vector=vector)
            vectors[passage_id] = vector

    await store_index(connection, index, vectors)
    record("index_committed", passages=len(vectors))
    return {"status": "built", "passages": len(vectors)}


def _source_location(passage, filenames, corpus=None):
    """Build a citation's public location from original source coordinates."""
    location = asdict(passage)
    del location["text"]
    if corpus is not None and corpus.corpus_id is not None:
        location["span_key"] = corpus.span_key(passage)
    return {**location, "filename": filenames[passage.document_id]}


def _rrf_candidates(ranked, filenames, corpus):
    """Serialize fused candidates in ranked order with their scores and source locations."""
    return [
        {
            **_source_location(hit.passage, filenames, corpus),
            "rank": rank,
            "rrf_score": hit.score,
        }
        for rank, hit in enumerate(ranked, 1)
    ]


async def _retrieve_local(
    connection,
    index,
    corpus,
    filenames,
    question,
    tokens,
    provider,
    *,
    hybrid,
    retrieval_texts=None,
    query=DEFAULT_QUERY,
):
    """Embed the query and retrieve dense candidates, optionally fusing a BM25 ranking.

    Use retrieval_texts for lexical matching when supplied. Return original hits plus
    trace records, so contextual indexing text never reaches the answer reader.
    """
    lexical = None
    if hybrid:
        started = perf_counter()
        lexical = retrieve_bm25(
            corpus.passages,
            question,
            retrieval_texts=retrieval_texts,
            limit=query.lexical_depth,
        )
        lexical_elapsed = perf_counter() - started
    originals = {passage.passage_id: passage for passage in corpus.passages}
    query_vector = await provider.embed(tokens)
    hits = await retrieve(
        connection,
        index,
        query_vector,
        **(
            {"limit": query.dense_depth}
            if query.dense_depth != DEFAULT_QUERY.dense_depth
            else {}
        ),
    )
    if any(originals.get(hit.passage.passage_id) != hit.passage for hit in hits):
        raise ValueError("Retrieved passages differ from their approved sources")
    dense_candidates = [
        {
            **_source_location(hit.passage, filenames, corpus),
            "rank": hit.rank,
            "cosine_distance": hit.distance,
        }
        for hit in hits
    ]
    if lexical is None:
        return hits, dense_candidates, {}

    ranked = fuse_rrf(hits, lexical, **query.hybrid())
    return (
        ranked,
        _rrf_candidates(ranked, filenames, corpus),
        {
            "dense_candidates": dense_candidates,
            "bm25_candidates": [
                {
                    **_source_location(hit.passage, filenames, corpus),
                    "rank": hit.rank,
                    "bm25_score": hit.score,
                }
                for hit in lexical
            ],
            "bm25_elapsed_seconds": lexical_elapsed,
        },
    )


async def _ask(
    connection,
    corpus,
    index,
    question,
    tokenizer,
    meter,
    record,
    *,
    method,
    query=DEFAULT_QUERY,
    graph_instance=None,
    contract_version=LEGACY_ANSWER_CONTRACT_VERSION,
):
    """Retrieve and pack source evidence for one question, then invoke the shared reader.

    The selected method determines only retrieval. Check index and budget admission,
    record candidate and delivered evidence, and enforce the requested answer
    contract before resolving returned citations to original locations.
    """
    instance = graph_instance_binding(graph_instance)
    if method == "graph":
        require_graph_index(index, **instance)
        meter.require(2, MAX_OUTPUT_TOKENS + 1)
    else:
        await require_index(connection, index)
        query_tokens = tokenizer.encode_ordinary(question)
        meter.require(
            5 if method == "agentic" else 3,
            len(query_tokens) + MAX_OUTPUT_TOKENS + 1,
        )
    reader_tokenizer, _ = cached_encoding(READER_ENCODING)
    filenames = {source.document_id: source.filename for source in corpus.sources}

    started = perf_counter()
    retrieval_texts = (
        await contextual_retrieval_texts(
            connection,
            corpus,
            tokenizer,
            **(
                {"profile": EXPANDED_PROFILE}
                if getattr(meter, "model_profile", LEGACY_PROFILE) == EXPANDED_PROFILE
                else {}
            ),
        )
        if method == "contextual"
        else None
    )
    async with open_provider(meter) as provider:
        rankings = {}
        if method == "graph":
            ranked = await retrieve_graph(
                connection,
                corpus,
                index,
                question,
                tokenizer,
                provider,
                record,
                **instance,
                **(
                    {"top_k": query.graph_top_k, "chunk_top_k": query.graph_chunk_top_k}
                    if (query.graph_top_k, query.graph_chunk_top_k) != (30, 30)
                    else {}
                ),
            )
            candidates = [
                {
                    **_source_location(hit.passage, filenames, corpus),
                    "rank": hit.rank,
                    "graph_chunk_id": hit.chunk_id,
                }
                for hit in ranked
            ]
        elif method == "agentic":

            async def retrieve_round(round_question, round_number):
                """Budget, execute and record one Agentic Hybrid round with the supplied query."""
                round_started = perf_counter()
                tokens = (
                    query_tokens
                    if round_number == 1
                    else tokenizer.encode_ordinary(round_question)
                )
                if round_number == 2:
                    meter.require(3, len(tokens) + MAX_OUTPUT_TOKENS + 1)
                hits, candidates, rankings = await _retrieve_local(
                    connection,
                    index,
                    corpus,
                    filenames,
                    round_question,
                    tokens,
                    provider,
                    hybrid=True,
                    query=query,
                )
                record(
                    "hybrid_retrieval_round",
                    round=round_number,
                    query_fingerprint=stable_digest(round_question),
                    query_tokens_fingerprint=stable_digest(tokens),
                    elapsed_seconds=perf_counter() - round_started,
                    candidates=candidates,
                    **rankings,
                )
                return hits

            ranked = await retrieve_agentic(
                question,
                retrieve_round,
                provider.assess,
                reader_tokenizer,
                record,
                round_depth=query.round_depth,
            )
            candidates = _rrf_candidates(ranked, filenames, corpus)
        else:
            ranked, candidates, rankings = await _retrieve_local(
                connection,
                index,
                corpus,
                filenames,
                question,
                query_tokens,
                provider,
                hybrid=method in {"hybrid", "contextual"},
                retrieval_texts=retrieval_texts,
                query=query,
            )
        evidence = select_evidence(
            [hit.passage for hit in ranked], reader_tokenizer, **query.packing()
        )
        record(
            "evidence_selected",
            elapsed_seconds=perf_counter() - started,
            candidates=candidates,
            **evidence_record(evidence),
            **rankings,
        )
        try:
            output = await provider.answer(question, evidence)
        except CompletedAnswerError:
            record_answer_rejection(
                record, "unusable_completed_response", contract_version=contract_version
            )
            raise
        try:
            answer = validate_answer(
                output, evidence, contract_version=contract_version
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
    delivered = {passage.passage_id: passage for passage in evidence.passages}
    return {
        "status": "answered",
        "answer": answer.answer,
        "abstained": answer.abstained,
        "citations": [
            _source_location(delivered[citation], filenames, corpus)
            for citation in answer.citations
        ],
    }


def adapter_configuration(
    method,
    query=None,
    graph_layout=DEFAULT_CHUNKS,
    *,
    profile=LEGACY_PROFILE,
    schema_version=1,
):
    """Describe the same settings consumed at the retrieval boundary."""
    hybrid = HYBRID_CONFIG
    agentic = AGENTIC_CONFIG
    graph = GRAPH_CONFIG
    if method == "graph" and profile == EXPANDED_PROFILE:
        graph = {**graph, "model": graph_model_config(profile)}
    if query is not None and method in {"hybrid", "contextual", "agentic"}:
        hybrid = {
            key: value
            for key, value in HYBRID_CONFIG.items()
            if key != "candidate_limit_per_list"
        }
        hybrid.update(
            dense_depth=query.dense_depth,
            lexical_depth=query.lexical_depth,
            rrf_k=query.rrf_k,
        )
        agentic = {
            **AGENTIC_CONFIG,
            "hybrid": hybrid,
            "round_depth": query.round_depth,
        }
    if method == "graph" and (schema_version == 2 or query is not None):
        settings = query or DEFAULT_QUERY
        graph = {
            **graph,
            "options": graph_build_config(graph_layout, profile=profile)["options"],
            "retrieval": graph_query_options(
                settings.graph_top_k, settings.graph_chunk_top_k
            ),
        }
    return {
        **({"hybrid": hybrid} if method in {"hybrid", "contextual", "agentic"} else {}),
        **({"agentic": agentic} if method == "agentic" else {}),
        **(
            {"contextual": contextual_config(profile)} if method == "contextual" else {}
        ),
        **({"graph": graph} if method == "graph" else {}),
    }


def query_identity(
    index, method, query, adapters, *, profile=LEGACY_PROFILE, schema_version=1
):
    """Record the exact index, adapter, reader and effective query settings for a trace."""
    settings = query.effective(method)
    return {
        "query_settings": settings,
        "query_fingerprint": stable_digest(
            [
                "parameters-v1",
                index["fingerprint"],
                method,
                settings,
                adapters,
                reader_model_config(profile),
                VOCABULARY_SHA256[READER_ENCODING],
                *([profile_record(profile)] if profile != LEGACY_PROFILE else []),
                *(
                    [answer_contract_record(schema_version)]
                    if schema_version == 2
                    else []
                ),
            ]
        ),
    }


async def _metered(
    args,
    corpus,
    tokenizer,
    *,
    preflight=None,
    evaluation=None,
    trace_directory=None,
    graph_build_deadline=None,
    graph_instance=None,
    active_deadline=None,
    schema_version=1,
):
    """Dispatch one admitted CLI operation and retain its accounting through failure.

    Resolve the operation's index and trace identities before calling its adapter.
    Apply supplied preflight, graph-instance and deadline settings at the dispatch
    boundary. Use the established receipt and logging paths for the selected command.
    """
    contextual = args.method == "contextual"
    graph = args.method == "graph"
    profile = getattr(args, "model_profile", LEGACY_PROFILE)
    if graph_build_deadline is not None and (
        not graph or args.command != "build" or profile != EXPANDED_PROFILE
    ):
        raise ValueError(
            "An approved deadline is scoped to the expanded GraphRAG build"
        )
    if graph_instance is not None and (
        not graph
        or args.command != "ask"
        or profile != EXPANDED_PROFILE
        or preflight is None
    ):
        raise ValueError("A GraphRAG physical instance requires a receipt-bound query")
    instance = graph_instance_binding(
        graph_build_deadline.graph_instance
        if graph_build_deadline is not None
        else graph_instance
    )
    index = index_for_method(corpus, args.method, profile=profile)
    query = getattr(args, "query", None)
    adapters = adapter_configuration(
        args.method,
        query,
        corpus.graph_layout,
        profile=profile,
        schema_version=schema_version,
    )
    retrieval = adapters.get("agentic", adapters.get("hybrid"))
    with open_run(
        trace_directory if trace_directory is not None else RUN_DIRECTORY,
        command=args.command,
        method=args.method,
        index=asdict(index),
        max_requests=args.max_requests,
        max_model_tokens=args.max_tokens,
        attempt_timeout_seconds=ATTEMPT_TIMEOUT,
        retries=0,
        **instance,
        **profile_record(profile),
        **(
            {
                "build_approval_sha256": graph_build_deadline.approval_sha256,
                "chunk_spans_sha256": graph_build_deadline.chunk_spans_sha256,
                "graph_build_session_seconds": graph_build_deadline.session_seconds,
                "teardown_grace_seconds": graph_build_deadline.teardown_seconds,
            }
            if graph_build_deadline is not None
            else {}
        ),
        **(
            {"active_deadline_seconds": args.max_seconds}
            if profile == EXPANDED_PROFILE
            and getattr(args, "max_seconds", None) is not None
            else {}
        ),
        **({"evaluation": evaluation} if evaluation is not None else {}),
        **(
            {
                "corpus_id": corpus.corpus_id,
                "corpus_version": corpus.version,
                "manifest_sha256": corpus.manifest_sha256,
            }
            if corpus.corpus_id is not None
            else {}
        ),
        **(
            {
                "reader": reader_model_config(profile),
                "question_fingerprint": stable_digest(args.question),
                **answer_contract_record(schema_version),
            }
            if args.command == "ask"
            else {}
        ),
        **(
            {
                "retrieval": retrieval,
                "retrieval_fingerprint": stable_digest([index.fingerprint, retrieval]),
            }
            if args.command == "ask"
            and args.method in {"hybrid", "contextual", "agentic"}
            else {}
        ),
        **({"contextual": adapters["contextual"]} if contextual else {}),
        **({"graph": adapters["graph"]} if graph else {}),
        **(
            {"graph_build": graph_build_config(corpus.graph_layout, profile=profile)}
            if graph and corpus.corpus_id is not None
            else {}
        ),
        **(
            {
                "graph_query": graph_query_options(
                    (query or DEFAULT_QUERY).graph_top_k,
                    (query or DEFAULT_QUERY).graph_chunk_top_k,
                )
            }
            if graph and corpus.corpus_id is not None and args.command == "ask"
            else {}
        ),
        **(
            query_identity(
                asdict(index),
                args.method,
                query,
                adapters,
                profile=profile,
                schema_version=schema_version,
            )
            if query is not None
            else {}
        ),
    ) as (path, record):
        meter = Meter(
            args.max_requests,
            args.max_tokens,
            record,
            model_profile=profile,
            operations=operation_limits(args.command, args.method, args.max_requests),
            active_deadline=graph_build_deadline.active_until
            if graph_build_deadline is not None
            else active_deadline,
        )
        meter.verify_service_tier = evaluation is not None
        try:
            async with connect() as connection:
                if preflight is not None:
                    async with connection.transaction(
                        isolation="repeatable_read", readonly=True
                    ):
                        await preflight(connection)
                if args.command == "build":
                    build = {"contextual": build_contextual, "graph": build_graph}.get(
                        args.method, _build
                    )
                    result = await build(
                        connection,
                        corpus,
                        index,
                        tokenizer,
                        meter,
                        record,
                        **(
                            {"build_deadline": graph_build_deadline}
                            if graph_build_deadline is not None
                            else {}
                        ),
                    )
                else:
                    result = await _ask(
                        connection,
                        corpus,
                        index,
                        args.question,
                        tokenizer,
                        meter,
                        record,
                        method=args.method,
                        query=query or DEFAULT_QUERY,
                        contract_version=schema_version,
                        **instance,
                    )
            if graph_build_deadline is not None:
                graph_build_deadline.require_active()
        except (OSError, ValueError, TimeoutError, asyncio.CancelledError):
            print(f"Partial run saved at {path}", file=sys.stderr)
            raise
        finally:
            record("provider_summary", **meter.summary())
    return {
        **result,
        "index_fingerprint": index.fingerprint,
        "usage": meter.summary(),
        "run_file": str(path),
    }


def _positive_integer(value):
    """Parse an argparse limit and reject zero or negative values."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _add_limits(parser):
    """Add the common request, token and trace-output arguments to a subcommand."""
    parser.add_argument(
        "--max-requests", type=_positive_integer, help="total provider attempts"
    )
    parser.add_argument(
        "--max-tokens",
        type=_positive_integer,
        help="total inference input and output tokens",
    )
    parser.add_argument(
        "--max-seconds", type=_positive_integer, help="active command deadline"
    )


def _add_corpus_arguments(parser):
    """Add the manifest path and expected SHA-256 arguments to a subcommand."""
    parser.add_argument("--manifest", type=Path, help="versioned source-only manifest")
    parser.add_argument("--manifest-sha256", help="approved SHA-256 of --manifest")


def load_command_corpus(
    manifest,
    expected,
    tokenizer,
    tokenizer_version,
    *,
    layout=DEFAULT_CHUNKS,
    graph_layout=DEFAULT_CHUNKS,
):
    """Load verified originals using the requested dense and graph chunk layouts."""
    return load_corpus(
        MANIFEST if manifest is None else manifest,
        tokenizer,
        tokenizer_version=tokenizer_version,
        expected_sha256=MANIFEST_SHA256 if manifest is None else expected,
        require_identity=manifest is not None,
        layout=layout,
        graph_layout=graph_layout,
    )


def index_for_method(corpus, method, *, profile=LEGACY_PROFILE):
    """Resolve the expected index identity for the method and model profile."""
    build = {"contextual": contextual_index, "graph": graph_index}.get(method)
    return original_index(corpus) if build is None else build(corpus, profile=profile)


def main(argv=None):
    """Dispatch a lab subcommand and report expected validation failures without a traceback."""
    parser = argparse.ArgumentParser(prog="rag-lab")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-db", help="initialize the dedicated PostgreSQL database")
    ingest = commands.add_parser(
        "ingest", help="parse and store approved original sources"
    )
    ingest.add_argument("--docs", type=Path, help="historical source directory")
    build = commands.add_parser("build", help="estimate or build a retrieval index")
    build.add_argument(
        "--method", choices=("vector", "contextual", "graph"), required=True
    )
    build_mode = build.add_mutually_exclusive_group(required=True)
    build_mode.add_argument("--dry-run", action="store_true")
    build_mode.add_argument(
        "--allow-api", action="store_true", help="allow calls under the explicit limits"
    )
    _add_limits(build)
    ask = commands.add_parser(
        "ask", help="answer a question with cited original evidence"
    )
    ask.add_argument(
        "--method",
        choices=("vector", "hybrid", "contextual", "graph", "agentic"),
        required=True,
    )
    ask.add_argument("--question", required=True)
    ask.add_argument("--allow-api", action="store_true", required=True)
    _add_limits(ask)
    for command in (ingest, build, ask):
        _add_corpus_arguments(command)
        command.add_argument(
            "--chunk-settings", help="JSON object with size and overlap"
        )
    for command in (build, ask):
        command.add_argument(
            "--model-profile",
            choices=(LEGACY_PROFILE, EXPANDED_PROFILE),
            default=LEGACY_PROFILE,
        )
        command.add_argument(
            "--graph-chunk-settings", help="JSON object for the separate graph build"
        )
    ask.add_argument(
        "--query-settings", help="JSON object with method-specific query settings"
    )
    args = parser.parse_args(argv)

    if args.command != "init-db" and (args.manifest is None) != (
        args.manifest_sha256 is None
    ):
        parser.error("--manifest and --manifest-sha256 must be supplied together")
    if getattr(args, "allow_api", False) and (
        args.max_requests is None or args.max_tokens is None
    ):
        parser.error("--allow-api requires both --max-requests and --max-tokens")
    if (
        getattr(args, "allow_api", False)
        and args.model_profile == EXPANDED_PROFILE
        and args.max_seconds is None
    ):
        parser.error(
            "The expanded model profile requires --max-seconds for provider work"
        )
    if args.command == "ask" and not args.question.strip():
        parser.error("--question must contain text")

    try:
        if args.command == "init-db":
            result = asyncio.run(_initialize())
        else:
            if (
                args.command == "ingest"
                and args.docs is not None
                and (
                    args.manifest is not None
                    or args.docs.resolve() != DOCUMENTS.resolve()
                )
            ):
                raise ValueError(
                    "Ingestion is scoped to the signed-off synthetic-v1 corpus"
                )
            graph_settings = getattr(args, "graph_chunk_settings", None)
            query_settings = getattr(args, "query_settings", None)
            profile = getattr(args, "model_profile", LEGACY_PROFILE)
            if profile == EXPANDED_PROFILE and args.manifest is None:
                raise ValueError(
                    "The expanded model profile requires a versioned source manifest"
                )
            if args.manifest is None and any(
                value is not None
                for value in (args.chunk_settings, graph_settings, query_settings)
            ):
                raise ValueError("Custom settings require a versioned source manifest")
            if graph_settings is not None and args.method != "graph":
                raise ValueError("Graph chunk settings require the graph method")
            if (
                args.chunk_settings is not None
                and getattr(args, "method", None) == "graph"
            ):
                raise ValueError("Graph uses the separate --graph-chunk-settings")
            layout = (
                DEFAULT_CHUNKS
                if args.chunk_settings is None
                else ChunkSettings.model_validate(json_object(args.chunk_settings))
            )
            graph_layout = (
                DEFAULT_CHUNKS
                if graph_settings is None
                else ChunkSettings.model_validate(json_object(graph_settings))
            )
            args.query = (
                QuerySettings.model_validate(json_object(query_settings))
                if query_settings is not None
                else None
            )
            if args.query is not None:
                args.query.effective(args.method)
            tokenizer, tokenizer_version = cached_encoding(EMBEDDING_ENCODING)
            corpus = load_command_corpus(
                args.manifest,
                args.manifest_sha256,
                tokenizer,
                tokenizer_version,
                layout=layout,
                graph_layout=graph_layout,
            )
            if args.command == "ingest":
                asyncio.run(_ingest(corpus))
                result = {
                    "corpus_fingerprint": corpus.fingerprint,
                    "documents": len(corpus.sources),
                    "passages": len(corpus.passages),
                }
            elif args.command == "build" and args.dry_run:
                if args.method == "contextual":
                    reader_tokenizer, _ = cached_encoding(READER_ENCODING)
                    result = contextual_workload(
                        corpus, tokenizer, reader_tokenizer, profile=profile
                    )
                elif args.method == "graph":
                    result = graph_workload(corpus, profile=profile)
                else:
                    result = build_workload(corpus, tokenizer)
            else:
                result = asyncio.run(
                    asyncio.wait_for(
                        _metered(
                            args,
                            corpus,
                            tokenizer,
                            schema_version=2 if args.manifest is not None else 1,
                        ),
                        timeout=args.max_seconds,
                    )
                )
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, TimeoutError) as error:
        parser.exit(1, f"rag-lab: {error}\n")


if __name__ == "__main__":
    main()
