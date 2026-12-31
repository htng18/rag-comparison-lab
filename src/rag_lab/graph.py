"""Bounded LightRAG builds and retrieval over isolated lab PostgreSQL workspaces."""

import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from time import perf_counter

from rag_lab.database import (
    DB_HOST,
    DB_NAME,
    DB_PORT,
    DB_USER,
    claim_build,
    database_password,
    require_corpus,
)
from rag_lab.documents import CHUNK_TOKENS, OVERLAP_TOKENS, local_path, stable_digest
from rag_lab.evidence import CANDIDATE_LIMIT
from rag_lab.graph_provenance import (
    graph_locations,
    map_graph_chunks,
    verify_graph_hits,
)
from rag_lab.provider import (
    ATTEMPT_TIMEOUT,
    EXPANDED_PROFILE,
    GRAPH_MODEL_CONFIG,
    LEGACY_PROFILE,
    MAX_EMBEDDING_INPUT,
    BudgetExceeded,
    ProviderError,
    graph_model_config,
    open_provider,
)
from rag_lab.settings import DEFAULT_CHUNKS
from rag_lab.vector import original_index

GRAPH_DIRECTORY = Path("results/graph-indexes")
LIGHTRAG_VERSION = "1.5.8"
GRAPH_STORE = {
    "kv_storage": "PGKVStorage",
    "config_storage": "PGKVStorage",
    "vector_storage": "PGVectorStorage",
    "graph_storage": "PGTableGraphStorage",
    "doc_status_storage": "PGDocStatusStorage",
}
GRAPH_QUERY = {
    "mode": "mix",
    "top_k": CANDIDATE_LIMIT,
    "chunk_top_k": CANDIDATE_LIMIT,
    "max_entity_tokens": 6000,
    "max_relation_tokens": 8000,
    "max_total_tokens": 30000,
    "enable_rerank": False,
}
GRAPH_OPTIONS = {
    "chunk_token_size": CHUNK_TOKENS,
    "chunk_overlap_token_size": OVERLAP_TOKENS,
    "cosine_better_than_threshold": 0.2,
    "entity_extract_max_gleaning": 0,
    "entity_extract_max_records": 32,
    "entity_extract_max_entities": 16,
    "entity_extraction_use_json": True,
    "addon_params": {"language": "English"},
    "force_llm_summary_on_merge": 8,
    "summary_max_tokens": 1200,
    "summary_length_recommended": 600,
    "summary_context_size": 12000,
    "kg_chunk_pick_method": "VECTOR",
    "related_chunk_number": 5,
    "max_source_ids_per_entity": 200,
    "max_source_ids_per_relation": 200,
    "source_ids_limit_method": "KEEP",
    "keyword_extraction_json_mode": "json_object",
    "enable_llm_cache": False,
    "enable_llm_cache_for_entity_extract": False,
    "enable_content_headings": False,
    "embedding_batch_num": 1,
    "embedding_func_max_async": 1,
    "llm_model_max_async": 1,
    "max_parallel_insert": 1,
    "vlm_process_enable": False,
    "pipeline_require_strict_storage_reads": True,
}
GRAPH_CONFIG = {
    "lightrag_version": LIGHTRAG_VERSION,
    "stores": GRAPH_STORE,
    "retrieval": GRAPH_QUERY,
    "options": GRAPH_OPTIONS,
    "model": GRAPH_MODEL_CONFIG,
    "chunking": "lightrag-fixed-token-cl100k-v1",
    "postgres_vector_index_type": "exact",
    "build_timeout_seconds": 600,
    "query_timeout_seconds": 120,
}
# Pinned SDK build defaults that affect persisted provenance, chunk splitting
# or ingestion order/admission. Keep the historical Stage 6 declaration intact.
GRAPH_BUILD_PINS = {
    "max_file_paths": 75,
    "file_path_more_placeholder": "truncated",
    "embedding_chunk_overlap_token_size": 100,
    "pipeline_scheduling_page_size": 500,
    "max_pending_documents": 0,
    "queue_size_insert": 4,
}
GRAPH_LOCK = stable_digest("rag_lab_graph_workspace")
PROCESS_GRAPH_LOCK = Lock()
# Scoped to the immutable retrieval inputs in the locked PostgreSQL storage layout.
GRAPH_TABLES = (
    "lightrag_doc_chunks",
    "lightrag_doc_full",
    "lightrag_doc_status",
    "lightrag_entity_chunks",
    "lightrag_full_entities",
    "lightrag_full_relations",
    "lightrag_graph_edges",
    "lightrag_graph_nodes",
    "lightrag_relation_chunks",
    "lightrag_vdb_chunks_text_embedding_3_small_1536d",
    "lightrag_vdb_entity_text_embedding_3_small_1536d",
    "lightrag_vdb_relation_text_embedding_3_small_1536d",
)


class GraphError(ValueError):
    """A graph failure safe to include in CLI output."""


@dataclass(frozen=True)
class GraphBuildDeadline:
    """One approved build's runtime limits, outside the index identity."""

    active_until: float
    session_seconds: int
    teardown_seconds: int
    manifest_sha256: str
    index_fingerprint: str
    chunk_spans_sha256: str
    approval_sha256: str
    graph_instance: str | None = None
    expected_documents: int = 64
    expected_chunks: int = 100

    def require_active(self, until=None):
        """Reject work that would continue beyond the active graph build deadline."""
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
        if asyncio.get_running_loop().time() >= (
            self.active_until if until is None else until
        ):
            raise TimeoutError("Approved GraphRAG build deadline reached")


def graph_query_options(top_k=CANDIDATE_LIMIT, chunk_top_k=CANDIDATE_LIMIT):
    """Describe the fixed graph query mode and the two supplied retrieval depths."""
    return {
        **GRAPH_QUERY,
        "top_k": top_k,
        "chunk_top_k": chunk_top_k,
        "disable_user_prompt_prefix": True,
    }


def graph_build_config(layout, *, profile=LEGACY_PROFILE):
    """Describe graph storage, chunking and model settings used for index identity."""
    fixed = {
        "chunk_token_size": layout.size,
        "chunk_overlap_token_size": layout.overlap,
        "split_by_character": None,
        "split_by_character_only": False,
    }
    return {
        "version": "graph-build-v2",
        "lightrag_version": LIGHTRAG_VERSION,
        "stores": GRAPH_STORE,
        "options": {
            **GRAPH_OPTIONS,
            **GRAPH_BUILD_PINS,
            "chunk_token_size": layout.size,
            "chunk_overlap_token_size": layout.overlap,
            "addon_params": {
                "language": "English",
                "entity_type_prompt_file": "",
                "chunker": {"chunk_token_size": layout.size, "fixed_token": fixed},
            },
        },
        "model": graph_model_config(profile, build=True),
        "chunking": GRAPH_CONFIG["chunking"],
        "postgres_vector_index_type": GRAPH_CONFIG["postgres_vector_index_type"],
    }


def graph_index(corpus, *, profile=LEGACY_PROFILE):
    """Derive the logical GraphRAG index identity from corpus and build settings."""
    original = original_index(corpus)
    if corpus.corpus_id is not None and corpus.source_fingerprint is not None:
        return replace(
            original,
            corpus_fingerprint=corpus.source_fingerprint,
            fingerprint=stable_digest(
                [
                    corpus.source_fingerprint,
                    original.embedding_model,
                    original.dimensions,
                    graph_build_config(corpus.graph_layout, profile=profile),
                ]
            ),
        )
    return replace(
        original,
        fingerprint=stable_digest([original.fingerprint, "graph", GRAPH_CONFIG]),
    )


def graph_instance_binding(graph_instance):
    """Pass a physical instance keyword only when a bound instance is supplied."""
    if graph_instance is None:
        return {}
    if not re.fullmatch(r"[0-9a-f]{64}", graph_instance):
        raise GraphError("Invalid GraphRAG physical instance identity")
    return {"graph_instance": graph_instance}


def _storage_key(index, graph_instance):
    """Choose the logical index fingerprint or the approved physical instance as the storage key."""
    if not graph_instance_binding(graph_instance):
        return index.fingerprint
    return stable_digest(["graph-instance-v1", index.fingerprint, graph_instance])


def _workspace(index, graph_instance):
    """Derive the LightRAG workspace name from the selected storage key."""
    return f"rag_lab_graph_{_storage_key(index, graph_instance)}"


def _graph_directory(index, graph_instance):
    """Locate the local LightRAG working directory for an index or physical instance."""
    directory = GRAPH_DIRECTORY / _storage_key(index, graph_instance)
    return local_path(directory) if graph_instance is not None else directory


def graph_workload(corpus, *, profile=LEGACY_PROFILE):
    """Describe the local GraphRAG build inputs and source-span workload without dispatch."""
    index = graph_index(corpus, profile=profile)
    return {
        "method": "graph",
        "corpus_fingerprint": index.corpus_fingerprint,
        "index_fingerprint": index.fingerprint,
        "documents": len(corpus.sources),
        "original_passages": len(corpus.passages),
        "estimated_requests": None,
        "request_estimate_basis": "Graph embedding work depends on extracted entities and relations",
        "graph": GRAPH_CONFIG
        if corpus.corpus_id is None
        else graph_build_config(corpus.graph_layout, profile=profile),
    }


class _GraphErrors(logging.Handler):
    """Collect narrowly scoped LightRAG error metadata for the current run."""

    def __init__(self):
        """Initialize a logging handler with empty diagnostic storage."""
        super().__init__(logging.ERROR)
        self.count = 0

    def emit(self, record):
        """Count one native error without retaining the log record or message."""
        self.count += 1


def _check_graph_environment():
    # The SDK uses the explicitly pinned F strategy below. Reject legacy and
    # alternate strategy environment settings before LightRAG can consume them.
    """Reject environment overrides that could change the approved GraphRAG settings."""
    conflicts = sorted(
        key
        for key in os.environ
        if key.startswith(
            ("CHUNK_", "SPLIT_BY_", "POSTGRES_HNSW_", "POSTGRES_IVFFLAT_")
        )
        or key
        in {
            "ENTITY_TYPES",
            "ENTITY_TYPE_PROMPT_FILE",
            "SUMMARY_LANGUAGE",
            "EMBEDDING_TOKEN_LIMIT",
            "MIN_RERANK_SCORE",
            "LIGHTRAG_CONFIG_STORAGE",
            "USER_PROMPT_PREFIX",
            "USER_PROMPT_PREFIX_FILE",
            "MAX_EXTRACT_INPUT_TOKENS",
            *(key.upper() for key in GRAPH_BUILD_PINS),
        }
    )
    if conflicts:
        raise GraphError(
            "Unsupported LightRAG environment settings: " + ", ".join(conflicts)
        )
    if Path("config.ini").exists():
        raise GraphError("LightRAG's ambient config.ini is unsupported in this lab")


@contextmanager
def _graph_environment():
    """Apply and restore the isolated graph environment around one session."""
    _check_graph_environment()
    settings = {
        "PYTHON_DOTENV_DISABLED": "1",
        "POSTGRES_HOST": DB_HOST,
        "POSTGRES_PORT": str(DB_PORT),
        "POSTGRES_USER": DB_USER,
        "POSTGRES_DATABASE": DB_NAME,
        "POSTGRES_PASSWORD": database_password(),
        "POSTGRES_WORKSPACE": "",
        "POSTGRES_SSL_MODE": "disable",
        "POSTGRES_MAX_CONNECTIONS": "4",
        "POSTGRES_CONNECTION_RETRIES": "1",
        "POSTGRES_POOL_CLOSE_TIMEOUT": "5",
        "POSTGRES_VECTOR_INDEX_TYPE": "",
        "POSTGRES_STATEMENT_CACHE_SIZE": "100",
        "POSTGRES_SERVER_SETTINGS": "search_path=public&statement_timeout=30000&lock_timeout=5000",
    }
    if not PROCESS_GRAPH_LOCK.acquire(blocking=False):
        raise GraphError("Another LightRAG session is active in this process")
    previous = {key: os.environ.get(key) for key in settings}
    logger = logging.getLogger("lightrag")
    handlers, propagate = logger.handlers, logger.propagate
    errors = _GraphErrors()
    os.environ.update(settings)
    try:
        if version("lightrag-hku") != LIGHTRAG_VERSION:
            raise GraphError("LightRAG differs from the locked package version")
        # These checks precede LightRAG's import-time storage dependency checks.
        version("asyncpg")
        version("pgvector")
        # First import configures the upstream logger, so replace its handlers after import.
        import lightrag  # noqa: F401

        logger.handlers, logger.propagate = [errors], False
        yield errors
    finally:
        logger.handlers, logger.propagate = handlers, propagate
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        PROCESS_GRAPH_LOCK.release()


class _GraphCalls:
    """Serialize metered LightRAG callbacks and remember the first callback failure."""

    def __init__(self, provider):
        """Bind the shared provider and initialize callback phase and failure state."""
        self.provider = provider
        self.phase = "startup"
        self.failure = None
        self.lock = asyncio.Lock()

    def check(self):
        """Raise the first latched budget failure before allowing more graph activity."""
        if self.failure is not None:
            raise self.failure

    async def run(self, call, /, *args, **kwargs):
        """Run a provider callback and latch provider or sanitized callback failures."""
        async with self.lock:
            self.check()
            try:
                return await call(*args, **kwargs)
            except (BudgetExceeded, ProviderError) as error:
                self.failure = error
                raise
            except Exception as error:  # noqa: BLE001 - upstream catches callback failures
                self.failure = GraphError(
                    f"Graph provider callback failed ({type(error).__name__})"
                )
                raise self.failure from None


def _create_rag(
    index,
    directory,
    tokenizer,
    callbacks,
    *,
    layout=DEFAULT_CHUNKS,
    graph_instance=None,
):
    """Create LightRAG with approved PostgreSQL storage, tokenization and metered callbacks.

    Bind the original chunk layout and optional physical instance. Route each
    embedding or graph-generation callback through the shared provider and forbid
    LightRAG from assigning its own unmetered model.
    """
    import numpy as np
    from lightrag import LightRAG
    from lightrag.parser.routing import resolve_chunk_options
    from lightrag.utils import EmbeddingFunc, Tokenizer

    profile = getattr(callbacks.provider, "model_profile", LEGACY_PROFILE)

    async def embed(texts):
        """Tokenize LightRAG text and return the metered embedding vectors for this phase."""
        operation = f"graph_{callbacks.phase}_embedding"
        vectors = [
            await callbacks.run(
                callbacks.provider.embed,
                tokenizer.encode_ordinary(text),
                operation=operation,
            )
            for text in texts
        ]
        return np.asarray(vectors, dtype=np.float32).reshape(
            len(texts), index.dimensions
        )

    def llm(role):
        """Build a metered completion callback for an approved graph model role."""

        async def complete(
            prompt,
            system_prompt=None,
            history_messages=None,
            response_format=None,
            **options,
        ):
            """Route one native graph prompt with its history and context to the approved provider role."""
            if set(options) - {"hashing_kv"}:
                callbacks.failure = GraphError(
                    "LightRAG requested unsupported model options"
                )
                callbacks.check()
            operation = role
            metadata = {}
            if profile == EXPANDED_PROFILE:
                if role == "extract" and callbacks.phase == "build":
                    # LightRAG 1.5.8 uses its extract callback for both JSON
                    # extraction and plain-text entity/relation summaries.
                    operation = "summary" if response_format is None else "extract"
                elif role != "keyword" or callbacks.phase != "query":
                    callbacks.failure = GraphError(
                        "LightRAG requested a model outside its approved phase"
                    )
                    callbacks.check()
                metadata["phase"] = callbacks.phase
            return await callbacks.run(
                callbacks.provider.graph_completion,
                operation,
                prompt,
                system_prompt,
                history_messages or [],
                response_format,
                **metadata,
            )

        return complete

    async def forbidden(*args, **kwargs):
        """Fail immediately if LightRAG attempts to use an unapproved model operation."""
        callbacks.failure = GraphError(
            "LightRAG requested native answer generation or multimodal processing"
        )
        callbacks.check()

    roles = {
        role: {
            "func": function,
            "max_async": 1,
            "timeout": 2 * int(ATTEMPT_TIMEOUT) + 5,
        }
        for role, function in {
            "extract": llm("extract"),
            "keyword": llm("keyword"),
            "query": forbidden,
            "vlm": forbidden,
        }.items()
    }
    build = graph_build_config(layout, profile=profile)
    options = build["options"]
    rag = LightRAG(
        working_dir=str(directory),
        workspace=_workspace(index, graph_instance),
        tokenizer=Tokenizer(tokenizer.name, tokenizer),
        embedding_func=EmbeddingFunc(
            index.dimensions,
            embed,
            MAX_EMBEDDING_INPUT,
            model_name=index.embedding_model,
        ),
        default_embedding_timeout=int(ATTEMPT_TIMEOUT) + 5,
        default_llm_timeout=2 * int(ATTEMPT_TIMEOUT) + 5,
        llm_model_func=forbidden,
        llm_model_name=build["model"]["model"],
        user_prompt_prefix="",
        role_llm_configs=roles,
        **GRAPH_STORE,
        **options,
    )
    expected_addons = options["addon_params"]
    if (
        resolve_chunk_options(rag.addon_params)
        != resolve_chunk_options(expected_addons)
        or rag.addon_params["entity_type_prompt_file"] != ""
        or rag.addon_params["language"] != "English"
        or rag.user_prompt_prefix != ""
        or any(
            getattr(rag, key) != value
            for key, value in options.items()
            if key != "addon_params"
        )
    ):
        raise GraphError(
            "Effective LightRAG build settings differ from the approved settings"
        )
    return rag


@asynccontextmanager
async def _graph_session(
    index,
    directory,
    tokenizer,
    provider,
    phase,
    record,
    *,
    layout=DEFAULT_CHUNKS,
    build_deadline=None,
    graph_instance=None,
):
    """Open a scoped LightRAG session and record its lifecycle while guaranteeing cleanup.

    Use the supplied graph phase, index and optional build deadline to admit work.
    Verify the shared callback state and retain lifecycle accounting through failure,
    including finalization.
    """
    callbacks = _GraphCalls(provider)
    expanded = getattr(provider, "model_profile", LEGACY_PROFILE) == EXPANDED_PROFILE
    loop = asyncio.get_running_loop()
    if build_deadline is not None:
        if phase != "build":
            raise GraphError("An approved build deadline cannot scope a GraphRAG query")
        until = min(
            build_deadline.active_until, loop.time() + build_deadline.session_seconds
        )
        provider.meter.active_deadline = until
        build_deadline.require_active(until)

    @contextmanager
    def timed(phase_name):
        """Record elapsed time for a named LightRAG lifecycle segment, including failures."""
        started = perf_counter()
        try:
            yield
        finally:
            if expanded:
                record(
                    "graph_phase",
                    phase=phase_name,
                    elapsed_seconds=perf_counter() - started,
                )

    try:
        with _graph_environment() as errors:
            rag = None
            failed = False
            try:
                timeout = (
                    asyncio.timeout(GRAPH_CONFIG[f"{phase}_timeout_seconds"])
                    if build_deadline is None
                    else asyncio.timeout_at(until)
                )
                async with timeout:
                    with timed("startup"):
                        rag = _create_rag(
                            index,
                            directory,
                            tokenizer,
                            callbacks,
                            **({"layout": layout} if layout != DEFAULT_CHUNKS else {}),
                            **graph_instance_binding(graph_instance),
                        )
                        await rag.initialize_storages()
                    callbacks.check()
                    callbacks.phase = phase
                    with timed(phase):
                        yield rag
                    callbacks.check()
                    if build_deadline is not None:
                        # An upstream callback can consume cancellation without propagating it.
                        build_deadline.require_active(until)
            except (Exception, asyncio.CancelledError):
                failed = True
                if build_deadline is not None:
                    provider.meter.stopped = True
                callbacks.check()
                callbacks.failure = GraphError(
                    "Graph model work stopped after an incomplete operation"
                )
                raise
            finally:
                callbacks.phase = "finalize"
                try:
                    if rag is not None:
                        with timed("finalize"):
                            if build_deadline is None:
                                await rag.finalize_storages()
                            else:
                                cleanup_until = (
                                    build_deadline.active_until
                                    + build_deadline.teardown_seconds
                                )
                                if failed:
                                    cleanup_until = min(
                                        cleanup_until,
                                        loop.time() + build_deadline.teardown_seconds,
                                    )
                                async with asyncio.timeout_at(cleanup_until):
                                    await rag.finalize_storages()
                except (Exception, asyncio.CancelledError) as error:
                    if build_deadline is None:
                        raise
                    provider.meter.stopped = True
                    record("graph_teardown_failed", error_type=type(error).__name__)
                    if not failed:
                        raise
                finally:
                    record("graph_runtime", error_logs=errors.count)
            callbacks.check()
            if build_deadline is not None:
                build_deadline.require_active()
            if errors.count:
                raise GraphError("LightRAG logged a runtime or teardown error")
    except (GraphError, ProviderError, BudgetExceeded, TimeoutError):
        raise
    except Exception as error:  # noqa: BLE001 - sanitize errors at the library boundary
        raise GraphError(f"LightRAG {phase} failed ({type(error).__name__})") from None


def _marker(index, graph_instance=None):
    """Build the readiness marker record for an index and optional physical instance."""
    return {
        "index_fingerprint": index.fingerprint,
        "corpus_fingerprint": index.corpus_fingerprint,
        **graph_instance_binding(graph_instance),
    }


def _ready(directory, index, graph_instance=None):
    """Check whether the local readiness marker equals the selected index identity."""
    marker = directory / "ready.json"
    return marker.is_file() and json.loads(
        marker.read_text(encoding="utf-8")
    ) == _marker(index, graph_instance)


def require_graph_index(index, *, graph_instance=None):
    """Reject retrieval without a matching ready marker for the selected graph instance."""
    directory = _graph_directory(index, graph_instance)
    if not _ready(directory, index, graph_instance):
        raise GraphError("The exact GraphRAG index is missing, stale or incomplete")
    return directory


def graph_build_inventory(directory, index, *, graph_instance=None):
    """Verify and load the completed receipt from a graph working directory."""
    path = local_path(directory / "provenance.json")
    if not path.is_file() or path.stat().st_mode & 0o777 != 0o600:
        raise GraphError("Expected a private GraphRAG build inventory")
    snapshot = json.loads(path.read_bytes())
    if not isinstance(snapshot, dict) or snapshot.get("index") != _marker(
        index, graph_instance
    ):
        raise GraphError("GraphRAG build inventory has a different index identity")
    if graph_instance is not None and snapshot.get("workspace") != _workspace(
        index, graph_instance
    ):
        raise GraphError("GraphRAG build inventory has a different workspace")
    return snapshot


def _require_approved_graph_spans(snapshot, build_deadline):
    """Reject graph storage whose original-span inventory differs from the approved build."""
    spans_sha256 = stable_digest(sorted(snapshot["chunk_locations"].values()))
    if spans_sha256 != build_deadline.chunk_spans_sha256:
        raise GraphError("Stored GraphRAG chunk spans differ from the approved layout")


async def read_graph_storage(connection, corpus, index, *, graph_instance=None):
    """Read and verify the graph storage inventory against the original corpus."""
    workspace = _workspace(index, graph_instance)
    docs = await connection.fetch(
        "SELECT id, file_path, status, chunks_list FROM lightrag_doc_status WHERE workspace=$1",
        workspace,
    )
    chunks = await connection.fetch(
        """SELECT id AS chunk_id, full_doc_id, file_path, content
           FROM lightrag_doc_chunks WHERE workspace=$1 ORDER BY id""",
        workspace,
    )
    locations = graph_locations(corpus, docs, chunks)
    digests = {}
    for table in GRAPH_TABLES:
        rows = await connection.fetch(
            f"""SELECT to_jsonb(item)::text AS content
                FROM public.{table} AS item WHERE workspace=$1""",
            workspace,
        )
        if not rows:
            raise GraphError(f"GraphRAG storage is missing rows in {table}")
        digests[table] = stable_digest(sorted(row["content"] for row in rows))
    return {
        "index": _marker(index, graph_instance),
        "workspace": workspace,
        "chunk_locations": {
            key: list(corpus.span_key(passage)) for key, passage in locations.items()
        },
        "table_row_digests": digests,
    }


def _write_marker(path, value):
    """Create a new private graph marker and refuse to overwrite an existing file."""
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        json.dump(value, output)
        output.write("\n")


async def _document_statuses(rag, corpus, record):
    """Verify native ingestion status for each supplied original and record the result."""
    statuses = await rag.aget_docs_by_ids(
        [source.document_id for source in corpus.sources]
    )
    found = []
    complete = True
    for source in corpus.sources:
        status = statuses.get(source.document_id, {})
        chunks = status.get("chunks_list", [])
        found.append(
            {
                "document_id": source.document_id,
                "status": status.get("status", "missing"),
                "chunks": len(chunks) if isinstance(chunks, list) else 0,
            }
        )
        if (
            status.get("status") != "processed"
            or status.get("file_path") != source.filename
            or not isinstance(chunks, list)
            or not chunks
        ):
            complete = False
    record("graph_documents", documents=found)
    if not complete:
        raise GraphError("LightRAG did not process every approved source")
    return statuses


async def _require_empty_workspace(connection, index, *, graph_instance=None):
    """Reject a new build if the dedicated graph workspace already contains storage rows."""
    workspace = _workspace(index, graph_instance)
    async with connection.transaction(isolation="repeatable_read", readonly=True):
        for table in GRAPH_TABLES:
            if await connection.fetchval(
                "SELECT to_regclass($1) IS NOT NULL", f"public.{table}"
            ) and await connection.fetchval(
                f"SELECT EXISTS (SELECT 1 FROM public.{table} WHERE workspace=$1)",
                workspace,
            ):
                raise GraphError("The approved GraphRAG workspace is not empty")


def publish_staged_graph(
    index, build_deadline, outcome, *, check_stop=None, record_publication=None
):
    """Publish only after the metered attempt and local trace have closed successfully."""
    if (
        outcome["status"] != "staged"
        or outcome["index_fingerprint"] != index.fingerprint
        or index.fingerprint != build_deadline.index_fingerprint
        or outcome.get("graph_instance") != build_deadline.graph_instance
        or (build_deadline.graph_instance is not None and record_publication is None)
    ):
        raise GraphError("Expected a successfully staged GraphRAG index")

    def require_publication():
        """Recheck the staged build's publication deadline before each readiness operation."""
        if check_stop is not None:
            check_stop()
        build_deadline.require_active()

    require_publication()
    graph_instance = build_deadline.graph_instance
    directory = _graph_directory(index, graph_instance)
    _require_approved_graph_spans(
        graph_build_inventory(directory, index, graph_instance=graph_instance),
        build_deadline,
    )
    pending = directory / ".ready.pending"
    ready = directory / "ready.json"
    _write_marker(pending, _marker(index, graph_instance))
    require_publication()
    if record_publication is not None:
        record_publication()
        require_publication()
    os.link(pending, ready)
    try:
        require_publication()
    except BaseException:
        ready.unlink()
        raise
    return {**outcome, "status": "built"}


async def build_graph(
    connection, corpus, index, tokenizer, meter, record, *, build_deadline=None
):
    """Build or reuse one logical GraphRAG index under the supplied budget and build authority.

    Verify the expected layout and original inventory. Preserve incomplete build
    artifacts and publish readiness only after native ingestion and storage checks
    succeed. A supervised build can require separate readiness publication.
    """
    _check_graph_environment()
    if index != graph_index(
        corpus, profile=getattr(meter, "model_profile", LEGACY_PROFILE)
    ):
        raise GraphError("Graph build settings do not match the index identity")
    if build_deadline is not None:
        if (
            corpus.manifest_sha256 != build_deadline.manifest_sha256
            or index.fingerprint != build_deadline.index_fingerprint
            or meter.model_profile != EXPANDED_PROFILE
            or len(corpus.sources) != build_deadline.expected_documents
        ):
            raise GraphError("Graph build identity differs from the approved deadline")
        build_deadline.require_active()
    # Workspaces share a backend catalog. Serialize its initialization across CLI processes.
    await claim_build(connection, replace(index, fingerprint=GRAPH_LOCK))
    await require_corpus(connection, corpus)
    graph_instance = (
        build_deadline.graph_instance if build_deadline is not None else None
    )
    instance = graph_instance_binding(graph_instance)
    directory = _graph_directory(index, graph_instance)
    if build_deadline is not None:
        if directory.exists():
            raise GraphError("The approved GraphRAG build directory already exists")
        await _require_empty_workspace(connection, index, **instance)
    if _ready(directory, index, graph_instance):
        if corpus.corpus_id is not None:
            async with connection.transaction(
                isolation="repeatable_read", readonly=True
            ):
                actual = await read_graph_storage(connection, corpus, index)
            if graph_build_inventory(directory, index) != actual:
                raise GraphError("GraphRAG storage differs from its build inventory")
        return {"status": "reused", "documents": len(corpus.sources)}
    if directory.exists():
        raise GraphError("An earlier GraphRAG build left partial storage")
    meter.require(1, 1)
    async with open_provider(meter) as provider:
        GRAPH_DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.mkdir(mode=0o700)
        async with _graph_session(
            index,
            directory,
            tokenizer,
            provider,
            "build",
            record,
            **instance,
            **(
                {"build_deadline": build_deadline} if build_deadline is not None else {}
            ),
            **(
                {"layout": corpus.graph_layout}
                if corpus.graph_layout != DEFAULT_CHUNKS
                else {}
            ),
        ) as rag:
            counts = await _insert_graph(rag, corpus, record)
    if corpus.corpus_id is not None:
        async with connection.transaction(isolation="repeatable_read", readonly=True):
            snapshot = await read_graph_storage(connection, corpus, index, **instance)
        _write_marker(directory / "provenance.json", snapshot)
        if build_deadline is not None:
            _require_approved_graph_spans(snapshot, build_deadline)
    if build_deadline is not None:
        build_deadline.require_active()
        meter.require(0, 0)
        if (
            counts["documents"] != build_deadline.expected_documents
            or counts["chunks"] != build_deadline.expected_chunks
        ):
            raise GraphError("The staged GraphRAG build has unexpected workload counts")
        record(
            "graph_index_staged",
            chunk_spans_sha256=build_deadline.chunk_spans_sha256,
            **instance,
            **counts,
        )
        return {"status": "staged", **instance, **counts}
    _write_marker(directory / "ready.json", _marker(index))
    record("graph_index_committed", **counts)
    return {"status": "built", **counts}


async def _insert_graph(rag, corpus, record):
    """Insert the original documents and verify the resulting native document statuses."""
    await rag.ainsert(
        [source.text for source in corpus.sources],
        ids=[source.document_id for source in corpus.sources],
        file_paths=[source.filename for source in corpus.sources],
    )
    statuses = await _document_statuses(rag, corpus, record)
    chunk_count = 0
    for source in corpus.sources:
        chunk_ids = statuses[source.document_id]["chunks_list"]
        chunks = await rag.text_chunks.get_by_ids(chunk_ids)
        rows = [
            {**row, "chunk_id": chunk_id}
            if isinstance(row, dict)
            and row.get("full_doc_id") == source.document_id
            and row.get("file_path") == source.filename
            else None
            for chunk_id, row in zip(chunk_ids, chunks, strict=True)
        ]
        hits = map_graph_chunks(rows, corpus, limit=len(rows))
        record(
            "graph_chunk_validation",
            document_id=source.document_id,
            statuses=[hit.status for hit in hits],
        )
        if any(hit.status != "mapped" for hit in hits):
            raise GraphError("A stored LightRAG chunk lacks unique original provenance")
        chunk_count += len(hits)
    entities = len(await rag.chunk_entity_relation_graph.get_all_nodes())
    relations = len(await rag.chunk_entity_relation_graph.get_all_edges())
    if not entities or not relations:
        raise GraphError("LightRAG build produced no usable entity-relation graph")
    return {
        "documents": len(corpus.sources),
        "chunks": chunk_count,
        "entities": entities,
        "relations": relations,
    }


async def retrieve_graph(
    connection,
    corpus,
    index,
    question,
    tokenizer,
    provider,
    record,
    *,
    top_k=CANDIDATE_LIMIT,
    chunk_top_k=CANDIDATE_LIMIT,
    graph_instance=None,
):
    """Query the ready native graph and map ranked chunks back to verified originals.

    Meter LightRAG operations through the provided session and record provenance
    losses. Only successfully resolved original spans become returned hits.
    """
    _check_graph_environment()
    if index != graph_index(
        corpus, profile=getattr(provider, "model_profile", LEGACY_PROFILE)
    ):
        raise GraphError("Graph query build settings do not match the index identity")
    instance = graph_instance_binding(graph_instance)
    directory = require_graph_index(index, **instance)
    inventory = (
        graph_build_inventory(directory, index, **instance)
        if corpus.corpus_id is not None
        else None
    )
    await claim_build(connection, replace(index, fingerprint=GRAPH_LOCK))
    await require_corpus(connection, corpus)
    async with _graph_session(
        index,
        directory,
        tokenizer,
        provider,
        "query",
        record,
        **instance,
        **(
            {"layout": corpus.graph_layout}
            if corpus.graph_layout != DEFAULT_CHUNKS
            else {}
        ),
    ) as rag:
        from lightrag import QueryParam

        await _document_statuses(rag, corpus, record)
        result = await rag.aquery_data(
            question, param=QueryParam(**graph_query_options(top_k, chunk_top_k))
        )
    if not isinstance(result, dict):
        raise GraphError("LightRAG returned an invalid retrieval result")
    data, metadata = result.get("data"), result.get("metadata")
    if (
        result.get("status") == "failure"
        and isinstance(metadata, dict)
        and metadata.get("failure_reason") == "no_results"
    ):
        record(
            "graph_retrieval",
            status="no_results",
            returned_chunks=0,
            query_fingerprint=stable_digest(question),
        )
        return []
    if (
        result.get("status") != "success"
        or not isinstance(data, dict)
        or any(
            not isinstance(data.get(key), list)
            for key in ("chunks", "entities", "relationships", "references")
        )
    ):
        raise GraphError("LightRAG returned an invalid retrieval result")
    chunks = data["chunks"]
    if inventory is None:
        hits = map_graph_chunks(chunks, corpus, limit=chunk_top_k)
    else:
        hits = map_graph_chunks(chunks, corpus, limit=len(chunks))
        verify_graph_hits(corpus, hits, inventory["chunk_locations"])
        hits = hits[:chunk_top_k]
    record(
        "graph_retrieval",
        status="success",
        query_fingerprint=stable_digest(question),
        returned_chunks=len(data["chunks"]),
        entities=len(data.get("entities", [])),
        relations=len(data.get("relationships", [])),
        references=len(data.get("references", [])),
        chunk_mapping=[
            {"rank": hit.rank, "chunk_id": hit.chunk_id, "status": hit.status}
            for hit in hits
        ],
    )
    if hits and not any(hit.status == "mapped" for hit in hits):
        raise GraphError(
            "LightRAG returned no chunks with verifiable original provenance"
        )
    return [hit for hit in hits if hit.status == "mapped"]
