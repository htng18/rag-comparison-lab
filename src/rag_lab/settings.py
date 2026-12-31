"""The bounded settings supported by the lab's build and query paths."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _preserve_schema_without_class_docs(schema, model):
    """Keep published model descriptions out of previously description-free schemas."""
    if model.__module__ in {
        "rag_lab.evaluation",
        "rag_lab.provider",
        "rag_lab.run_spec",
        "rag_lab.settings",
    }:
        schema.pop("description", None)


class Settings(BaseModel):
    """Base for strict, immutable settings that reject unknown options."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        json_schema_extra=_preserve_schema_without_class_docs,
    )


class ChunkSettings(Settings):
    """Represent the allowed chunk size and overlap in tokens."""

    size: int = Field(default=500, ge=64, le=2048)
    overlap: int = Field(default=64, ge=0, lt=2048)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        """Reject an overlap that leaves no forward movement between chunks."""
        if self.overlap >= self.size:
            raise ValueError("Chunk overlap must be smaller than chunk size")
        return self


class QuerySettings(Settings):
    """Represent bounded per-method retrieval depths and shared evidence-packing limits."""

    dense_depth: int = Field(default=30, ge=1, le=100)
    lexical_depth: int = Field(default=30, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    graph_top_k: int = Field(default=30, ge=1, le=100)
    graph_chunk_top_k: int = Field(default=30, ge=1, le=100)
    round_depth: int = Field(default=30, ge=1, le=100)
    passage_limit: int = Field(default=5, ge=1, le=20)
    evidence_token_limit: int = Field(default=3000, ge=2, le=12000)

    def effective(self, method):
        """Return only the settings used by the method and reject explicit unused overrides."""
        method_fields = {
            "vector": {"dense_depth"},
            "hybrid": {"dense_depth", "lexical_depth", "rrf_k"},
            "contextual": {"dense_depth", "lexical_depth", "rrf_k"},
            "graph": {"graph_top_k", "graph_chunk_top_k"},
            "agentic": {"dense_depth", "lexical_depth", "rrf_k", "round_depth"},
        }
        allowed = method_fields.get(method, set())
        if allowed:
            allowed = allowed | {"passage_limit", "evidence_token_limit"}
        unused = self.model_fields_set - allowed
        if unused:
            raise ValueError(
                f"Unused settings for {method}: {', '.join(sorted(unused))}"
            )
        return self.model_dump(include=allowed)

    def packing(self):
        """Return the two keyword limits understood by the shared evidence packer."""
        return {
            "passage_limit": self.passage_limit,
            "token_limit": self.evidence_token_limit,
        }

    def hybrid(self):
        """Translate retrieval settings to the shared dense, lexical and fusion arguments."""
        return {
            "dense_depth": self.dense_depth,
            "lexical_depth": self.lexical_depth,
            "k": self.rrf_k,
        }


DEFAULT_CHUNKS = ChunkSettings()
DEFAULT_QUERY = QuerySettings()
