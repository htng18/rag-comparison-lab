"""Check compatibility at the publication refactor's shared boundaries."""

from hashlib import sha256

import pytest

from rag_lab import diagnostics
from rag_lab.documents import Passage, stable_digest
from rag_lab.evaluation import Case
from rag_lab.evidence import evidence_record, select_evidence
from rag_lab.provider import (
    ASSESSMENT_CONFIG,
    ASSESSMENT_TEXT_FORMAT,
    CLOSED_BOOK_CONFIG,
    ENRICHMENT_CONFIG,
    EXPANDED_PROFILE,
    LEGACY_PROFILE,
    READER_CONFIG,
    enrichment_model_config,
    operation_limits,
    reader_model_config,
)
from rag_lab.run_spec import InventoryReceipt, RunSpec
from rag_lab.settings import QuerySettings


def test_schema_and_assessment_wire_match_the_pre_refactor_digests():
    """Model documentation must preserve nested schemas and the assessor prompt identity."""
    for value, digest in (
        (
            ASSESSMENT_TEXT_FORMAT,
            "30727d061cb08ebf8e555cd4fa6675bc28207274f1560179d87593f04f56f73c",
        ),
        (
            ASSESSMENT_CONFIG,
            "0d479b4c59ae6163cf5c1698470fe593f484d4bef75ab791f1113bb22278cb70",
        ),
        (
            RunSpec.model_json_schema(),
            "d40afee6838d0e2b3d3f2007f6efbc6c4d9354caafd3a6c0c7b4a7c824894cf1",
        ),
        (
            InventoryReceipt.model_json_schema(),
            "aca62d8d05f123ee38fd52b5b9e1df744b26d0ba1d09a3b1d1a35408abbc6fca",
        ),
        (
            QuerySettings.model_json_schema(),
            "7e801e3a78e7c20ac4b150db682be188356af7ea00a16c8d71f51c85f055d970",
        ),
        (
            Case.model_json_schema(),
            "d46488ef12e350c990f15bf5a0a18eaa8e7c7427e1cc2386567c3ce0a94b1b50",
        ),
    ):
        assert stable_digest(value) == digest


def test_evidence_metadata_preserves_delivery_order_and_the_diagnostic_import(
    tokenizer,
):
    """Shared metadata describes actual delivery, with no original passage text."""
    source_digest = sha256(b"ab").hexdigest()
    ranked = [
        Passage("second", "source", source_digest, 1, 2, "b", None, ()),
        Passage("first", "source", source_digest, 0, 1, "a", None, ()),
    ]
    packed = select_evidence(ranked, tokenizer)
    assert diagnostics.evidence_record is evidence_record
    assert evidence_record(packed) == {
        "delivered_passage_ids": ["second", "first"],
        "evidence_tokens": len(packed.payload.encode()),
        "evidence_fingerprint": stable_digest(packed.payload),
    }
    empty = select_evidence([], tokenizer)
    assert evidence_record(empty) == {
        "delivered_passage_ids": [],
        "evidence_tokens": 2,
        "evidence_fingerprint": stable_digest("[]"),
    }


@pytest.mark.parametrize(
    ("config", "select"),
    [
        (READER_CONFIG, reader_model_config),
        (
            CLOSED_BOOK_CONFIG,
            lambda profile: reader_model_config(profile, closed_book=True),
        ),
        (ENRICHMENT_CONFIG, enrichment_model_config),
    ],
)
def test_model_selection_preserves_legacy_alias_and_expanded_copy(config, select):
    """Profile helper preserves legacy object identity and changes only the new model."""
    assert select(LEGACY_PROFILE) is config
    assert select("unknown") is config
    expanded = select(EXPANDED_PROFILE)
    assert expanded is not config
    assert expanded["model"] != config["model"]
    assert {**expanded, "model": config["model"]} == config


def test_graph_build_caps_preserve_order_and_operation_boundaries():
    """Every native build operation keeps the supplied allowance in the legacy order."""
    assert list(operation_limits("build", "graph", 17).items()) == [
        ("graph_startup_embedding", 17),
        ("graph_build_embedding", 17),
        ("graph_finalize_embedding", 17),
        ("count_graph_extract_input", 17),
        ("graph_extract", 17),
        ("count_graph_summary_input", 17),
        ("graph_summary", 17),
    ]
