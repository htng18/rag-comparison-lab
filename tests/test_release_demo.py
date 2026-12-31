"""Check the published synthetic demonstration with no external services."""

import asyncio

from demo import METHODS, run_demo


def test_demo_uses_all_five_paths_with_original_citations_and_abstention():
    """Verify all five method paths cite originals on the positive case and abstain on the negative case."""
    output = asyncio.run(run_demo())
    assert output["provider_api_calls"] == 0
    assert [r["method"] for r in output["paths"]] == [
        method for method in METHODS for _ in range(2)
    ]
    for row in output["paths"]:
        if row["fixture"] == "two-source answer":
            assert not row["abstained"]
            assert row["answer"] == "Seven brass keys."
            assert set(row["citations"]) == {"gallery.md", "inventory.md"}
        else:
            assert row["abstained"] and row["answer"] == "" and row["citations"] == []
        expected = (
            0
            if row["method"] == "graph"
            else 2
            if row["method"] == "agentic" and row["abstained"]
            else 1
        )
        assert row["dense_rounds"] == expected
        assert row["fixture_assessments"] == int(row["method"] == "agentic")
