"""Check the standalone aggregate results shipped with the lab."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("vector", "hybrid", "contextual", "graph", "agentic")
SIZES = ("small", "large")
BUDGETS = ("baseline", "alt_a", "alt_b")
OUTCOMES = (
    "grounded_success",
    "correct_abstention",
    "false_abstention",
    "all_delivered_groups",
)


def verify(data):
    """Check the structure and identities of the published aggregate counts."""
    held_out = data["held_out_evaluation"]
    dev = data["exploratory_reader_budget_trial"]
    replay = data["retrospective_evidence_replay"]
    assert held_out["positions"] == len(METHODS) * len(SIZES) * sum(
        held_out["questions"].values()
    )
    assert dev["ranking_positions"] == len(METHODS) * len(SIZES) * sum(
        dev["questions"].values()
    )
    assert dev["reader_positions"] == dev["ranking_positions"] * len(BUDGETS)
    for method in METHODS:
        row = held_out["methods"][method]
        for key in OUTCOMES:
            assert row["pooled"][key] == [
                sum(row["by_size"][size][key][i] for size in SIZES) for i in range(2)
            ]
    assert replay["baseline_replayed_positions"] == held_out["positions"]
    assert replay["complete_evidence"]["5/3000"]["all"] == sum(
        row["pooled"]["all_delivered_groups"][0] for row in held_out["methods"].values()
    )
    for budget, row in dev["pooled"].items():
        cells = [
            dev["by_size_method_budget"][size][method][budget]
            for size in SIZES
            for method in METHODS
        ]
        for key in OUTCOMES:
            assert row[key] == [sum(cell[key][i] for cell in cells) for i in range(2)]
        assert row["invalid"] == sum(cell["invalid"] for cell in cells)
    for budget, check in dev["decision_checks_vs_baseline"].items():
        wins, ties, losses = check["wins_ties_losses"]
        assert wins + ties + losses == dev["pooled"][budget]["grounded_success"][1]
        assert (
            wins - losses
            == check["grounded_net"]
            == dev["pooled"][budget]["grounded_success"][0]
            - dev["pooled"]["baseline"]["grounded_success"][0]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify",))
    parser.parse_args()
    verify(json.loads((HERE / "publication-aggregates.json").read_bytes()))
    print(
        "Verified held-out, retrospective replay and development aggregate identities."
    )
