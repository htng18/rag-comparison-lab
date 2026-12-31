"""Render comparison tables, captured answers and portable SVG figures."""

import argparse
import json
from html import escape
from pathlib import Path

from benchmark.run import DATA, METHODS, ROOT, SIZES, read_json
from publication_data import verify

NAMES = dict(
    zip(
        METHODS,
        ("Vector", "Hybrid", "Contextual", "GraphRAG", "Agentic Hybrid"),
        strict=True,
    )
)
COLORS = ("#2456a6", "#087469", "#a65c13")
BUDGETS = ("baseline", "alt_a", "alt_b")


def table(title, headings, rows):
    """Write one GitHub Markdown table."""
    lines = [
        *([f"## {title}", ""] if title else []),
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def pair(values):
    """Format a count and its denominator, preserving a zero denominator."""
    return "/".join(map(str, values))


def svg_panel(x, y, width, height, rows, scale, heading, series):
    """Draw a shared-scale set of grouped bars and direct value labels."""
    x_bar = x + 155
    usable = width - 242
    spacing = (height - 75) / len(rows)
    bar = min(15, (spacing - 6) / len(series))
    svg = [
        f'<text x="{x}" y="{y + 18}" font-size="16" font-weight="700">{escape(heading)}</text>'
    ]
    for index, (label, values) in enumerate(rows):
        top = y + 35 + spacing * index
        svg.append(f'<text x="{x}" y="{top + 12:.1f}">{escape(label)}</text>')
        for arm, (value, display) in enumerate(values):
            yy = top + arm * bar
            scaled = 0 if value is None else value / scale * usable
            if scaled:
                svg.append(
                    f'<rect x="{x_bar}" y="{yy:.1f}" width="{scaled:.2f}" height="{bar - 2:.1f}" fill="{COLORS[arm]}"/>'
                )
            svg.append(
                f'<text x="{x_bar + scaled + 5:.1f}" y="{yy + 11:.1f}" font-size="11">{escape(display)}</text>'
            )
    for arm, label in enumerate(series):
        legend_x = x + 158 * arm
        svg.append(
            f'<rect x="{legend_x}" y="{y + height - 17}" width="10" height="10" fill="{COLORS[arm]}"/>'
        )
        svg.append(
            f'<text x="{legend_x + 15}" y="{y + height - 8}" font-size="11">{escape(label)}</text>'
        )
    return svg


def interval_panel(x, heading, rows):
    """Render reviewed paired differences and their descriptive intervals."""
    center, step = x + 310, 2.9
    elements = [
        f'<text x="{x}" y="93" font-size="16" font-weight="700">{escape(heading)}</text>',
        f'<line x1="{center}" x2="{center}" y1="110" y2="345" stroke="#8794a6" stroke-dasharray="4 4"/>',
    ]
    for index, (name, value, bounds) in enumerate(rows):
        y = 128 + 46 * index
        elements.extend(
            [
                f'<text x="{x}" y="{y + 4}">{escape(name)}</text>',
                f'<line x1="{center + bounds[0] * step:.2f}" x2="{center + bounds[1] * step:.2f}" y1="{y}" y2="{y}" stroke="#2456a6" stroke-width="2"/>',
                f'<circle cx="{center + value * step:.2f}" cy="{y}" r="4" fill="#2456a6"/>',
                f'<text x="{x + 413}" y="{y + 4}" font-size="11">{value:+.1f} pp</text>',
            ]
        )
    return elements


def figure(path, title, subtitle, elements, *, width=1000, height=385):
    """Write an accessible static chart with no external resources."""
    header = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title caption">'
    body = [
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="caption">{escape(subtitle)}</desc>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" font-size="12" fill="#17273e">',
        f'<text x="22" y="32" font-size="23" font-weight="700">{escape(title)}</text>',
        f'<text x="22" y="55" font-size="12" fill="#465873">{escape(subtitle)}</text>',
        *elements,
        "</g>",
        "</svg>",
    ]
    path.write_text("\n".join([header, *body]) + "\n", encoding="utf-8")


def as_ratio(values):
    """Represent a count pair as both a bar length and a printed fraction."""
    return (values[0] / values[1] if values[1] else None), pair(values)


def numeric(value, places=3):
    """Format an optional resource estimate."""
    return "unavailable" if value is None else f"{float(value):.{places}f}"


def render_published(data, supplemental, output):
    """Rebuild the published comparisons from the public aggregate views."""
    verify(data)
    held = data["held_out_evaluation"]
    methods = held["methods"]
    replay = data["retrospective_evidence_replay"]["complete_evidence"]
    development = data["exploratory_reader_budget_trial"]
    table_text = [
        "# Published comparison tables",
        table(
            "Held-out answers and evidence by method",
            [
                "Method",
                "Small grounded",
                "Large grounded",
                "Pooled grounded",
                "Correct abstention",
                "Complete ranking",
                "Complete delivered",
            ],
            [
                [
                    NAMES[method],
                    *[
                        pair(row["by_size"][size]["grounded_success"])
                        for size in ("small", "large")
                    ],
                    *[
                        pair(row["pooled"][key])
                        for key in (
                            "grounded_success",
                            "correct_abstention",
                            "all_candidate_groups",
                            "all_delivered_groups",
                        )
                    ],
                ]
                for method, row in methods.items()
            ],
        ),
        table(
            "Held-out retrieval and reliability",
            [
                "Method",
                "Recall@5",
                "Precision@5",
                "Fully correct",
                "Complete components",
                "False abstention",
                "Citation precision",
                "Citation completeness",
            ],
            [
                [
                    NAMES[method],
                    f"{row['retrieval_at5']['mean_evidence_group_recall']:.1%}",
                    "–".join(
                        f"{bound:.1%}"
                        for bound in row["retrieval_at5"][
                            "mean_passage_precision_bounds"
                        ]
                    ),
                    *[
                        pair(row["answerable_quality"][key])
                        for key in ("fully_correct", "complete_components")
                    ],
                    pair(row["pooled"]["false_abstention"]),
                    *[
                        pair(row["answerable_citations"][key])
                        for key in ("citation_precision", "citation_completeness")
                    ],
                ]
                for method, row in methods.items()
            ],
        ),
        table(
            "Paired grounded contrasts",
            supplemental["paired_counts"][0],
            supplemental["paired_counts"][1:],
        ),
        table(
            "Retrospective evidence coverage",
            supplemental["replay_context_tokens"][0],
            supplemental["replay_context_tokens"][1:],
        ),
        table(
            "Exploratory development reader-budget trial",
            [
                "Passages / tokens",
                "Grounded",
                "Complete evidence",
                "Correct abstention",
                "False abstention",
                "Invalid",
                "Reader p95 s",
                "Citation precision",
                "Citation completeness",
                "Unsupported negatives",
            ],
            [
                [
                    development["budgets"][budget],
                    *[
                        pair(row[key])
                        for key in (
                            "grounded_success",
                            "all_delivered_groups",
                            "correct_abstention",
                            "false_abstention",
                        )
                    ],
                    row["invalid"],
                    numeric(row["reader_p95_seconds"]),
                    *[
                        pair(row["answerable_citations"][key])
                        for key in ("citation_precision", "citation_completeness")
                    ],
                    row["unsupported_negative_positions"],
                ]
                for budget, row in development["pooled"].items()
            ],
        ),
        table(
            "Held-out query resource use",
            [
                "Method",
                "Requests",
                "Inference tokens",
                "Observed USD",
                "Ordinary-input USD",
                "Observed USD per grounded",
                "Ordinary-input USD per grounded",
                "End-to-end median s",
                "End-to-end p95 s",
            ],
            [
                [
                    NAMES[method],
                    query["requests"],
                    query["inference_tokens"],
                    query["observed_usage_usd"],
                    query["ordinary_input_usd"],
                    *query["usd_per_grounded"].values(),
                    *[numeric(value) for value in query["native_end_to_end_seconds"]],
                ]
                for method, row in methods.items()
                for query in [row["query"]]
            ],
        ),
        table(
            "Held-out operation timing",
            supplemental["query_timing"][0],
            supplemental["query_timing"][1:],
        ),
        table(
            "Successful index builds",
            supplemental["index_builds"][0],
            supplemental["index_builds"][1:],
        ),
    ]
    (output / "tables.md").write_text("\n\n".join(table_text) + "\n")
    by_size = [
        (
            NAMES[method],
            [
                (
                    row["by_size"][size]["grounded_success"][0],
                    pair(row["by_size"][size]["grounded_success"]),
                )
                for size in ("small", "large")
            ],
        )
        for method, row in methods.items()
    ]
    contrasts = [
        (
            label[0],
            row["grounded_difference_pp"],
            row["descriptive_95_percent_interval_pp"],
        )
        for label, row in zip(
            supplemental["paired_counts"][1:], held["paired"].values(), strict=True
        )
    ]
    figure(
        output / "held-out.svg",
        "Grounded answers on the held-out set",
        "Question-cluster intervals are descriptive. No Holm-adjusted contrast met the 0.05 threshold.",
        svg_panel(22, 75, 490, 277, by_size, 18, "Grounded answers", ("Small", "Large"))
        + interval_panel(515, "Paired differences with 95% intervals", contrasts),
    )
    totals = {
        key: sum(row["pooled"][key][0] for row in methods.values())
        for key in ("all_candidate_groups", "all_delivered_groups", "grounded_success")
    }
    missed = [
        (label, [(count, str(count))])
        for label, count in (
            (
                "Full-ranking miss",
                replay["5/3000"]["all"]
                + sum(
                    row["pooled"]["grounded_success"][1]
                    - row["pooled"]["all_delivered_groups"][0]
                    for row in methods.values()
                )
                - totals["all_candidate_groups"],
            ),
            (
                "Lost during packing",
                totals["all_candidate_groups"] - totals["all_delivered_groups"],
            ),
            (
                "After full delivery",
                totals["all_delivered_groups"] - totals["grounded_success"],
            ),
        )
    ]
    figure(
        output / "evidence-failures.svg",
        "Where grounded answers failed",
        "38 missed held-out grounded answers.",
        svg_panel(
            22, 75, 730, 212, missed, 20, "Missed grounded answers", ("Held-out",)
        ),
        width=776,
        height=305,
    )
    panels = []
    for col, (heading, outcome) in enumerate(
        (
            ("Retrospective complete evidence", None),
            ("Development grounded", "grounded_success"),
            ("Development correct abstention", "correct_abstention"),
        )
    ):
        rows = []
        for budget in BUDGETS:
            label = development["budgets"][budget]
            if outcome:
                pooled = development["pooled"][budget][outcome]
                graph = [
                    sum(
                        development["by_size_method_budget"][size]["graph"][budget][
                            outcome
                        ][ix]
                        for size in ("small", "large")
                    )
                    for ix in range(2)
                ]
            else:
                pooled, graph = (
                    [replay[label]["all"], 180],
                    [replay[label]["graph"], 36],
                )
            rows.append((label, [as_ratio(pooled), as_ratio(graph)]))
        panels.extend(
            svg_panel(
                22 + col * 383,
                75,
                365,
                240,
                rows,
                1,
                heading,
                ("All methods", "GraphRAG"),
            )
        )
    figure(
        output / "reader-budgets.svg",
        "Evidence budgets",
        "The retained-ranking replay measures coverage. The development comparison generated new answers.",
        panels,
        width=1170,
        height=335,
    )
    costs = [
        (
            NAMES[method],
            [
                (float(query[key]), query[key])
                for key in ("observed_usage_usd", "ordinary_input_usd")
            ],
        )
        for method, row in methods.items()
        for query in [row["query"]]
    ]
    latency = [
        (
            NAMES[method],
            [
                (value, numeric(value))
                for value in row["query"]["native_end_to_end_seconds"]
            ],
        )
        for method, row in methods.items()
    ]
    builds = [
        (label, [(float(value), value) for value in row[4:6]])
        for label, row in zip(
            ("Shared original", "Contextual", "GraphRAG"),
            supplemental["index_builds"][1:4],
            strict=True,
        )
    ]
    figure(
        output / "resource-tradeoffs.svg",
        "Resource trade-offs",
        "Historical modeled USD and native end-to-end timing, shown on separate linear scales.",
        svg_panel(
            22,
            75,
            460,
            270,
            costs,
            0.17,
            "Query USD / 48 attempts",
            ("Observed", "Ordinary input"),
        )
        + svg_panel(489, 75, 460, 270, latency, 5, "Query seconds", ("Median", "p95"))
        + svg_panel(
            956,
            75,
            460,
            270,
            builds,
            0.4,
            "Index construction USD",
            ("Observed", "Ordinary input"),
        ),
        width=1438,
        height=365,
    )


def plain_text(text):
    """Keep model output and source text inside one Markdown table cell."""
    text = " ".join(text.split())
    for char in "\\|`*_[]~":
        text = text.replace(char, "\\" + char)
    return escape(text, quote=False)


def render_answers(positions, output):
    """Group responses by question and show each cited passage once per question."""
    cases = {}
    for row in positions:
        cases.setdefault(row["case"], []).append(row)
    sections = [
        "# Orchard Relay answers",
        (
            "Compare the responses with each reference and the numbered passages below "
            "each table. Citation numbers identify sources. Support has not been judged."
        ),
    ]
    for case, entries in cases.items():
        first = entries[0]
        sections.append(f"## {case} · {plain_text(first['question'])}")
        sections.append(f"**Reference** {plain_text(first['reference_answer'])}")
        passages = {}
        rows = []
        for entry in sorted(
            entries, key=lambda r: (SIZES.index(r["size"]), METHODS.index(r["method"]))
        ):
            sources = []
            for span in entry["citations"]:
                key = span["document_id"], span["text"].strip()
                sources.append(str(passages.setdefault(key, len(passages) + 1)))
            rows.append(
                [
                    entry["position"],
                    entry["size"].capitalize(),
                    NAMES[entry["method"]],
                    "Abstained" if entry["abstained"] else entry["status"].capitalize(),
                    plain_text(entry["answer"] or "—"),
                    ", ".join(sources) or "—",
                ]
            )
        sections.append(
            table(
                None,
                ["Position", "Size", "Method", "Status", "Answer", "Sources"],
                rows,
            )
        )
        for (name, text), number in passages.items():
            sections.append(
                f"**{number} · {plain_text(name)}**\n\n> {plain_text(text)}"
            )
    (output / "answers.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def render_live(data, output):
    """Render observations and include quality scores only for reviewed reports."""
    title = (
        "Orchard Relay benchmark"
        if data["schedule_complete"]
        else "Orchard Relay benchmark (partial)"
    )
    unreviewed = data.get("review_status") == "unreviewed"
    intro = ""
    if unreviewed:
        render_answers(data["positions"], output)
        overall = data["all"]
        outcomes = ", ".join(
            f"{count} {status}" for status, count in overall["dispositions"].items()
        )
        intro = (
            f"Of {overall['scheduled']} scheduled positions, {outcomes}.\n\n"
            "Answer quality is unreviewed. [Compare answers and cited passages](answers.md). "
            "Full evidence counts prepared contexts containing every required evidence group "
            "among answerable questions with an observed ranking. The reader call can still fail.\n\n"
        )
    primary = "complete_delivered" if unreviewed else "grounded"
    primary_label = "Full evidence" if unreviewed else "Grounded"
    extra_columns = (
        {"False abstention": "false_abstention"}
        if unreviewed
        else {
            "Citation precision": "citation_precision_answerable",
            "Citation completeness": "citation_completeness_answerable",
        }
    )
    rows = []
    for size, group in data["by_size"].items():
        for method, value in group.items():
            rows.append(
                [
                    size.capitalize(),
                    NAMES[method],
                    pair(value[primary]),
                    pair(value["correct_abstention"]),
                    pair(value["answerable_rankings"]),
                    numeric(value["mean_recall_at_5"]),
                    *(pair(value[key]) for key in extra_columns.values()),
                    value["dispositions"].get("invalid", 0),
                    value["known_requests"],
                    value["known_reported_model_tokens"],
                    value["known_spend_usd"]
                    if value["spend_complete"]
                    else f"{value['known_spend_usd']} (known only)",
                    numeric(value["latency_seconds"]["end_to_end"]["median"]),
                ]
            )
    (output / "tables.md").write_text(
        f"# {title}\n\n"
        + intro
        + table(
            "Outcomes and query resources by corpus size",
            [
                "Size",
                "Method",
                primary_label,
                "Correct abstention",
                "Rankings",
                "Recall@5",
                *extra_columns,
                "Invalid",
                "Requests",
                "Reported tokens",
                "Modeled USD",
                "Median s",
            ],
            rows,
        )
        + "\n"
    )
    quality = [
        (
            NAMES[method],
            [as_ratio(value[key]) for key in (primary, "correct_abstention")],
        )
        for method, value in data["by_method"].items()
    ]
    resources = [
        (
            NAMES[method],
            [
                (
                    value["latency_seconds"]["end_to_end"][key],
                    numeric(value["latency_seconds"]["end_to_end"][key]),
                )
                for key in ("median", "p95")
            ],
        )
        for method, value in data["by_method"].items()
    ]
    scale = (
        max(
            (value or 0 for _, data_rows in resources for value, _ in data_rows),
            default=0,
        )
        or 1
    )
    figure(
        output / "public-comparison.svg",
        title,
        "Answer quality is unreviewed. Full evidence uses observed rankings. Abstentions use scheduled unanswerable questions."
        if unreviewed
        else "Counts use scheduled denominators. Latency uses available native traces.",
        svg_panel(
            22,
            75,
            465,
            270,
            quality,
            1,
            "Evidence and abstention" if unreviewed else "Quality",
            (primary_label, "Correct abstention"),
        )
        + svg_panel(
            505, 75, 465, 270, resources, scale, "End-to-end seconds", ("Median", "p95")
        ),
    )


def main(argv=None):
    """Run either renderer in a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("published", "live"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if (args.report is not None) != (args.mode == "live"):
            raise ValueError("A --report is required only for live rendering")
        report = read_json(args.report) if args.mode == "live" else None
        args.output.mkdir(parents=True, exist_ok=False)
        if args.mode == "published":
            render_published(
                read_json(ROOT / "publication-aggregates.json"),
                read_json(DATA / "published_table_inputs.json"),
                args.output,
            )
        else:
            render_live(report, args.output)
            if report.get("review_status") == "unreviewed":
                print(
                    f"Compare answers and cited passages in {args.output / 'answers.md'}."
                )
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(2, f"render: {error}\n")


if __name__ == "__main__":
    main()
