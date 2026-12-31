"""Review and score public benchmark traces without provider or database calls."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
from math import ceil
from pathlib import Path
from statistics import mean, median

from benchmark.run import (
    DATA,
    METHODS,
    SIZES,
    corpus_manifest,
    digest,
    read_json,
    trace_events,
    trace_matches,
    write_json,
)
from rag_lab.benchmark import covered_groups, precision_bounds, reconcile_build_prices
from rag_lab.documents import Passage, stable_digest
from rag_lab.evidence import assemble_evidence


class IncompleteReview(ValueError):
    """A worksheet still needs decisions from the reviewer."""


def load_sources(config, size):
    """Read and verify the released originals for the selected corpus."""
    path, manifest = corpus_manifest(config, size)
    return {
        row["document_id"]: {
            **row,
            "text": (path.parent / manifest["documents_root"] / row["filename"])
            .read_bytes()
            .decode(),
        }
        for row in manifest["documents"]
    }


def source_span(sources, identifier, start, end, passage_id="reference"):
    """Resolve a canonical original interval and reject invalid coordinates."""
    source = sources[identifier]
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(source["text"])
    ):
        raise ValueError("Invalid original source coordinates")
    return Passage(
        passage_id,
        identifier,
        source["sha256"],
        start,
        end,
        source["text"][start:end],
        None,
        (),
    )


def reference_groups(reference, sources):
    """Resolve annotated unique quotes to original groups and their alternatives."""

    def anchor(entry):
        document = entry["document_id"]
        original = sources[document]["text"]
        quote = entry["quote"]
        start = original.find(quote)
        if start < 0 or original.find(quote, start + 1) >= 0 or not quote:
            raise ValueError(f"Reference quote missing or ambiguous in {document}")
        return source_span(sources, document, start, start + len(quote))

    return {
        group: [
            [anchor(entry) for entry in alternative] for alternative in alternatives
        ]
        for group, alternatives in reference["evidence_groups"].items()
    }


def traces(path):
    """Load complete trace records, preserving reconciled work on watchdog failure."""
    return trace_events(path.read_bytes())


def source_evidence(events, sources):
    """Resolve and verify candidate and delivered original passages from a native trace."""
    selection = next(
        (row for row in events if row["event"] == "evidence_selected"), None
    )
    if selection is None:
        return None, [], []
    ranked = {}
    seen_spans = set()
    for row in selection["candidates"]:
        passage = source_span(
            sources, row["document_id"], row["start"], row["end"], row["passage_id"]
        )
        if (
            row["source_sha256"] != passage.source_sha256
            or row["filename"] != sources[row["document_id"]]["filename"]
        ):
            raise ValueError("Candidate source identity mismatch")
        if passage.passage_id in ranked:
            raise ValueError("Duplicate candidate ID")
        ranked[passage.passage_id] = passage
    delivered = [
        ranked[identifier] for identifier in selection["delivered_passage_ids"]
    ]
    if len(delivered) != len({passage.span for passage in delivered}):
        raise ValueError("Duplicate delivered original span")
    # This reproduces the production payload hash without a tokenizer or a model.
    evidence = assemble_evidence(tuple(delivered), _NoTokenCount())
    if stable_digest(evidence.payload) != selection["evidence_fingerprint"]:
        raise ValueError("Delivered evidence differs from the reader trace")
    unique = []
    for passage in ranked.values():
        if passage.span not in seen_spans:
            unique.append(passage)
            seen_spans.add(passage.span)
    return selection, unique, delivered


class _NoTokenCount:
    """Supply no tokens when only the serialized evidence digest is needed."""

    def encode_ordinary(self, _text):
        """Skip tokenisation during digest verification."""
        return ()


def observed_cost(events, status):
    """Price observed events using the lab ledger and flag any unresolved spend."""
    if not events:
        return {
            "requests": None if status != "unstarted" else 0,
            "reported_model_tokens": None if status != "unstarted" else 0,
            "price_complete": status == "unstarted",
            "known_spend_usd": "0",
            "ordinary_input_sensitivity_usd": "0",
        }
    amounts = reconcile_build_prices(events)
    summary = next(
        (event for event in events if event["event"] == "provider_summary"), {}
    )
    reported = 0
    for event in events:
        if event["event"] == "provider_result" and event.get("usage") is not None:
            usage = event["usage"]
            tokens = [usage.get(key) for key in ("input_tokens", "output_tokens")]
            if all(type(count) is int and count >= 0 for count in tokens):
                reported += sum(tokens)
    amounts["reported_model_tokens"] = reported
    amounts["price_complete"] &= (
        summary.get("requests") == amounts["requests"]
        and summary.get("usage_unknown") is False
        and summary.get("reported_model_tokens") == reported
    )
    return amounts


def load_run(root):
    """Load the frozen schedule and validate recorded evidence against the released originals."""
    plan = read_json(root / "plan.json")
    config = read_json(DATA / "config.json")
    if plan["config_sha256"] != digest(DATA / "config.json") or any(
        plan[key] != digest(DATA / name)
        for key, name in (
            ("questions_sha256", "questions.json"),
            ("references_sha256", "references.json"),
        )
    ):
        raise ValueError("Run plan no longer matches the released inputs")
    questions = read_json(DATA / "questions.json")
    refs = read_json(DATA / "references.json")
    sources = {size: load_sources(config, size) for size in plan["corpora"]}
    positions = []
    ids = set()
    combinations = set()
    for position in plan["positions"]:
        identifier = position["position"]
        case, size, method = (position[k] for k in ("case", "size", "method"))
        key = case, size, method
        if (
            identifier != f"{len(positions) + 1:03d}"
            or key in combinations
            or method not in METHODS
        ):
            raise ValueError("Invalid or duplicate position in run plan")
        ids.add(identifier)
        combinations.add(key)
        directory = root / identifier
        result_path = directory / "result.json"
        result = (
            read_json(result_path)
            if result_path.is_file()
            else {"status": "interrupted" if directory.exists() else "unstarted"}
        )
        if result["status"] not in {
            "unstarted",
            "interrupted",
            "failed",
            "invalid",
            "valid",
        }:
            raise ValueError("Unknown outcome disposition")
        trace = directory / "trace.jsonl"
        events = traces(trace) if trace.is_file() else []
        if events and not trace_matches(events[0], plan, position, questions[case]):
            raise ValueError(f"Trace identity mismatch at position {identifier}")
        selection, ranked, delivered = source_evidence(events, sources[size])
        answer = result.get("answer")
        if result["status"] == "valid":
            validated = next(
                (row for row in events if row["event"] == "answer_validated"), {}
            )
            citation_ids = [citation["passage_id"] for citation in answer["citations"]]
            if (
                validated.get("abstained") != answer["abstained"]
                or validated.get("answer_fingerprint")
                != stable_digest(answer["answer"])
                or validated.get("citation_ids") != citation_ids
                or not set(citation_ids) <= {span.passage_id for span in delivered}
                or events[-1].get("status") != "complete"
            ):
                raise ValueError(
                    f"Invalid trace-to-answer binding at position {identifier}"
                )
        elif answer is not None:
            raise ValueError("Only valid positions may include a scored answer")
        elif result["status"] == "invalid" and not any(
            row["event"] == "answer_rejected" for row in events
        ):
            raise ValueError("Invalid response is missing its rejection event")
        positions.append(
            {
                **position,
                "question": questions[case],
                "reference": refs[case],
                "groups": reference_groups(refs[case], sources[size]),
                "status": result["status"],
                "answer": answer,
                "ranked": ranked,
                "delivered": delivered,
                "selection": selection,
                "events": events,
                "capture_sha256": stable_digest(
                    [result, digest(trace) if trace.is_file() else None]
                ),
            }
        )
    if {path.name for path in root.iterdir() if path.is_dir()} - ids:
        raise ValueError("Unexpected position directory")
    return positions


def worksheet(positions, plan_sha):
    """Prepare a human judgment template with references and reconstructed originals."""
    return {
        "plan_sha256": plan_sha,
        "reviews": [
            {
                "position": row["position"],
                "capture_sha256": row["capture_sha256"],
                "question": row["question"],
                "reference": row["reference"],
                "status": row["status"],
                "answer": row["answer"],
                "top_five": [asdict(span) for span in row["ranked"][:5]],
                "delivered": [asdict(span) for span in row["delivered"]],
                "relevance": {
                    span.passage_id: "unjudged" for span in row["ranked"][:5]
                },
                "components": {
                    component: None for component in row["reference"]["components"]
                }
                if row["answer"] and not row["answer"]["abstained"]
                else {},
                "claims": [],
            }
            for row in positions
        ],
    }


def observations(position):
    """Measure trace and reference facts that need no semantic decisions."""
    status = position["status"]
    answer = position["answer"]
    groups = position["groups"]
    answerable = position["reference"]["answerable"]
    top = position["ranked"][:5]
    has_ranking = position["selection"] is not None
    events = position["events"]
    finished = next(
        (
            entry.get("elapsed_seconds")
            for entry in events
            if entry["event"] == "run_finished"
        ),
        None,
    )
    reader = next(
        (
            entry["elapsed_seconds"]
            for entry in events
            if entry["event"] == "provider_result"
            and entry["operation"] == "generate_answer"
        ),
        None,
    )
    return {
        **{key: position[key] for key in ("case", "method", "size", "status")},
        "answerable": answerable,
        "recall_at_5": len(covered_groups(groups, top)) / len(groups)
        if groups and has_ranking
        else None,
        "complete_ranking": len(covered_groups(groups, position["ranked"]))
        == len(groups)
        if groups and has_ranking
        else None,
        "complete_delivered": len(covered_groups(groups, position["delivered"]))
        == len(groups)
        if groups and has_ranking
        else None,
        "correct_abstention": bool(not answerable and answer and answer["abstained"]),
        "false_abstention": bool(answerable and answer and answer["abstained"]),
        "latency_seconds": {
            "end_to_end": finished,
            "retrieval_and_packing": position["selection"]["elapsed_seconds"]
            if has_ranking
            else None,
            "reader_generation": reader,
        },
        "usage": observed_cost(events, status),
    }


def answer_details(position):
    """Pair the captured answer with its reference and verified cited originals."""
    answer = position["answer"]
    delivered = {span.passage_id: span for span in position["delivered"]}
    return {
        "position": position["position"],
        "question": position["question"],
        "reference_answer": position["reference"]["reference_answer"],
        "answer": answer["answer"] if answer else None,
        "abstained": answer["abstained"] if answer else None,
        "citations": [
            asdict(delivered[item["passage_id"]])
            for item in (answer["citations"] if answer else [])
        ],
    }


def measure(position, review):
    """Score original-span coverage, semantic judgment and recorded query resources."""
    if review.get("capture_sha256") != position["capture_sha256"]:
        raise ValueError(
            f"Judgments refer to a different captured outcome at {position['position']}"
        )
    answer = position["answer"]
    substantive = bool(answer and not answer["abstained"])
    answerable = position["reference"]["answerable"]
    top = position["ranked"][:5]
    if set(review["relevance"]) != {span.passage_id for span in top}:
        raise ValueError(f"Relevance IDs differ at position {position['position']}")
    precision = precision_bounds([review["relevance"][span.passage_id] for span in top])
    claims = review["claims"]
    components = review["components"]
    citations = (
        {item["passage_id"] for item in answer["citations"]} if substantive else set()
    )
    expected = position["reference"]["components"] if substantive else {}
    if set(components) != set(expected) or any(
        type(value) is not bool for value in components.values()
    ):
        if not expected:
            raise ValueError(f"Leave components empty at {position['position']}.")
        raise IncompleteReview(
            f"Finish required-component judgments at {position['position']}. "
            f"Set each expected component ({', '.join(expected)}) "
            "to true or false and record the material claims."
        )
    if substantive and not claims:
        raise IncompleteReview(
            f"Add material claims at {position['position']}. Each claim needs "
            "text, correct and supporting_citations."
        )
    if not substantive and claims:
        raise ValueError(f"Leave claims empty at {position['position']}.")
    for claim in claims:
        supported = claim["supporting_citations"]
        if (
            not isinstance(claim["text"], str)
            or not claim["text"].strip()
            or type(claim["correct"]) is not bool
            or not isinstance(supported, list)
            or len(supported) != len(set(supported))
            or not set(supported) <= citations
        ):
            raise ValueError(
                f"Invalid claim/support judgment at {position['position']}"
            )
    correct = answerable and substantive and all(claim["correct"] for claim in claims)
    complete = answerable and substantive and all(components.values())
    supported_claims = sum(bool(claim["supporting_citations"]) for claim in claims)
    return {
        **observations(position),
        "precision_at_5": precision
        if answerable and position["selection"] is not None
        else None,
        "fully_correct": correct,
        "complete_components": complete,
        "grounded": correct and complete and supported_claims == len(claims),
        "claim_citation_pairs": [
            sum(len(claim["supporting_citations"]) for claim in claims),
            len(claims) * len(citations),
        ],
        "supported_claims": [supported_claims, len(claims)],
        "unsupported_claims": len(claims) - supported_claims,
    }


def aggregate(rows, *, reviewed=True):
    """Summarize scheduled quality denominators and available observations."""
    answerable = [row for row in rows if row["answerable"]]
    negatives = [row for row in rows if not row["answerable"]]
    retrieval = [row for row in answerable if row["recall_at_5"] is not None]
    latencies = {}
    for name in ("end_to_end", "retrieval_and_packing", "reader_generation"):
        values = sorted(
            row["latency_seconds"][name]
            for row in rows
            if row["latency_seconds"][name] is not None
        )
        latencies[name] = {
            "observed": len(values),
            "median": median(values) if values else None,
            "p95": values[ceil(0.95 * len(values)) - 1] if values else None,
        }
    attempted = [row for row in rows if row["status"] != "unstarted"]
    result = {
        "scheduled": len(rows),
        "dispositions": dict(Counter(row["status"] for row in rows)),
        "correct_abstention": [
            sum(row["correct_abstention"] for row in negatives),
            len(negatives),
        ],
        "false_abstention": [
            sum(row["false_abstention"] for row in answerable),
            len(answerable),
        ],
        "answerable_rankings": [len(retrieval), len(answerable)],
        "mean_recall_at_5": mean(row["recall_at_5"] for row in retrieval)
        if retrieval
        else None,
        **{
            key: [sum(row[key] for row in retrieval), len(retrieval)]
            for key in ("complete_ranking", "complete_delivered")
        },
        "known_requests": sum(row["usage"]["requests"] or 0 for row in attempted),
        "known_reported_model_tokens": sum(
            row["usage"]["reported_model_tokens"] or 0 for row in attempted
        ),
        "known_spend_usd": str(
            sum(Decimal(row["usage"]["known_spend_usd"]) for row in attempted)
        ),
        "spend_complete": all(row["usage"]["price_complete"] for row in attempted),
        "latency_seconds": latencies,
    }
    if not reviewed:
        return result

    success = sum(row["grounded"] for row in answerable)
    priced_answerable = all(row["usage"]["price_complete"] for row in answerable)
    answerable_spend = sum(
        (Decimal(row["usage"]["known_spend_usd"]) for row in answerable), Decimal(0)
    )
    return {
        **result,
        "grounded": [success, len(answerable)],
        **{
            key: [sum(row[key] for row in answerable), len(answerable)]
            for key in ("fully_correct", "complete_components")
        },
        "mean_precision_at_5_bounds": [
            mean(row["precision_at_5"][ix] for row in retrieval) for ix in range(2)
        ]
        if retrieval
        else None,
        "citation_precision_answerable": [
            sum(row["claim_citation_pairs"][ix] for row in answerable)
            for ix in range(2)
        ],
        "citation_completeness_answerable": [
            sum(row["supported_claims"][ix] for row in answerable) for ix in range(2)
        ],
        "unsupported_claims_answerable": sum(
            row["unsupported_claims"] for row in answerable
        ),
        "unsupported_claims_unanswerable": sum(
            row["unsupported_claims"] for row in negatives
        ),
        "usd_per_grounded": str(answerable_spend / success)
        if success and priced_answerable
        else None,
    }


def report(positions, judgments, plan_sha):
    """Reconcile one human worksheet with the full scheduled comparison."""
    if judgments["plan_sha256"] != plan_sha:
        raise ValueError("Judgments refer to a different run plan")
    by_id = {review["position"]: review for review in judgments["reviews"]}
    if len(by_id) != len(judgments["reviews"]) or by_id.keys() != {
        row["position"] for row in positions
    }:
        raise ValueError("Judgment positions must match the run schedule once each")
    scores = [measure(row, by_id[row["position"]]) for row in positions]
    return summarize(scores, plan_sha, reviewed=True)


def comparison(positions, plan_sha):
    """Build a comparison for readers without assigning answer quality scores."""
    scores = [{**observations(row), **answer_details(row)} for row in positions]
    return summarize(scores, plan_sha, reviewed=False)


def summarize(scores, plan_sha, *, reviewed):
    """Use the same scheduled groups for both kinds of report."""

    def group(rows):
        return aggregate(rows, reviewed=reviewed)

    return {
        "study": "Public Orchard Relay benchmark",
        "plan_sha256": plan_sha,
        "schedule_complete": all(
            row["status"] in {"valid", "invalid"} for row in scores
        ),
        "all": group(scores),
        "by_method": {
            method: group([row for row in scores if row["method"] == method])
            for method in METHODS
            if any(row["method"] == method for row in scores)
        },
        "by_size": {
            size: {
                method: group(
                    [
                        row
                        for row in scores
                        if (row["size"], row["method"]) == (size, method)
                    ]
                )
                for method in METHODS
                if any((row["size"], row["method"]) == (size, method) for row in scores)
            }
            for size in SIZES
            if any(row["size"] == size for row in scores)
        },
        **(
            {"paired_grounded": paired_grounded(scores)}
            if reviewed
            else {"review_status": "unreviewed"}
        ),
        "positions": scores,
    }


def paired_grounded(scores):
    """Count paired answerable wins, ties and losses on the same corpus and question."""
    contrasts = (
        ("hybrid", "vector"),
        ("contextual", "hybrid"),
        ("agentic", "hybrid"),
        ("graph", "vector"),
        ("graph", "hybrid"),
    )
    cases = {}
    for row in scores:
        if row["answerable"]:
            cases.setdefault((row["case"], row["size"]), {})[row["method"]] = row[
                "grounded"
            ]
    comparisons = {}
    for challenger, reference in contrasts:
        differences = Counter(
            int(values[challenger]) - int(values[reference])
            for values in cases.values()
            if challenger in values and reference in values
        )
        if differences:
            comparisons[f"{challenger}-{reference}"] = [
                differences[1],
                differences[0],
                differences[-1],
            ]
    return comparisons


def main(argv=None):
    """Export or check a worksheet, score results or summarize a native build trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("review", "Write a blank worksheet for manual review."),
        ("check", "Validate judgments without writing a report."),
        ("report", "Compare captured answers. Add --judgments for reviewed scores."),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("run", type=Path)
        if name != "check":
            command.add_argument("--output", required=True, type=Path)
        if name != "review":
            command.add_argument("--judgments", type=Path, required=name == "check")
    commands.add_parser("build-cost").add_argument("trace", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build-cost":
            events = traces(args.trace)
            if not events or events[0].get("command") != "build":
                raise ValueError("Expected a native build trace")
            print(
                json.dumps(
                    {
                        "method": events[0]["method"],
                        "index": events[0]["index"],
                        "elapsed_seconds": events[-1].get("elapsed_seconds")
                        if events[-1]["event"] == "run_finished"
                        else None,
                        **observed_cost(events, "failed"),
                    },
                    indent=2,
                )
            )
            return 0
        if args.command != "check" and args.output.exists():
            raise ValueError(f"{args.output} already exists. Choose a new output path.")
        plan_sha = digest(args.run / "plan.json")
        positions = load_run(args.run)
        if args.command == "review":
            output = worksheet(positions, plan_sha)
        elif args.judgments is None:
            output = comparison(positions, plan_sha)
        else:
            output = report(positions, read_json(args.judgments), plan_sha)
        if args.command == "check":
            print(f"Ready to score. Validated {len(positions)} positions.")
            return 0
        write_json(args.output, output)
        if args.command == "report" and args.judgments is None:
            print(f"Wrote {args.output}. Answer quality is unreviewed.")
        if args.command == "review":
            count = sum(
                bool(row["answer"] and not row["answer"]["abstained"])
                for row in positions
            )
            print(f"Created a blank worksheet at {args.output}.")
            if count:
                print(
                    f"Review {count} substantive answer{'s' if count != 1 else ''} "
                    "and complete components and claims for optional quality scores. "
                    "See doc/REPRODUCIBILITY_GUIDE.md for an example."
                )
        return 0
    except IncompleteReview as error:
        parser.exit(
            1 if args.command == "check" else 2,
            f"Review pending. Edit {args.judgments}. {error} "
            "For a comparison without review, run report without --judgments.\n",
        )
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"benchmark scoring: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
