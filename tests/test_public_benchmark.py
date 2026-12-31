"""Exercise public benchmark scheduling, capture, scoring and rendering without external I/O."""

import json
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from benchmark import render, run, score
from rag_lab.documents import stable_digest
from rag_lab.evidence import assemble_evidence


def selections(**changes):
    """Supply the launcher defaults and test-specific selectors."""
    return SimpleNamespace(
        **{
            "size": None,
            "case": None,
            "method": None,
            "passages": None,
            "evidence_tokens": None,
            **changes,
        }
    )


def test_plan_reads_only_sources_and_questions(monkeypatch):
    original = run.read_json

    def deny_references(path):
        assert path.name != "references.json"
        return original(path)

    monkeypatch.setattr(run, "read_json", deny_references)
    planned = run.make_plan(selections())
    assert len(planned["positions"]) == 60
    assert planned["query_envelope"] == {
        "requests": 372,
        "tokens": 732000,
        "seconds": 9000,
        "modeled_usd": "1.3380",
    }
    assert {row["documents"] for row in planned["corpora"].values()} == {5, 9}
    keys = {(row["case"], row["size"], row["method"]) for row in planned["positions"]}
    assert len(keys) == 60
    with pytest.raises(ValueError, match="Public benchmark limits"):
        run.make_plan(selections(passages=0))


def test_reference_quotes_resolve_in_both_corpora():
    config = run.read_json(run.DATA / "config.json")
    references = run.read_json(run.DATA / "references.json")
    small = score.load_sources(config, "small")
    large = score.load_sources(config, "large")
    assert small.items() <= large.items()
    for sources in (small, large):
        groups = [
            score.reference_groups(reference, sources)
            for reference in references.values()
        ]
        assert [len(group) for group in groups] == [1, 1, 2, 1, 0, 0]


def test_launcher_requires_approval_and_keeps_unstarted_slots(tmp_path, monkeypatch):
    plan = run.make_plan(selections(size="small", case="P03"))
    args = SimpleNamespace(
        output=Path("results/approved"),
        allow_api=False,
        max_requests=31,
        max_tokens=61000,
        max_modeled_usd=Decimal("0.1115"),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="requires --allow-api"):
        run.execute(args, plan)
    assert not args.output.exists()
    args.allow_api = True
    args.max_requests -= 1
    with pytest.raises(ValueError, match="do not cover"):
        run.execute(args, plan)
    assert not args.output.exists()
    args.max_requests += 1
    monkeypatch.setattr(run, "capture", lambda *_: {"status": "failed"})
    assert run.execute(args, plan) == 1
    assert len(run.read_json(args.output / "plan.json")["positions"]) == 5
    assert (args.output / "001" / "result.json").is_file()
    assert not (args.output / "002").exists()


def fixture_trace(plan, position, source, question, *, valid):
    """Build a native-shaped trace and response for deterministic scoring checks."""
    case = plan["corpora"][position["size"]]
    passage = score.source_span(
        source,
        "spring-register",
        0,
        len(source["spring-register"]["text"]),
        "p-receiving",
    )
    location = {**asdict(passage), "filename": "spring-register.txt", "rank": 1}
    del location["text"]
    original_payload = assemble_evidence((passage,), score._NoTokenCount())
    answer_text = "Alder received 42 trays in spring."
    begin = {
        "event": "run_started",
        "command": "ask",
        "method": position["method"],
        "manifest_sha256": case["sha256"],
        "model_profile": plan["profile"],
        "question_fingerprint": stable_digest(question),
        "max_requests": position["limits"]["requests"],
        "max_model_tokens": position["limits"]["tokens"],
        "query_settings": plan["evidence"],
        "active_deadline_seconds": position["limits"]["seconds"],
        "answer_contract_version": 2,
        "rate_schedule": "standard-short-2026-12-29",
    }
    selected = {
        "event": "evidence_selected",
        "candidates": [location],
        "delivered_passage_ids": [passage.passage_id],
        "evidence_tokens": 80,
        "evidence_fingerprint": stable_digest(original_payload.payload),
        "elapsed_seconds": 0.1,
    }
    validated = {
        "event": "answer_validated",
        "abstained": False,
        "citation_ids": [passage.passage_id],
        "answer_fingerprint": stable_digest(answer_text),
    }
    trace = [
        begin,
        selected,
        validated if valid else {"event": "answer_rejected"},
        {
            "event": "provider_summary",
            "requests": 0,
            "reported_model_tokens": 0,
            "usage_unknown": False,
        },
        {
            "event": "run_finished",
            "status": "complete" if valid else "incomplete",
            "elapsed_seconds": 0.25,
        },
    ]
    answer = {
        "status": "answered",
        "answer": answer_text,
        "abstained": False,
        "citations": [location],
    }
    return trace, answer


def test_paid_boundary_sends_only_the_question_and_parses_native_trace(
    tmp_path, monkeypatch
):
    plan = run.make_plan(selections(size="small", case="P01", method="vector"))
    position = plan["positions"][0]
    sources = score.load_sources(run.read_json(run.DATA / "config.json"), "small")
    question = run.read_json(run.DATA / "questions.json")["P01"]
    trace, answer = fixture_trace(plan, position, sources, question, valid=True)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    trace_path = "results/" + "a" * 32 + ".jsonl"

    def fake_cli(command, *, stdout, cwd, **_kwargs):
        assert cwd == tmp_path
        assert command[2:5] == ["-m", "rag_lab.cli", "ask"]
        assert question in command
        assert "--allow-api" in command
        assert "references.json" not in " ".join(command)
        (tmp_path / trace_path).write_text(
            "".join(json.dumps(event) + "\n" for event in trace)
        )
        stdout.write(json.dumps({**answer, "run_file": trace_path}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run.subprocess, "run", fake_cli)
    slot = tmp_path / "001"
    slot.mkdir()
    assert run.capture(slot, plan, position, question)["status"] == "valid"
    assert (slot / "trace.jsonl").read_bytes() == (tmp_path / trace_path).read_bytes()


def capture_first_answer(tmp_path, method=None):
    """Save one valid answer and leave any later positions unstarted."""
    plan = run.make_plan(selections(size="small", case="P01", method=method))
    run.write_json(tmp_path / "plan.json", plan)
    source = score.load_sources(run.read_json(run.DATA / "config.json"), "small")
    question = run.read_json(run.DATA / "questions.json")["P01"]
    trace, answer = fixture_trace(
        plan, plan["positions"][0], source, question, valid=True
    )
    slot = tmp_path / "001"
    slot.mkdir()
    (slot / "trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in trace)
    )
    run.write_json(slot / "result.json", {"status": "valid", "answer": answer})
    return question, answer


def test_review_check_and_report_cli(tmp_path, capsys):
    _, answer = capture_first_answer(tmp_path, method="vector")
    path = tmp_path / "judgments.json"
    output = tmp_path / "report.json"
    review = ["review", str(tmp_path), "--output", str(path)]
    args = [str(tmp_path), "--judgments", str(path)]
    assert score.main(review) == 0
    assert "blank worksheet" in capsys.readouterr().out
    judgments = run.read_json(path)
    row = judgments["reviews"][0]

    def assert_pending(expected):
        with pytest.raises(SystemExit) as pending:
            score.main(["check", *args])
        assert pending.value.code == 1
        message = capsys.readouterr().err
        assert "Review pending" in message and "001" in message and expected in message
        assert run.read_json(path) == judgments
        assert not output.exists()

    assert_pending("receiving")
    row["components"]["receiving"] = True
    run.write_json(path, judgments)
    assert_pending("supporting_citations")
    row["claims"] = [
        {
            "text": answer["answer"],
            "correct": True,
            "supporting_citations": ["p-receiving"],
        }
    ]
    run.write_json(path, judgments)
    with pytest.raises(SystemExit):
        score.main(review)
    assert run.read_json(path) == judgments
    assert score.main(["check", *args]) == 0
    assert "Ready to score" in capsys.readouterr().out
    assert not output.exists()
    assert score.main(["report", *args, "--output", str(output)]) == 0
    assert run.read_json(output)["all"]["grounded"] == [1, 1]


def test_missing_report_leaves_chart_path_available(tmp_path):
    charts = tmp_path / "charts"
    report = tmp_path / "report.json"
    with pytest.raises(SystemExit) as missing:
        render.main(["live", "--report", str(report), "--output", str(charts)])
    assert missing.value.code == 2
    assert not charts.exists()


def test_report_without_judgments_compares_answers_and_evidence(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    question, answer = capture_first_answer(root)
    worksheet = root / "judgments.json"
    assert score.main(["review", str(root), "--output", str(worksheet)]) == 0
    original = worksheet.read_bytes()
    report = root / "report.json"
    assert score.main(["report", str(root), "--output", str(report)]) == 0
    assert worksheet.read_bytes() == original
    data = run.read_json(report)
    assert data["review_status"] == "unreviewed"
    assert not data["schedule_complete"]
    assert data["all"]["dispositions"] == {"valid": 1, "unstarted": 4}
    assert data["all"]["answerable_rankings"] == [1, 5]
    assert data["all"]["complete_delivered"] == [1, 1]
    assert "paired_grounded" not in data
    for row in [
        data["all"],
        data["by_method"]["vector"],
        data["by_size"]["small"]["vector"],
    ]:
        assert "grounded" not in row
        assert "citation_precision_answerable" not in row
        assert "usd_per_grounded" not in row
    assert "fully_correct" not in data["positions"][0]
    charts = tmp_path / "charts"
    render.main(["live", "--report", str(report), "--output", str(charts)])
    text = (charts / "answers.md").read_text()
    assert question in text and answer["answer"] in text
    assert "spring-register" in text and "The Alder station received 42" in text
    assert text.count("Unstarted") == 4
    table = (charts / "tables.md").read_text()
    assert "partial" in table and "answers.md" in table
    assert "Full evidence" in table and "Grounded" not in table
    svg = ElementTree.parse(charts / "public-comparison.svg")
    assert "unreviewed" in "".join(svg.getroot().itertext())
    with pytest.raises(SystemExit):
        score.main(
            [
                "report",
                str(root),
                "--judgments",
                str(worksheet),
                "--output",
                str(root / "reviewed.json"),
            ]
        )
    assert not (root / "reviewed.json").exists()


def test_answer_text_stays_in_a_single_markdown_cell():
    text = render.plain_text("a | b\n<script>![img](example)")
    assert "\n" not in text and "<script>" not in text
    assert r"a \| b" in text and r"!\[img\]" in text


def test_partial_run_keeps_invalid_and_missing_denominators(tmp_path):
    plan = run.make_plan(selections(size="small", case="P01"))
    run.write_json(tmp_path / "plan.json", plan)
    source = score.load_sources(run.read_json(run.DATA / "config.json"), "small")
    question = run.read_json(run.DATA / "questions.json")["P01"]
    for position, valid in zip(plan["positions"][:2], (True, False), strict=True):
        slot = tmp_path / position["position"]
        slot.mkdir()
        trace, answer = fixture_trace(plan, position, source, question, valid=valid)
        (slot / "trace.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in trace)
        )
        run.write_json(
            slot / "result.json",
            {"status": "valid", "answer": answer} if valid else {"status": "invalid"},
        )
    (tmp_path / "003").mkdir()
    positions = score.load_run(tmp_path)
    plan_sha = run.digest(tmp_path / "plan.json")
    judgments = score.worksheet(positions, plan_sha)
    with pytest.raises(ValueError, match="Finish required-component"):
        score.report(positions, judgments, plan_sha)
    reviews = judgments["reviews"]
    reviews[0]["components"] = {"receiving": True}
    reviews[0]["claims"] = [
        {
            "text": "Alder received 42 trays in spring",
            "correct": True,
            "supporting_citations": ["p-receiving"],
        }
    ]
    reviews[0]["relevance"] = {"p-receiving": "relevant"}
    report = score.report(positions, judgments, plan_sha)
    assert report["all"]["grounded"] == [1, 5]
    assert report["all"]["answerable_rankings"] == [2, 5]
    assert report["all"]["mean_precision_at_5_bounds"] == [0.1, 0.2]
    assert report["all"]["dispositions"] == {
        "valid": 1,
        "invalid": 1,
        "interrupted": 1,
        "unstarted": 2,
    }
    assert report["all"]["usd_per_grounded"] is None
    assert report["by_method"]["vector"]["usd_per_grounded"] == "0"
    assert not report["schedule_complete"]
    render.render_live(report, tmp_path)
    assert "partial" in (tmp_path / "tables.md").read_text()
    ElementTree.parse(tmp_path / "public-comparison.svg")
    reviews[0]["claims"][0]["supporting_citations"] = ["outside-context"]
    with pytest.raises(ValueError, match="Invalid claim/support"):
        score.report(positions, judgments, plan_sha)


def test_published_data_renders_all_comparative_figures(tmp_path):
    render.render_published(
        run.read_json(run.ROOT / "publication-aggregates.json"),
        run.read_json(run.DATA / "published_table_inputs.json"),
        tmp_path,
    )
    figures = {path.name: ElementTree.parse(path) for path in tmp_path.glob("*.svg")}
    assert set(figures) == {
        "held-out.svg",
        "evidence-failures.svg",
        "reader-budgets.svg",
        "resource-tradeoffs.svg",
    }
    tables = (tmp_path / "tables.md").read_text()
    assert "30/36" in tables and "167" in tables and "72/80" in tables


def test_watchdog_recovers_matching_partial_trace_and_known_usage(
    tmp_path, monkeypatch
):
    plan = run.make_plan(selections(size="small", case="P01", method="vector"))
    position = plan["positions"][0]
    sources = score.load_sources(run.read_json(run.DATA / "config.json"), "small")
    question = run.read_json(run.DATA / "questions.json")["P01"]
    trace, _answer = fixture_trace(plan, position, sources, question, valid=True)
    attempt = {
        "operation": "embedding",
        "request_number": 1,
        "requested_model": "text-embedding-3-small",
        "requested_service_tier": None,
    }
    trace = [
        trace[0],
        {**attempt, "event": "provider_attempt"},
        {
            **attempt,
            "event": "provider_result",
            "status": "completed",
            "response_model": "text-embedding-3-small",
            "usage": {"input_tokens": 23, "output_tokens": 0},
        },
    ]
    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    slot = tmp_path / "001"
    slot.mkdir()
    old = tmp_path / "results" / ("a" * 32 + ".jsonl")
    old.write_text(json.dumps(trace[0]) + "\n")

    def timeout(command, **_kwargs):
        new = tmp_path / "results" / ("b" * 32 + ".jsonl")
        new.write_text(
            "".join(json.dumps(event) + "\n" for event in trace) + '{"event":'
        )
        mismatch = tmp_path / "results" / ("c" * 32 + ".jsonl")
        mismatch.write_text(
            json.dumps({**trace[0], "question_fingerprint": "different"}) + "\n"
        )
        raise run.subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(run.subprocess, "run", timeout)
    result = run.capture(slot, plan, position, question)
    assert result["reason"] == "launcher_timeout"
    assert result["trace_source"] == "results/" + "b" * 32 + ".jsonl"
    cost = score.observed_cost(score.traces(slot / "trace.jsonl"), result["status"])
    assert cost["requests"] == 1
    assert cost["reported_model_tokens"] == 23
    assert Decimal(cost["known_spend_usd"]) == Decimal("0.00000046")
    assert cost["price_complete"] is False


def test_same_plan_different_answer_rejects_old_worksheet(tmp_path):
    plan = run.make_plan(selections(size="small", case="P01", method="vector"))
    run.write_json(tmp_path / "plan.json", plan)
    source = score.load_sources(run.read_json(run.DATA / "config.json"), "small")
    question = run.read_json(run.DATA / "questions.json")["P01"]
    trace, answer = fixture_trace(
        plan, plan["positions"][0], source, question, valid=True
    )
    slot = tmp_path / "001"
    slot.mkdir()

    def store_fixture():
        (slot / "trace.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in trace)
        )
        run.write_json(slot / "result.json", {"status": "valid", "answer": answer})

    store_fixture()
    plan_sha = run.digest(tmp_path / "plan.json")
    previous = score.worksheet(score.load_run(tmp_path), plan_sha)
    previous["reviews"][0]["components"] = {"receiving": True}
    previous["reviews"][0]["claims"] = [
        {"text": "42 trays", "correct": True, "supporting_citations": ["p-receiving"]}
    ]
    assert score.report(score.load_run(tmp_path), previous, plan_sha)["all"][
        "grounded"
    ] == [1, 1]
    answer["answer"] = "Alder received 24 trays in spring."
    trace[2]["answer_fingerprint"] = stable_digest(answer["answer"])
    store_fixture()
    with pytest.raises(ValueError, match="different captured outcome"):
        score.report(score.load_run(tmp_path), previous, plan_sha)
