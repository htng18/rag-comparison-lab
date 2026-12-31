"""Plan or run the public benchmark through the existing rag-lab CLI."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from rag_lab.documents import stable_digest
from rag_lab.pricing import EMBEDDING_RATE, LUNA_MODEL, RATES, TERRA_MODEL
from rag_lab.vector import EMBEDDING_MODEL

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmark"
METHODS = ("vector", "hybrid", "contextual", "graph", "agentic")
SIZES = ("small", "large")
TRACE_NAME = re.compile(r"results/[a-f0-9]{32}\.jsonl")


def digest(path):
    """Return the identity of a local input."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    """Load a JSON document."""
    return json.loads(path.read_bytes())


def write_json(path, result):
    """Publish a completed JSON document atomically inside a new run directory."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def corpus_manifest(config, size):
    """Verify a manifest checksum and every source file without accessing a database."""
    entry = config["corpora"][size]
    path = DATA / entry["manifest"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Changed {size} manifest")
    manifest = read_json(path)
    sources = path.parent / manifest["documents_root"]
    files = {
        document["filename"]: document["sha256"] for document in manifest["documents"]
    }
    if {file.name for file in sources.iterdir()} != files.keys() or any(
        digest(sources / filename) != sha for filename, sha in files.items()
    ):
        raise ValueError(f"Changed {size} sources")
    return path, manifest


def modeled_bound(tokens, method, *, build=False):
    """Conservatively price a reserved token at the highest eligible historical rate."""
    if build and method == "vector":
        rate = Decimal(EMBEDDING_RATE)
    else:
        model = TERRA_MODEL if method == "agentic" else LUNA_MODEL
        rate = max(map(Decimal, RATES[model].values()))
    return Decimal(tokens) * rate / 1_000_000


def make_plan(args):
    """Freeze one schedule with per-position limits and a campaign reservation envelope."""
    config = read_json(DATA / "config.json")
    question_path = DATA / "questions.json"
    if digest(question_path) != config["questions_sha256"]:
        raise ValueError("Changed benchmark questions")
    questions = read_json(question_path)
    if args.case is not None and args.case not in questions:
        raise ValueError(f"Unknown public case {args.case}")
    sizes = (args.size,) if args.size else SIZES
    methods = (args.method,) if args.method else METHODS
    evidence = {
        "passage_limit": config["evidence"]["passage_limit"]
        if args.passages is None
        else args.passages,
        "evidence_token_limit": config["evidence"]["evidence_token_limit"]
        if args.evidence_tokens is None
        else args.evidence_tokens,
    }
    if (
        not 1 <= evidence["passage_limit"] <= 20
        or not 2 <= evidence["evidence_token_limit"] <= 6000
    ):
        raise ValueError(
            "Public benchmark limits are 1–20 passages and 2–6000 evidence tokens"
        )
    corpora = {}
    for size in sizes:
        path, manifest = corpus_manifest(config, size)
        corpora[size] = {
            "manifest": path.relative_to(ROOT).as_posix(),
            "sha256": config["corpora"][size]["sha256"],
            "documents": len(manifest["documents"]),
        }
    cases = (args.case,) if args.case else tuple(questions)
    scheduled = []
    for offset, case in enumerate(cases):
        rotated = methods[offset % len(methods) :] + methods[: offset % len(methods)]
        sizes_in_order = sizes if offset % 2 == 0 else sizes[::-1]
        for size in sizes_in_order:
            for method in rotated:
                scheduled.append(
                    {
                        "position": f"{len(scheduled) + 1:03d}",
                        "case": case,
                        "size": size,
                        "method": method,
                        "limits": config["queries"][method],
                    }
                )
    return {
        "benchmark": config["benchmark"],
        "config_sha256": digest(DATA / "config.json"),
        "questions_sha256": config["questions_sha256"],
        "references_sha256": config["references_sha256"],
        "profile": config["profile"],
        "models": {
            "reader_contextual_graph": LUNA_MODEL,
            "assessment": TERRA_MODEL,
            "embedding": EMBEDDING_MODEL,
        },
        "corpora": corpora,
        "evidence": evidence,
        "build_limits_per_size": {
            method: {
                **limits,
                "modeled_usd": str(modeled_bound(limits["tokens"], method, build=True)),
            }
            for method, limits in config["builds"].items()
        },
        "positions": scheduled,
        "query_envelope": {
            **{
                key: sum(row["limits"][key] for row in scheduled)
                for key in ("requests", "tokens", "seconds")
            },
            "modeled_usd": str(
                sum(
                    modeled_bound(row["limits"]["tokens"], row["method"])
                    for row in scheduled
                )
            ),
        },
    }


def query_arguments(plan, position, question):
    """Build the documented ask command without including any reference material."""
    corpus = plan["corpora"][position["size"]]
    limits = position["limits"]
    return [
        "ask",
        "--method",
        position["method"],
        "--question",
        question,
        "--manifest",
        corpus["manifest"],
        "--manifest-sha256",
        corpus["sha256"],
        "--model-profile",
        plan["profile"],
        "--query-settings",
        json.dumps(plan["evidence"]),
        "--allow-api",
        "--max-requests",
        str(limits["requests"]),
        "--max-tokens",
        str(limits["tokens"]),
        "--max-seconds",
        str(limits["seconds"]),
    ]


def trace_matches(start, plan, position, question):
    """Check that a native log belongs to the scheduled query and its exact limits."""
    expected = {
        "event": "run_started",
        "command": "ask",
        "method": position["method"],
        "manifest_sha256": plan["corpora"][position["size"]]["sha256"],
        "model_profile": plan["profile"],
        "question_fingerprint": stable_digest(question),
        "max_requests": position["limits"]["requests"],
        "max_model_tokens": position["limits"]["tokens"],
        "active_deadline_seconds": position["limits"]["seconds"],
        "answer_contract_version": 2,
    }
    settings = start.get("query_settings", {})
    return all(start.get(key) == value for key, value in expected.items()) and all(
        settings.get(key) == value for key, value in plan["evidence"].items()
    )


def trace_events(raw):
    """Read complete native records and ignore only an unterminated trailing write."""
    complete = raw if raw.endswith(b"\n") else raw[: raw.rfind(b"\n") + 1]
    return [json.loads(line) for line in complete.splitlines()]


def native_trace_paths():
    """Find local native logs without following symlinks or examining old log contents."""
    return {
        f"results/{path.name}": path
        for path in (ROOT / "results").glob("*.jsonl")
        if TRACE_NAME.fullmatch(f"results/{path.name}")
        and path.is_file()
        and not path.is_symlink()
    }


def capture_trace(before, announced, position_dir, plan, position, question):
    """Retain a new matching native trace even when the CLI did not print its path."""
    choices = {}
    for name, path in native_trace_paths().items():
        if name in before:
            continue
        raw = path.read_bytes()
        events = trace_events(raw)
        if events and trace_matches(events[0], plan, position, question):
            choices[name] = raw, events
    if announced in choices:
        name = announced
    elif len(choices) == 1:
        name = next(iter(choices))
    else:
        return None, []
    raw, events = choices[name]
    (position_dir / "trace.jsonl").write_bytes(raw)
    return name, events


def capture(position_dir, plan, position, question):
    """Capture a CLI answer and copy its native trace without reimplementing retrieval."""
    command = [
        sys.executable,
        "-B",
        "-m",
        "rag_lab.cli",
        *query_arguments(plan, position, question),
    ]
    stdout = position_dir / "stdout.txt"
    stderr = position_dir / "stderr.txt"
    before = set(native_trace_paths())
    failure = None
    exit_code = None
    try:
        with (
            stdout.open("x", encoding="utf-8") as output,
            stderr.open("x", encoding="utf-8") as errors,
        ):
            process = subprocess.run(
                command,
                cwd=ROOT,
                stdout=output,
                stderr=errors,
                check=False,
                timeout=position["limits"]["seconds"] + 15,
            )
        exit_code = process.returncode
    except subprocess.TimeoutExpired:
        failure = "launcher_timeout"
    except KeyboardInterrupt:
        failure = "launcher_interrupted"

    answer = {}
    announced = None
    if exit_code == 0:
        try:
            answer = read_json(stdout)
            if isinstance(answer, dict) and isinstance(answer.get("run_file"), str):
                announced = answer["run_file"]
        except ValueError:
            failure = "unusable_cli_stdout"
    elif exit_code is not None:
        match = re.search(
            r"^Partial run saved at (results/[a-f0-9]{32}\.jsonl)$",
            stderr.read_text(),
            re.MULTILINE,
        )
        announced = match[1] if match else None

    path, events = capture_trace(
        before, announced, position_dir, plan, position, question
    )
    terminal = events[-1] if events else {}
    if (
        exit_code == 0
        and path
        and path == announced
        and answer.get("status") == "answered"
        and terminal.get("event") == "run_finished"
        and terminal.get("status") == "complete"
    ):
        return {"status": "valid", "answer": answer, "trace_source": path}
    if (
        exit_code not in (0, None)
        and terminal.get("event") == "run_finished"
        and any(event["event"] == "answer_rejected" for event in events)
    ):
        return {"status": "invalid", "exit_code": exit_code, "trace_source": path}
    return {
        "status": "interrupted" if failure == "launcher_interrupted" else "failed",
        "exit_code": exit_code,
        "trace_source": path,
        "reason": failure or "cli_failure_or_unmatched_trace",
    }


def execute(args, plan):
    """Require affirmative bounds, record the full schedule and stop on operational failure."""
    envelope = plan["query_envelope"]
    if (
        not args.allow_api
        or args.max_requests is None
        or args.max_tokens is None
        or args.max_modeled_usd is None
    ):
        raise ValueError("Run requires --allow-api and all three campaign limits")
    if (
        args.max_requests < envelope["requests"]
        or args.max_tokens < envelope["tokens"]
        or not args.max_modeled_usd.is_finite()
        or args.max_modeled_usd < Decimal(envelope["modeled_usd"])
    ):
        raise ValueError(
            f"Approved limits do not cover the selected schedule: {envelope}"
        )
    if (
        Path.cwd() != ROOT
        or args.output.is_absolute()
        or not args.output.is_relative_to("results")
        or ".." in args.output.parts
    ):
        raise ValueError(
            "Run from the repository root and use a new directory beneath results/"
        )
    if any(parent.is_symlink() for parent in args.output.parents):
        raise ValueError("Run output must be under a local results directory")
    questions = read_json(DATA / "questions.json")
    if digest(DATA / "questions.json") != plan["questions_sha256"]:
        raise ValueError("Questions changed since planning")
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_json(args.output / "plan.json", plan)
    for position in plan["positions"]:
        slot = args.output / position["position"]
        slot.mkdir(mode=0o700)
        result = capture(slot, plan, position, questions[position["case"]])
        write_json(slot / "result.json", result)
        if result["status"] not in {"valid", "invalid"}:
            print(
                f"Stopped at {slot}. Earlier traces and the remaining schedule are retained.",
                file=sys.stderr,
            )
            return 1
    print(f"Completed {len(plan['positions'])} scheduled attempts in {args.output}")
    return 0


def main(argv=None):
    """Print a no-API plan or dispatch the explicitly admitted comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--size", choices=SIZES)
        cmd.add_argument("--method", choices=METHODS)
        cmd.add_argument("--case")
        cmd.add_argument("--passages", type=int)
        cmd.add_argument("--evidence-tokens", type=int)
    run = sub.choices["run"]
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--allow-api", action="store_true")
    run.add_argument("--max-requests", type=int)
    run.add_argument("--max-tokens", type=int)
    run.add_argument("--max-modeled-usd", type=Decimal)
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args)
        if args.command == "run":
            return execute(args, plan)
        print(json.dumps(plan, indent=2))
        return 0
    except (OSError, ValueError) as error:
        parser.exit(2, f"public benchmark: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
