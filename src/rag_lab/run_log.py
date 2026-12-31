"""Append-only local records for started, completed and interrupted runs."""

import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

RUN_DIRECTORY = Path("results")


@contextmanager
def open_run(directory: Path, **configuration):
    """Create a new append-only trace directory and emit its initial configuration record."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.jsonl"
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:

        def record(event, **fields):
            """Append one JSON event and flush it so partial runs retain their latest trace."""
            row = {
                "event": event,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                **fields,
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if (
                configuration.get("evaluation") is not None
                or configuration.get("model_profile")
            ) and event in {
                "provider_attempt",
                "provider_result",
                "run_finished",
            }:
                os.fsync(stream.fileno())

        started = perf_counter()
        record("run_started", **configuration)
        try:
            yield path, record
        except BaseException as error:
            evaluation = configuration.get("evaluation") or {}
            case_cap = getattr(error, "case_cap", None)
            record(
                "run_finished",
                status="incomplete",
                error_type=type(error).__name__,
                elapsed_seconds=perf_counter() - started,
                **(
                    {"case_cap": case_cap}
                    if evaluation.keys() == {"spec_sha256", "position"}
                    and case_cap in {"requests", "tokens"}
                    else {}
                ),
            )
            raise
        else:
            record(
                "run_finished",
                status="complete",
                elapsed_seconds=perf_counter() - started,
            )
