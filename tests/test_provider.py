"""Exercise SDK request shapes and resource accounting through local mock HTTP responses."""

import asyncio
import json

import httpx2
import pytest

from rag_lab import provider
from rag_lab.evidence import Evidence
from rag_lab.provider import (
    MAX_OUTPUT_TOKENS,
    READER_MODEL,
    BudgetExceeded,
    Meter,
    ProviderError,
    open_provider,
)
from rag_lab.vector import EMBEDDING_DIMENSION, EMBEDDING_MODEL


def _embed_body(tokens):
    """Build the local response body for one metered embedding."""
    return {
        "object": "list",
        "model": EMBEDDING_MODEL,
        "data": [
            {
                "embedding": [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1),
                "index": 0,
                "object": "embedding",
            }
        ],
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


def _reader_body(input_tokens=80, output_tokens=20):
    """Build a completed reader response with configurable usage."""
    return {
        "object": "response",
        "id": "resp_test",
        "model": READER_MODEL,
        "service_tier": "default",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "id": "msg_test",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": '{"answer":"","citations":[],"abstained":true}',
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {
                "cached_tokens": 5,
                "cache_write_tokens": 12,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 9,
                    "ttl_12h_tokens": 3,
                },
            },
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 3},
            "total_tokens": input_tokens + output_tokens,
        },
    }


def _successful_response(path, payload):
    """Return the fixture response appropriate to an SDK endpoint and payload."""
    match path:
        case "/v1/embeddings":
            return httpx2.Response(200, json=_embed_body(len(payload["input"])))
        case "/v1/responses/input_tokens":
            return httpx2.Response(
                200, json={"object": "response.input_tokens", "input_tokens": 80}
            )
        case "/v1/responses":
            return httpx2.Response(200, json=_reader_body())
        case _:
            pytest.fail(f"Unexpected provider endpoint: {path}")


@pytest.fixture
def sdk(monkeypatch):
    """Expose an SDK fixture factory with captured wire requests and meter events."""

    def install(respond=_successful_response):
        """Install the mock HTTP transport and construct the provider test harness."""
        requests = []
        events = []

        async def handle(request):
            """Decode and retain each outgoing HTTP request before generating its mock response."""
            assert request.url.host == "api.openai.com"
            payload = json.loads(request.content)
            requests.append((request.url.path, payload))
            return respond(request.url.path, payload)

        def mock_http_client(**options):
            """Create a no-network HTTP client using the fixture transport."""
            assert options["follow_redirects"] is False
            return httpx2.AsyncClient(transport=httpx2.MockTransport(handle), **options)

        def test_client(**options):
            """Construct the SDK client with the fixture endpoint and credentials."""
            client = client_factory(**options)
            # The SDK otherwise discovers this telemetry header on a worker thread.
            client._platform = "Linux"
            return client

        def record(event, **fields):
            """Collect emitted provider accounting records for assertions."""
            events.append({"event": event, **fields})

        monkeypatch.setenv("OPENAI_API_KEY", "test-sdk-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://must-not-be-used.invalid")
        client_factory = provider.AsyncOpenAI
        monkeypatch.setattr(provider, "AsyncOpenAI", test_client)
        monkeypatch.setattr(provider, "DefaultAsyncHttpxClient", mock_http_client)
        return requests, events, record

    return install


def test_sdk_wire_payload_and_exact_token_accounting(sdk):
    """Compare SDK payloads and the reconciled count and inference usage."""
    requests, events, record = sdk()
    meter = Meter(3, 3 + 80 + MAX_OUTPUT_TOKENS, record)

    async def run():
        """Send controlled embedding and reader requests through the local SDK fixture."""
        async with open_provider(meter) as client:
            vector = await client.embed([12, 34, 56])
            assert vector[0] == 1
            await client.answer("Question", Evidence((), "[]", 2))

    asyncio.run(run())
    assert [path for path, _ in requests] == [
        "/v1/embeddings",
        "/v1/responses/input_tokens",
        "/v1/responses",
    ]
    assert requests[0][1] == {
        "dimensions": EMBEDDING_DIMENSION,
        "encoding_format": "float",
        "input": [12, 34, 56],
        "model": EMBEDDING_MODEL,
    }
    count_fields, answer_fields = requests[1][1], requests[2][1]
    assert answer_fields == {
        **count_fields,
        "service_tier": "default",
        "store": False,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    assert count_fields["model"] == "gpt-6.1-terra"
    assert count_fields["reasoning"] == {"effort": "low"}
    assert count_fields["text"]["format"]["strict"] is True
    assert count_fields["truncation"] == "disabled"
    assert "tools" not in count_fields
    assert [event["event"] for event in events] == [
        "provider_attempt",
        "provider_result",
    ] * 3
    assert events[3]["usage"]["counted_input_tokens"] == 80
    assert events[3]["usage"]["input_tokens"] == 0
    assert events[5]["usage"]["cached_input_tokens"] == 5
    assert events[5]["usage"]["cache_write_tokens"] == 12
    assert events[5]["usage"]["cache_write_30m_tokens"] == 9
    assert events[5]["usage"]["cache_write_12h_tokens"] == 3
    assert events[5]["usage"]["reasoning_tokens"] == 3
    assert events[5]["response_service_tier"] == "default"
    assert meter.summary() == {
        "requests": 3,
        "accounted_model_tokens": 103,
        "reported_model_tokens": 103,
        "usage_unknown": False,
    }


@pytest.mark.parametrize("role, output_limit", [("extract", 2048), ("keyword", 512)])
def test_graph_completion_and_embedding_use_shared_meter(sdk, role, output_limit):
    """Verify native graph callbacks apply the same usage and operation limits."""
    requests, events, record = sdk()
    meter = Meter(3, 83 + output_limit, record)
    history = [{"role": "assistant", "content": "Prior result"}]

    async def run():
        """Exercise the graph completion role and its embedding with one meter."""
        async with open_provider(meter) as client:
            await client.embed([1, 2, 3], operation="graph_startup_embedding")
            await client.graph_completion(
                role,
                "Graph input",
                "Graph instructions",
                history,
                {"type": "json_object"},
            )
            with pytest.raises(BudgetExceeded, match="request limit"):
                await client.embed([4], operation="graph_query_embedding")

    asyncio.run(run())
    assert [event["operation"] for event in events[::2]] == [
        "graph_startup_embedding",
        f"count_graph_{role}_input",
        f"graph_{role}",
    ]
    count_fields, generation_fields = requests[1][1], requests[2][1]
    assert count_fields["input"] == [
        *history,
        {"role": "user", "content": "Graph input"},
    ]
    assert count_fields["instructions"].endswith("Graph instructions")
    assert "Treat source text" in count_fields["instructions"]
    assert count_fields["text"] == {"format": {"type": "json_object"}}
    assert count_fields["reasoning"] == {"effort": "none"}
    assert generation_fields == {
        **count_fields,
        "max_output_tokens": output_limit,
        "service_tier": "default",
        "store": False,
    }
    assert meter.summary()["accounted_model_tokens"] == 103


def test_reader_input_count_stops_generation_that_would_exceed_budget(sdk):
    """Check a counted input can consume its request while blocking subsequent generation."""
    requests, _, record = sdk()
    meter = Meter(2, MAX_OUTPUT_TOKENS + 79, record)

    async def run():
        """Attempt a reader call with a generation allowance smaller than the reservation."""
        async with open_provider(meter) as client:
            with pytest.raises(BudgetExceeded, match="model-token limit"):
                await client.answer("Question", Evidence((), "[]", 2))

    asyncio.run(run())
    assert [path for path, _ in requests] == ["/v1/responses/input_tokens"]
    assert meter.accounted_tokens == 0


@pytest.mark.parametrize("status", ["completed", "incomplete", "underfunded"])
def test_assessment_uses_one_bounded_structured_response(sdk, status):
    """Check the evidence assessor's schema, output bound and limited request sequence."""
    output = '{"sufficient":true,"missing_information":null,"follow_up_query":null}'

    def respond(path, fields):
        """Return controlled usage and a structured assessment with the requested status."""
        if path != "/v1/responses":
            return _successful_response(path, fields)
        body = _reader_body()
        body["status"] = status
        body["output"][0]["content"][0]["text"] = output
        return httpx2.Response(200, json=body)

    requests, events, record = sdk(respond)
    limit = provider.MAX_ASSESSMENT_OUTPUT_TOKENS
    meter = Meter(2, limit + (79 if status == "underfunded" else 80), record)

    async def run():
        """Send the assessment through the fixture SDK and shared meter."""
        async with open_provider(meter) as client:
            if status == "underfunded":
                with pytest.raises(BudgetExceeded, match="model-token limit"):
                    await client.assess("Question", Evidence((), "[]", 2))
            else:
                actual = await client.assess("Question", Evidence((), "[]", 2))
                assert actual == (output if status == "completed" else "")

    asyncio.run(run())
    path, fields = requests[0]
    assert path == "/v1/responses/input_tokens"
    assert fields["text"] == provider.ASSESSMENT_TEXT_FORMAT
    assert fields["instructions"] == provider.ASSESSMENT_INSTRUCTIONS
    assert json.loads(fields["input"]) == {"question": "Question", "evidence": []}
    if status == "underfunded":
        assert len(requests) == 1 and meter.accounted_tokens == 0
    else:
        assert requests[1] == (
            "/v1/responses",
            {
                **fields,
                "max_output_tokens": limit,
                "service_tier": "default",
                "store": False,
            },
        )
        assert [event["operation"] for event in events[::2]] == [
            "count_assessment_input",
            "assess_evidence",
        ]
        assert meter.accounted_tokens == meter.reported_tokens == 100


@pytest.mark.parametrize("generation_allowed", [True, False])
def test_enrichment_uses_counted_input_and_bounded_output(sdk, generation_allowed):
    """Check contextual enrichment counts exact inputs before a bounded completion."""
    prefix = "The release compares quarterly freight volumes."
    payload = '{"document":"Document","chunk":"Chunk"}'

    def respond(path, fields):
        """Return fixture input counts and the expected contextual prefix response."""
        if path != "/v1/responses":
            return _successful_response(path, fields)
        body = _reader_body()
        body["output"][0]["content"][0]["text"] = prefix
        body["usage"]["output_tokens_details"]["reasoning_tokens"] = 0
        return httpx2.Response(200, json=body)

    requests, events, record = sdk(respond)
    output_limit = provider.MAX_ENRICHMENT_OUTPUT_TOKENS
    meter = Meter(2, output_limit + (80 if generation_allowed else 79), record)

    async def run():
        """Run the enrichment request under the selected test allowance."""
        async with open_provider(meter) as client:
            if generation_allowed:
                assert await client.enrich(payload) == prefix
            else:
                with pytest.raises(BudgetExceeded, match="model-token limit"):
                    await client.enrich(payload)

    asyncio.run(run())
    path, count_fields = requests[0]
    assert path == "/v1/responses/input_tokens"
    assert count_fields == {
        "model": READER_MODEL,
        "input": payload,
        "instructions": provider.ENRICHMENT_INSTRUCTIONS,
        "reasoning": {"effort": "none"},
        "truncation": "disabled",
    }
    assert events[0]["operation"] == "count_enrichment_input"
    if generation_allowed:
        assert requests[1] == (
            "/v1/responses",
            {
                **count_fields,
                "max_output_tokens": output_limit,
                "service_tier": "default",
                "store": False,
            },
        )
        assert events[2]["operation"] == "generate_enrichment"
        assert meter.summary()["reported_model_tokens"] == 100
    else:
        assert len(requests) == 1 and meter.accounted_tokens == 0


@pytest.mark.parametrize("status", [307, 429, 503])
def test_sdk_does_not_retry_or_follow_redirects(sdk, status):
    """Verify error and redirect statuses cause exactly one attempt."""

    def respond(path, payload):
        """Simulate the failing HTTP status at the SDK boundary."""
        return httpx2.Response(
            status,
            headers={
                "location": "https://must-not-be-used.invalid",
                "retry-after": "0",
            },
            json={"error": {"message": "private provider details"}},
        )

    requests, events, record = sdk(respond)
    meter = Meter(10, 100, record)

    async def run():
        """Invoke the provider path that must stop on the simulated response."""
        async with open_provider(meter) as client:
            with pytest.raises(ProviderError, match="embedding failed") as result:
                await client.embed([1, 2])
            assert "private provider details" not in str(result.value)

    asyncio.run(run())
    assert len(requests) == 1
    assert events[-1]["status"] == "failed"
    assert events[-1]["status_code"] == status
    assert "private provider details" not in json.dumps(events)
    assert meter.accounted_tokens == 2 and meter.usage_unknown


@pytest.mark.parametrize("count", [None, 3])
def test_missing_or_unexpected_usage_stops_later_work(sdk, count):
    """Verify invalid usage leaves an unresolved attempt and blocks further work."""

    def respond(path, payload):
        """Inject the selected usage fault into the otherwise successful fixture response."""
        body = _embed_body(count if count is not None else 2)
        if count is None:
            body.pop("usage")
        return httpx2.Response(200, json=body)

    requests, events, record = sdk(respond)
    meter = Meter(10, 100, record)

    async def run():
        """Exercise a malformed result and check subsequent admission fails closed."""
        async with open_provider(meter) as client:
            with pytest.raises(ProviderError):
                await client.embed([1, 2])
            with pytest.raises(ProviderError, match="previous attempt"):
                await client.embed([1, 2])

    asyncio.run(run())
    assert len(requests) == 1
    assert meter.accounted_tokens == (count if count is not None else 2)
    assert meter.usage_unknown is (count is None)
    assert events[-1]["status"] == ("failed" if count is None else "usage_mismatch")


def test_timeout_retains_reservation_and_stops(sdk):
    """Check timeout retains the final reservation and prevents another attempt."""
    _, events, record = sdk()
    meter = Meter(1, 2, record, timeout=0.01)

    async def never_returns():
        """Wait indefinitely so the meter enforces the fixture timeout."""
        await asyncio.sleep(60)

    async def run():
        """Run the hanging request under a short meter timeout and inspect its trace."""
        with pytest.raises(ProviderError, match="TimeoutError"):
            await meter.request(
                "embedding", never_returns, lambda response: None, input_tokens=2
            )

    asyncio.run(run())
    assert meter.accounted_tokens == 2 and meter.usage_unknown
    assert [event["event"] for event in events] == [
        "provider_attempt",
        "provider_result",
    ]
    assert events[-1]["status"] == "failed"


@pytest.mark.parametrize("operation", ["embedding", "reader"])
@pytest.mark.parametrize("mode", ["missing", "wrong_container"])
def test_malformed_result_uses_safe_error_and_keeps_reported_usage(
    sdk, operation, mode
):
    """Verify unusable content retains its usage and exposes only a safe error."""

    def respond(path, payload):
        """Return the selected malformed output with otherwise valid accounting."""
        if operation == "embedding":
            body = _embed_body(len(payload["input"]))
            field = "data"
        elif path == "/v1/responses":
            body = _reader_body()
            field = "output"
        else:
            return _successful_response(path, payload)
        if mode == "missing":
            body.pop(field)
        else:
            body[field] = {"oops": 1}
        return httpx2.Response(200, json=body)

    _, events, record = sdk(respond)
    meter = Meter(2, MAX_OUTPUT_TOKENS + 80, record)

    async def run():
        """Invoke the fixture operation and capture its validation error."""
        async with open_provider(meter) as client:
            if operation == "embedding":
                with pytest.raises(ProviderError, match="invalid embedding"):
                    await client.embed([1, 2])
            else:
                with pytest.raises(ProviderError, match="completed answer"):
                    await client.answer("Question", Evidence((), "[]", 2))

    asyncio.run(run())
    assert not meter.usage_unknown
    assert meter.reported_tokens == (2 if operation == "embedding" else 100)
    assert events[-1]["event"] == "provider_result"
    assert events[-1]["usage"] is not None


def test_diagnostic_closed_book_wire_changes_only_reader_instruction(sdk):
    """Compare ordinary and closed-book reader requests at the SDK boundary."""
    requests, events, record = sdk()
    meter = Meter(4, 3000, record)

    async def run():
        """Run paired local reader requests with the same question and evidence."""
        async with open_provider(meter) as client:
            await client.answer("Question", Evidence((), "[]", 1))
            await client.answer("Question", Evidence((), "[]", 1), closed_book=True)

    asyncio.run(run())
    assert [path for path, _ in requests] == [
        "/v1/responses/input_tokens",
        "/v1/responses",
        "/v1/responses/input_tokens",
        "/v1/responses",
    ]
    ordinary, closed = requests[1][1], requests[3][1]
    assert closed == {**ordinary, "instructions": provider.CLOSED_BOOK_INSTRUCTIONS}
    assert json.loads(closed["input"]) == {"question": "Question", "evidence": []}
    assert [
        event["operation"] for event in events if event["event"] == "provider_attempt"
    ] == [
        "count_reader_input",
        "generate_answer",
        "count_reader_input",
        "generate_answer",
    ]
