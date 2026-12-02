"""Tests for the mock backend (README task 0.6). Labels: MOCK + TESTED.

WHAT THESE TESTS PIN DOWN
-------------------------
The mock exists so the client, the (future) gateway and Kubernetes have a
stand-in with a STABLE contract. These tests freeze that contract:

- the exact OpenAI response shapes (non-streaming and SSE streaming);
- that streaming terminates with the `data: [DONE]` sentinel;
- that the usage-only chunk appears IF AND ONLY IF stream_options.
  include_usage was requested (the Phase 2 gateway depends on this);
- that injected failures return OpenAI-style error bodies (the Phase 1
  client's error parser reads the {"error": {...}} shape);
- that the deterministic MOCK_FAIL_FIRST_N hook behaves exactly as its name
  says (it is what makes "429 then success" retry tests reproducible);
- that token counts follow the documented word-count approximation.

They use FastAPI's TestClient (in-process, no sockets). The HTTP behaviour
that needs REAL sockets — chunked transfer, timeouts, disconnects — is
exercised in tests/test_client.py against a real uvicorn server
(see tests/conftest.py for why that distinction matters).
"""

import json

from fastapi.testclient import TestClient

from backend.mock_backend.app import create_app, estimate_tokens


def make_client(**kwargs) -> TestClient:
    """Build an isolated app per test.

    Explicit create_app kwargs override any MOCK_* environment variables, so
    tests never depend on the shell environment and never share state.
    """
    return TestClient(create_app(**kwargs))


def test_health_returns_ok():
    # /health is the liveness-probe target for the Kubernetes phase; the
    # exact body {"status": "ok"} is part of the contract, so pin it.
    client = make_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_non_streaming_response_shape():
    # Freezes the OpenAI non-streaming shape that the client and (later) the
    # gateway parse: id/object/created/model, one choice with a message and
    # finish_reason, and the usage triple. If a future edit breaks shape
    # parity with vLLM, this test fails before any consumer does.
    client = make_client()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello world"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "mock-model"
    assert body["id"].startswith("chatcmpl-")
    choice = body["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["role"] == "assistant"
    assert "hello world" in choice["message"]["content"]  # deterministic reply echoes the prompt
    usage = body["usage"]
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0


def test_token_estimate_is_word_count_approximation():
    # Pins the documented heuristic numerically: 6 words * 1.33 -> ceil == 8,
    # and empty text floors at 1 (usage is never zero or negative). If
    # someone "improves" the heuristic later, this test forces them to see
    # that the number is part of the mock's contract, not an accident.
    assert estimate_tokens("one two three four five six") == 8
    assert estimate_tokens("") == 1


def test_max_tokens_truncates_reply():
    # max_tokens is an output CAP in the real API; the mock approximates it
    # by truncating the reply to that many WORDS. The test asserts only that
    # the cap holds (<= 3 words), not exact text — the approximation IS the
    # documented behaviour.
    client = make_client()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "a b c d e f"}],
            "max_tokens": 3,
        },
    )
    reply = response.json()["choices"][0]["message"]["content"]
    assert len(reply.split()) <= 3


def _parse_sse_events(raw: str) -> list[str]:
    """Pull the payload of every `data: ...` line out of a raw SSE body.

    SSE framing reminder: each event is `data: <payload>\n\n`. The mock only
    ever emits single-line data events (as OpenAI/vLLM do), so collecting
    `data: `-prefixed lines is a complete parser for these tests.
    """
    return [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]


def _post_stream(client: TestClient, payload: dict) -> str:
    """POST a streaming request and return the FULL raw SSE body as text."""
    with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        assert response.status_code == 200
        # content-type must be text/event-stream — that is what makes
        # httpx/uvicorn treat the body as an incremental stream.
        assert response.headers["content-type"].startswith("text/event-stream")
        return "".join(chunk.decode("utf-8") for chunk in response.iter_bytes())


def test_streaming_ends_with_done_and_relays_content_in_order():
    # The streaming contract, end to end:
    #   1. the LAST data line is exactly the sentinel `[DONE]`;
    #   2. every event is a chat.completion.chunk;
    #   3. the FIRST chunk carries {"role": "assistant"} (OpenAI parity);
    #   4. content deltas concatenate back to the deterministic reply —
    #      order preservation is what makes streaming useful at all;
    #   5. the final chunk has an empty delta + finish_reason "stop";
    #   6. NO usage chunk unless stream_options.include_usage was sent.
    client = make_client()
    raw = _post_stream(
        client,
        {"model": "mock-model", "messages": [{"role": "user", "content": "say hi"}], "stream": True},
    )
    events = _parse_sse_events(raw)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "say hi" in content
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(not chunk.get("usage") for chunk in chunks)


def test_streaming_usage_chunk_present_when_requested():
    # include_usage contract (what the Phase 1 client and the Phase 2 gateway
    # both rely on): exactly ONE extra chunk carrying usage, with an EMPTY
    # choices list (so consumers can tell it apart from content chunks), and
    # positioned as the last event before [DONE].
    client = make_client()
    raw = _post_stream(
        client,
        {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "count my tokens please"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    events = _parse_sse_events(raw)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    usage_chunks = [chunk for chunk in chunks if chunk.get("usage")]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["choices"] == []  # usage-only chunk has no choices
    usage = usage_chunks[0]["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"] > 0
    assert chunks[-1] is usage_chunks[0]  # the usage chunk is the last event before [DONE]


def test_error_rate_429_returns_openai_style_error():
    # Rate 1.0 = always fail: proves the 429 path returns the OpenAI-style
    # error body whose shape the client's error parser depends on.
    client = make_client(error_rate_429=1.0)
    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["type"] == "rate_limit_exceeded"
    assert "429" in error["message"]


def test_error_rate_500_returns_openai_style_error():
    # Same as above for the 500 path ("server_error" type string).
    client = make_client(error_rate_500=1.0)
    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"


def test_fail_first_n_is_deterministic_retry_helper():
    # The deterministic hook: request #1 fails with 429, every later request
    # succeeds. Random rates cannot guarantee that sequence, which is why
    # this hook exists — it is what the client's "429 then success" tests
    # (and, later, the gateway's) build on.
    client = make_client(fail_first_n=1, fail_first_n_status=429)
    payload = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    assert client.post("/v1/chat/completions", json=payload).status_code == 429
    assert client.post("/v1/chat/completions", json=payload).status_code == 200


def test_stats_counters_track_requests():
    # The counters that later phases assert against (e.g. proving a
    # disconnecting client really cancelled backend work): two completed
    # requests -> started == completed == 2, nothing disconnected.
    client = make_client()
    payload = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    client.post("/v1/chat/completions", json=payload)
    client.post("/v1/chat/completions", json=payload)
    stats = client.get("/stats").json()
    assert stats == {"started": 2, "completed": 2, "disconnected": 0}
