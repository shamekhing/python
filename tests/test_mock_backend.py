"""Tests for the mock backend (README task 0.6, label MOCK + TESTED).

Covers: non-streaming response shape, streaming ends with [DONE], usage
chunk present only when requested, health, deterministic error injection
(429/500 and fail-first-N), and the approximate word-count token accounting.
"""

import json

from fastapi.testclient import TestClient

from backend.mock_backend.app import create_app, estimate_tokens


def make_client(**kwargs) -> TestClient:
    return TestClient(create_app(**kwargs))


def test_health_returns_ok():
    client = make_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_non_streaming_response_shape():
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
    assert "hello world" in choice["message"]["content"]
    usage = body["usage"]
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0


def test_token_estimate_is_word_count_approximation():
    # 6 words * 1.33 -> ceil == 8; documents the approximation in behavior.
    assert estimate_tokens("one two three four five six") == 8
    assert estimate_tokens("") == 1


def test_max_tokens_truncates_reply():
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
    return [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]


def _post_stream(client: TestClient, payload: dict) -> str:
    with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return "".join(chunk.decode("utf-8") for chunk in response.iter_bytes())


def test_streaming_ends_with_done_and_relays_content_in_order():
    client = make_client()
    raw = _post_stream(
        client,
        {"model": "mock-model", "messages": [{"role": "user", "content": "say hi"}], "stream": True},
    )
    events = _parse_sse_events(raw)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    # first chunk carries the assistant role
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "say hi" in content
    # terminal chunk: empty delta + finish_reason stop; no usage without include_usage
    assert chunks[-1]["choices"][0]["delta"] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(not chunk.get("usage") for chunk in chunks)


def test_streaming_usage_chunk_present_when_requested():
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
    # the usage chunk is the last event before [DONE]
    assert chunks[-1] is usage_chunks[0]


def test_error_rate_429_returns_openai_style_error():
    client = make_client(error_rate_429=1.0)
    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["type"] == "rate_limit_exceeded"
    assert "429" in error["message"]


def test_error_rate_500_returns_openai_style_error():
    client = make_client(error_rate_500=1.0)
    response = client.post("/v1/chat/completions", json={"model": "m", "messages": []})
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"


def test_fail_first_n_is_deterministic_retry_helper():
    client = make_client(fail_first_n=1, fail_first_n_status=429)
    payload = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    assert client.post("/v1/chat/completions", json=payload).status_code == 429
    assert client.post("/v1/chat/completions", json=payload).status_code == 200


def test_stats_counters_track_requests():
    client = make_client()
    payload = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
    client.post("/v1/chat/completions", json=payload)
    client.post("/v1/chat/completions", json=payload)
    stats = client.get("/stats").json()
    assert stats == {"started": 2, "completed": 2, "disconnected": 0}
