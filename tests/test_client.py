"""Tests for the Phase 1 LLM client (README task 1.7).

Two layers, both required by the plan:
- unit tests with httpx.MockTransport: retry policy details (no-retry on 400,
  Retry-After honored, backoff bounds, header handling, key never logged);
- integration tests against the real mock backend over TCP (the `spin_mock`
  fixture in conftest.py): success, 429->success, 500->success, persistent
  failure, streaming order and usage capture.
"""

import json
import logging

import httpx
import pytest

from client.llm_client import (
    LLMBadRequestError,
    LLMClient,
    LLMConfigError,
    LLMRateLimitError,
    LLMServerError,
    LLMTransportError,
)


def ok_payload(text: str = "ok", prompt: int = 3, completion: int = 5) -> dict:
    return {
        "id": "chatcmpl-x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
    }


def chunk_payload(delta: dict, finish: str | None = None) -> dict:
    return {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def make_client(handler, **kwargs) -> LLMClient:
    kwargs.setdefault("sleep", lambda _seconds: None)
    return LLMClient(
        base_url="http://mock/v1",
        api_key="super-secret-key-value",
        model="m",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


# --- configuration (task 1.1) -----------------------------------------------


def test_missing_config_fails_fast_and_names_the_variables(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMConfigError) as excinfo:
        LLMClient()
    message = str(excinfo.value)
    assert "LLM_BASE_URL" in message and "LLM_API_KEY" in message and "LLM_MODEL" in message


def test_masked_key_never_reveals_the_value():
    client = LLMClient(base_url="http://x/v1", api_key="super-secret-key-value", model="m")
    assert "super-secret-key-value" not in client.masked_key


# --- retry policy via MockTransport (task 1.4) ------------------------------


def test_no_retry_on_400():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    client = make_client(handler, max_retries=3)
    with pytest.raises(LLMBadRequestError):
        client.chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 1  # 4xx other than 429 must not be retried


def test_retry_after_header_is_honored():
    sleeps: list[float] = []

    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": {"message": "slow down"}})

    client = make_client(handler, max_retries=2, sleep=sleeps.append)
    with pytest.raises(LLMRateLimitError) as excinfo:
        client.chat([{"role": "user", "content": "x"}])
    assert sleeps == [1.5, 1.5]  # Retry-After used verbatim on every attempt
    assert excinfo.value.retry_after == 1.5
    assert "attempt(s)" in str(excinfo.value)


def test_exponential_backoff_bounds_without_retry_after():
    sleeps: list[float] = []
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    client = make_client(handler, max_retries=2, backoff_base=0.5, backoff_cap=8.0, sleep=sleeps.append)
    with pytest.raises(LLMServerError):
        client.chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 3  # initial attempt + 2 retries
    # attempt 1: uniform(0.25, 0.5); attempt 2: uniform(0.5, 1.0)
    assert 0.25 <= sleeps[0] <= 0.5
    assert 0.5 <= sleeps[1] <= 1.0


def test_503_then_success_retries_once():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler, sleep=lambda _s: None)
    result = client.chat([{"role": "user", "content": "x"}])
    assert result.text == "ok"
    assert calls["n"] == 2


def test_transport_error_retries_then_raises_clear_error():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    client = make_client(handler, max_retries=1, sleep=lambda _s: None)
    with pytest.raises(LLMTransportError) as excinfo:
        client.chat([{"role": "user", "content": "x"}])
    assert "attempt(s)" in str(excinfo.value)


def test_request_sends_auth_and_request_id_headers():
    seen: dict[str, str | None] = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        seen["rid"] = request.headers.get("x-request-id")
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler)
    result = client.chat([{"role": "user", "content": "x"}])
    assert seen["auth"] == "Bearer super-secret-key-value"
    assert seen["rid"] == result.request_id


def test_api_key_never_appears_in_log_records():
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    def handler(request):
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    logger = logging.getLogger("aiat.client")
    capture = Capture()
    logger.addHandler(capture)
    try:
        client = make_client(handler, max_retries=1, sleep=lambda _s: None)
        with pytest.raises(LLMRateLimitError):
            client.chat([{"role": "user", "content": "x"}])
    finally:
        logger.removeHandler(capture)
    assert records, "expected retry log lines"
    assert all("super-secret-key-value" not in line for line in records)


# --- integration tests against the mock backend over TCP (task 1.7) ---------


def _live_client(base_url: str, **kwargs) -> LLMClient:
    kwargs.setdefault("backoff_base", 0.01)
    kwargs.setdefault("backoff_cap", 0.05)
    return LLMClient(base_url=base_url, api_key="test-key-not-logged", model="mock-model", **kwargs)


def test_chat_success_returns_text_usage_and_latency(spin_mock):
    client = _live_client(spin_mock())
    result = client.chat([{"role": "user", "content": "hello there"}], max_tokens=10)
    assert "hello there" in result.text
    usage = result.usage
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    assert usage.prompt_tokens > 0 and usage.completion_tokens > 0
    assert result.latency_s > 0
    assert result.ttft_s is None  # non-streaming has no first-token event
    assert result.request_id


def test_429_then_success_via_retry(spin_mock):
    base_url = spin_mock(fail_first_n=1, fail_first_n_status=429)
    client = _live_client(base_url, max_retries=3)
    result = client.chat([{"role": "user", "content": "retry me"}])
    assert "retry me" in result.text


def test_500_then_success_via_retry(spin_mock):
    base_url = spin_mock(fail_first_n=1, fail_first_n_status=500)
    client = _live_client(base_url, max_retries=3)
    result = client.chat([{"role": "user", "content": "retry me too"}])
    assert "retry me too" in result.text


def test_persistent_429_raises_clear_error_after_budget(spin_mock):
    base_url = spin_mock(error_rate_429=1.0)
    client = _live_client(base_url, max_retries=2)
    with pytest.raises(LLMRateLimitError) as excinfo:
        client.chat([{"role": "user", "content": "always limited"}])
    assert "429" in str(excinfo.value)
    assert "attempt(s)" in str(excinfo.value)


def test_streaming_order_done_and_usage_capture(spin_mock):
    client = _live_client(spin_mock())
    stream = client.stream([{"role": "user", "content": "count one two three"}])
    deltas = list(stream)
    assert len(deltas) > 1  # arrives as multiple deltas, in order
    assert "".join(deltas) == stream.text
    assert "count one two three" in stream.text
    assert stream.finish_reason == "stop"
    assert stream.usage.total_tokens > 0
    assert stream.ttft_s is not None
    assert stream.latency_s is not None and stream.ttft_s <= stream.latency_s


def test_streaming_usage_matches_non_streaming(spin_mock):
    # Both paths must report the mock's known counts — groundwork for Phase 2
    # metering, where the gateway's records must match the backend's usage.
    client = _live_client(spin_mock())
    messages = [{"role": "user", "content": "metering check"}]
    non_streaming = client.chat(messages).usage
    stream = client.stream(messages)
    list(stream)
    assert stream.usage.total_tokens == non_streaming.total_tokens
    assert stream.usage.prompt_tokens == non_streaming.prompt_tokens
    assert stream.usage.completion_tokens == non_streaming.completion_tokens


def test_stream_retries_before_first_delta(spin_mock):
    # The injected 429 happens at response-status time, i.e. before any byte
    # of the body was yielded — so the stream must transparently retry.
    base_url = spin_mock(fail_first_n=1, fail_first_n_status=429)
    client = _live_client(base_url, max_retries=3)
    stream = client.stream([{"role": "user", "content": "stream retry"}])
    deltas = list(stream)
    assert "stream retry" in stream.text
    assert stream.usage.total_tokens > 0
    assert len(deltas) > 1


def test_mid_stream_failure_is_not_retried_after_delivery():
    calls = {"n": 0}

    def sse_lines():
        calls["n"] += 1
        yield f"data: {json.dumps(chunk_payload({'content': 'Hello'}))}\n\n".encode()
        raise httpx.ReadError("connection reset mid-stream")

    def handler(request):
        return httpx.Response(200, content=sse_lines())

    client = make_client(handler)
    stream = client.stream([{"role": "user", "content": "hi"}])
    delivered: list[str] = []
    with pytest.raises(LLMTransportError):
        for delta in stream:
            delivered.append(delta)
    assert delivered == ["Hello"]  # first delta reached the caller
    assert calls["n"] == 1  # and nothing was retried afterwards


