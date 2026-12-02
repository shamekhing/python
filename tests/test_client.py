"""Tests for the Phase 1 LLM client (README task 1.7).

WHY TWO LAYERS?
---------------
1. Unit tests with httpx.MockTransport (in-memory, no sockets, injectable
   sleep): they pin the RETRY POLICY precisely — which statuses retry, which
   never do, what delay is chosen, what headers are sent. Deterministic and
   instant because `sleep` is replaced by a recorder (a list.append).
2. Integration tests against a REAL mock backend server on 127.0.0.1 (the
   `spin_mock` fixture in tests/conftest.py): they prove the client works
   against actual HTTP — real chunked SSE, real status codes, real
   connection handling — which an in-memory transport cannot fully exercise.

Every behaviour the plan demands (task 1.7) appears below: success, 429 then
success, 500 then success, persistent failure raising a clear error,
streaming order, and usage capture.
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
    """A minimal but complete OpenAI chat.completion body for handler stubs."""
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
    """A minimal OpenAI chat.completion.chunk body for streaming stubs."""
    return {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def make_client(handler, **kwargs) -> LLMClient:
    """An LLMClient wired to an in-memory httpx.MockTransport.

    sleep defaults to a no-op so retry tests run instantly; individual tests
    pass a recorder (list.append) when they want to assert on the delays.
    The api_key is deliberately a distinctive string so the "key never
    leaks" tests can search for it verbatim.
    """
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
    # Fail-fast contract: constructing a client without the three required
    # env vars must raise IMMEDIATELY (not on the first request), and the
    # error must NAME each missing variable so the fix is obvious.
    # monkeypatch removes the vars only for this test, leaving the real
    # environment untouched for every other test.
    for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(LLMConfigError) as excinfo:
        LLMClient()
    message = str(excinfo.value)
    assert "LLM_BASE_URL" in message and "LLM_API_KEY" in message and "LLM_MODEL" in message


def test_masked_key_never_reveals_the_value():
    # masked_key is the ONLY sanctioned way to display a key (debug output).
    # It must never contain the full secret — here we assert the distinctive
    # test key does not survive into the masked form.
    client = LLMClient(base_url="http://x/v1", api_key="super-secret-key-value", model="m")
    assert "super-secret-key-value" not in client.masked_key


# --- retry policy via MockTransport (task 1.4) ------------------------------


def test_no_retry_on_400():
    # The MOST important retry rule: a 400 means the REQUEST is wrong, so
    # retrying cannot help — it must raise LLMBadRequestError after exactly
    # ONE attempt, even with a generous retry budget configured.
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    client = make_client(handler, max_retries=3)
    with pytest.raises(LLMBadRequestError):
        client.chat([{"role": "user", "content": "x"}])
    assert calls["n"] == 1  # 4xx other than 429 must not be retried


def test_retry_after_header_is_honored():
    # On 429 the server's Retry-After must WIN over our own backoff formula
    # and be used verbatim (1.5s here, twice: one sleep per retry). The
    # raised LLMRateLimitError must also carry the value so callers can
    # honour it even after giving up. The recorder-list `sleep` makes the
    # delays observable without actually waiting.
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
    # With no Retry-After, the delay must come from OUR formula: the ceiling
    # doubles per attempt (base 0.5 -> 0.5, 1.0, ...) and the chosen delay is
    # uniform(ceiling/2, ceiling) — "equal jitter". The recorder asserts the
    # exact bounds per attempt, proving both the exponential growth and the
    # jitter. With max_retries=2 the handler is called 3 times in total.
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
    # The happy retry path: a transient 503 on attempt 1 must be retried
    # (not raised), and the successful attempt 2 must produce a normal
    # ChatResult. calls==2 pins that exactly ONE retry happened.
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
    # Connection-level failures (DNS, refused, timeouts) are retried too —
    # here the server never comes up, so after the budget we get a typed
    # LLMTransportError whose message states how many attempts were made.
    def handler(request):
        raise httpx.ConnectError("connection refused")

    client = make_client(handler, max_retries=1, sleep=lambda _s: None)
    with pytest.raises(LLMTransportError) as excinfo:
        client.chat([{"role": "user", "content": "x"}])
    assert "attempt(s)" in str(excinfo.value)


def test_request_sends_auth_and_request_id_headers():
    # Wire-format check: Bearer auth (vLLM's VLLM_API_KEY expects exactly
    # this) and an X-Request-ID that comes back to us — the correlation id
    # the whole platform uses to follow one request across log files.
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
    # Security invariant: retry warnings are the most log-churn-prone lines,
    # so if the key leaks anywhere it would be there. A capture handler
    # collects every formatted message during a failing (429) call, and we
    # assert the distinctive key string appears in NONE of them.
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
        logger.removeHandler(capture)  # never leak the handler into other tests
    assert records, "expected retry log lines"
    assert all("super-secret-key-value" not in line for line in records)


# --- integration tests against the mock backend over TCP (task 1.7) ---------


def _live_client(base_url: str, **kwargs) -> LLMClient:
    """A client pointed at a REAL spinning mock server.

    Tiny backoff values keep retry tests fast (the retry itself is still
    exercised end to end over a real socket, just with ~10ms pauses).
    """
    kwargs.setdefault("backoff_base", 0.01)
    kwargs.setdefault("backoff_cap", 0.05)
    return LLMClient(base_url=base_url, api_key="test-key-not-logged", model="mock-model", **kwargs)


def test_chat_success_returns_text_usage_and_latency(spin_mock):
    # The basic happy path over REAL HTTP: text echoes the prompt, usage is
    # a sane triple, latency is measured, ttft is None (a non-streaming
    # response has no first-token event), and a request id exists.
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
    # The mock's deterministic hook fails the FIRST request with 429; the
    # client must transparently retry and return a normal result. This is
    # the plan's "injected 429 case" acceptance criterion, over real HTTP.
    base_url = spin_mock(fail_first_n=1, fail_first_n_status=429)
    client = _live_client(base_url, max_retries=3)
    result = client.chat([{"role": "user", "content": "retry me"}])
    assert "retry me" in result.text


def test_500_then_success_via_retry(spin_mock):
    # Same as above but for the 500 (server-error) retry path.
    base_url = spin_mock(fail_first_n=1, fail_first_n_status=500)
    client = _live_client(base_url, max_retries=3)
    result = client.chat([{"role": "user", "content": "retry me too"}])
    assert "retry me too" in result.text


def test_persistent_429_raises_clear_error_after_budget(spin_mock):
    # Rate 1.0 = every attempt fails: after exhausting max_retries the
    # client must raise LLMRateLimitError with a message naming BOTH the
    # status and the attempt count (actionable, not a bare traceback).
    base_url = spin_mock(error_rate_429=1.0)
    client = _live_client(base_url, max_retries=2)
    with pytest.raises(LLMRateLimitError) as excinfo:
        client.chat([{"role": "user", "content": "always limited"}])
    assert "429" in str(excinfo.value)
    assert "attempt(s)" in str(excinfo.value)


def test_streaming_order_done_and_usage_capture(spin_mock):
    # Streaming over real HTTP: multiple deltas arrive IN ORDER, their
    # concatenation equals the recorded full text, the stream ends with
    # finish_reason "stop", usage is captured from the final chunk, and
    # TTFT is measured and <= total latency.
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
    # Both paths must report the mock's known counts. This is groundwork for
    # Phase 2 metering: the gateway's usage records must match the backend's
    # numbers in either mode, so the two modes must agree here first.
    client = _live_client(spin_mock())
    messages = [{"role": "user", "content": "metering check"}]
    non_streaming = client.chat(messages).usage
    stream = client.stream(messages)
    list(stream)
    assert stream.usage.total_tokens == non_streaming.total_tokens
    assert stream.usage.prompt_tokens == non_streaming.prompt_tokens
    assert stream.usage.completion_tokens == non_streaming.completion_tokens


def test_stream_retries_before_first_delta(spin_mock):
    # The streaming retry rule, exercised over real HTTP: the injected 429
    # happens at response-STATUS time — before any byte of the body was
    # yielded — so the client must transparently retry and deliver a full,
    # correct stream (nothing partial, nothing duplicated).
    base_url = spin_mock(fail_first_n=1, fail_first_n_status=429)
    client = _live_client(base_url, max_retries=3)
    stream = client.stream([{"role": "user", "content": "stream retry"}])
    deltas = list(stream)
    assert "stream retry" in stream.text
    assert stream.usage.total_tokens > 0
    assert len(deltas) > 1


def test_mid_stream_failure_is_not_retried_after_delivery():
    # The other half of the streaming rule: once a delta has been DELIVERED
    # to the caller, a failure must propagate (LLMTransportError), NOT be
    # retried — a replay would duplicate text the caller already showed.
    # The fake backend yields one delta then drops the connection; we assert
    # the caller received exactly that delta and the handler was hit exactly
    # once (zero retries).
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


