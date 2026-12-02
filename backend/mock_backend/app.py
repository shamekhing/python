"""Mock OpenAI-compatible chat-completions server.

LABEL: MOCK — this file imitates a real backend; it must be called a mock in
any demo or interview (ground rule: `MOCK` items are named as such).

WHY THIS FILE EXISTS (README task 0.6)
--------------------------------------
The real backends (vLLM serving Gemma 4 and Qwen3.8) run on a separate GPU
server — see backend/README.md for their exact start commands. This mock
speaks the same HTTP API so that everything Python-side (unit tests, the
Phase 1 client, the Phase 2 gateway, and later a Kubernetes cluster) can run
on any machine, with no GPU and no containers. The plan's own recommendation
(docs/decisions/0001-backend.md): real vLLM for demos, this mock for tests.

WHAT IT IMPLEMENTS
------------------
- POST /v1/chat/completions
    non-streaming: one JSON response in the OpenAI shape, incl. `usage`
    streaming:     Server-Sent Events, one `data: {...}` event per chunk,
                   ending with the sentinel line `data: [DONE]`
- GET  /health  -> {"status": "ok"}   (liveness-probe target for later phases)
- GET  /stats   -> request counters   (mock-ONLY test helper, not an OpenAI
                                       endpoint; used to assert, e.g., that a
                                       disconnecting client actually stopped
                                       the backend work)

DELIBERATE SIMPLIFICATIONS — documented, never hidden
-----------------------------------------------------
1. No model: the reply is a deterministic string built from the last user
   message, so tests can assert on exact content.
2. Token counts are APPROXIMATE word-count estimates (see estimate_tokens),
   NOT tokenizer output. Real tokenizers split words into sub-word tokens,
   so real vLLM usage will differ. Never quote mock usage as real usage.
3. Only chat-completions is mocked. The Qwen backend also exposes the
   Responses API (/v1/responses) — documented in backend/README.md; the mock
   intentionally does not implement it (see docs/decisions/0003-...).

RUN IT
------
    .venv/bin/python -m backend.mock_backend.app      # binds 127.0.0.1:8100

Configuration comes from MOCK_* environment variables (see .env.example), or
from explicit create_app(...) arguments — tests use the arguments so each
test gets an isolated, deterministic app regardless of the shell environment.
"""

# `from __future__ import annotations` makes type hints lazily evaluated, so
# `int | None` style unions and forward references work cleanly everywhere.
from __future__ import annotations

# asyncio: awaits (sleep / disconnect checks) — the mock is async so one
#          process can serve many slow, streaming clients concurrently.
import asyncio
import json    # serialise each SSE event payload
import math    # ceil() for the token-count heuristic
import os      # reading the MOCK_* environment variables
import random  # random error injection; tests only ever use rates 0.0 / 1.0
import re      # splitting the reply into "token" chunks, preserving whitespace
import time    # unix timestamps required by the OpenAI response shape
import uuid    # unique response ids (chatcmpl-mock-<hex>)

from typing import Any, AsyncIterator

# FastAPI: the web framework; Request: needed for is_disconnected() checks.
from fastapi import FastAPI, Request
# JSONResponse: error bodies with an explicit status code.
# StreamingResponse: wires an async generator to chunked HTTP output — this is
# what makes the SSE endpoint stream instead of buffering a whole body.
from fastapi.responses import JSONResponse, StreamingResponse


def _env_int(name: str, default: int) -> int:
    """Read an integer env var; fall back to `default` on absence OR on a
    non-numeric value (a misconfigured env must not crash the server)."""
    raw = os.environ.get(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Float twin of _env_int, for the error-rate knobs (0.0-1.0)."""
    raw = os.environ.get(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def estimate_tokens(text: str) -> int:
    """Approximate token count by word count — DOCUMENTED APPROXIMATION.

    WHY WORDS * 1.33?
    -----------------
    Real tokenizers (BPE / SentencePiece) split many English words into
    several sub-word tokens — a common rule of thumb is ~1.3-1.4 tokens per
    word for prose. This heuristic lands in that range so demos and tests
    get plausible usage numbers. It is NOT a tokenizer: code, compound words
    and non-Latin scripts will diverge badly from real counts.

    The max(1, ...) floor guarantees a non-zero count even for empty prompt
    text, so `usage` is always a sane triple (pinned by a test below).
    """
    return max(1, math.ceil(len(text.split()) * 1.33))


def _message_text(content: Any) -> str:
    """Flatten a message's `content` field to plain text.

    The OpenAI schema allows content to be either a plain string OR a list
    of parts ([{"type": "text", ...}, {"type": "image_url", ...}]) for
    multimodal requests. The mock understands only the text parts and joins
    them; image parts are ignored (the mock does no vision).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal-style content parts
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    """Return the most recent non-empty user message.

    A chat reply responds to the latest user turn — building the reply from
    it is what makes the deterministic reply CONTENT-BEARING ("Mock reply
    from <model>: <prompt>") instead of a constant string, and it lets tests
    assert the mock received the exact prompt that was sent.
    """
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            text = _message_text(message.get("content"))
            if text.strip():
                return text
    return ""


def build_reply(messages: list[dict[str, Any]], model: str, max_tokens: int | None) -> str:
    """Deterministic reply text for one request.

    Determinism matters twice: tests can assert on exact content, and a demo
    never shows the "same prompt, different answer" confusion of a real
    model. `max_tokens` is honoured approximately by cutting the reply at
    max_tokens WORDS — real servers cut at token boundaries; the difference
    is part of the documented approximation.
    """
    user_text = _last_user_text(messages).strip()
    reply = f"Mock reply from {model}: {user_text}" if user_text else f"Mock reply from {model}."
    if max_tokens is not None and max_tokens > 0:
        reply = " ".join(reply.split()[:max_tokens])
    return reply


def _error_body(status: int, message: str) -> JSONResponse:
    """OpenAI-style error body: {"error": {"message", "type", "code"}}.

    Shape parity matters: the Phase 1 client (LLMClient._error_for_status)
    and the official OpenAI SDKs both dig the human-readable reason out of
    error.message. The `type` strings ("rate_limit_exceeded", "server_error")
    mirror what OpenAI/vLLM return so downstream code can branch on them.
    """
    error_type = {429: "rate_limit_exceeded", 500: "server_error"}.get(status, "api_error")
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": error_type, "code": str(status)}},
    )


def create_app(
    latency_ms: int | None = None,
    error_rate_429: float | None = None,
    error_rate_500: float | None = None,
    fail_first_n: int | None = None,
    fail_first_n_status: int | None = None,
) -> FastAPI:
    """App factory; explicit arguments override the MOCK_* environment variables.

    WHY A FACTORY?  A module-level `app = create_app()` alone would freeze one
    configuration into the import: every test would share its counters and
    knobs, and tests could not pass explicit settings. The factory lets each
    caller (uvicorn for real use, tests for isolation) build a fresh app;
    the module-level `app` at the bottom covers the run-as-a-service case.

    Parameters / environment variables (arguments win):
        latency_ms          <- MOCK_LATENCY_MS           artificial per-token
                             delay in milliseconds (0 = instant; load tests
                             use it to create observable queueing)
        error_rate_429/500  <- MOCK_ERROR_RATE_429/500   fraction 0.0-1.0 of
                             requests that fail randomly (tests use only
                             0.0 / 1.0, which makes them deterministic)
        fail_first_n        <- MOCK_FAIL_FIRST_N         deterministic hook:
                             fail the FIRST N requests, then succeed forever.
                             Random rates alone cannot produce "fail once,
                             then succeed" reliably; this hook is what makes
                             the client's retry-then-succeed tests reproducible.
        fail_first_n_status <- MOCK_FAIL_FIRST_N_STATUS status for that hook
                             (429 to exercise rate-limit retry, 500 for
                             server-error retry)
    """
    latency_ms = _env_int("MOCK_LATENCY_MS", 0) if latency_ms is None else latency_ms
    error_rate_429 = _env_float("MOCK_ERROR_RATE_429", 0.0) if error_rate_429 is None else error_rate_429
    error_rate_500 = _env_float("MOCK_ERROR_RATE_500", 0.0) if error_rate_500 is None else error_rate_500
    fail_first_n = _env_int("MOCK_FAIL_FIRST_N", 0) if fail_first_n is None else fail_first_n
    fail_first_n_status = _env_int("MOCK_FAIL_FIRST_N_STATUS", 429) if fail_first_n_status is None else fail_first_n_status

    app = FastAPI(title="aiat-mock-backend", version="0.1.0")
    # Request counters on app.state (per-app-instance storage). The /stats
    # endpoint exposes them so tests can assert on server-side behaviour the
    # client cannot see — e.g. "a disconnecting client really stopped the
    # work" in the Phase 2 gateway tests.
    app.state.started = 0       # every request that reached the endpoint
    app.state.completed = 0     # requests whose response/stream finished fully
    app.state.disconnected = 0  # streams aborted early by the client

    @app.get("/health")
    async def health() -> dict[str, str]:
        # Deliberately trivial and side-effect-free: a liveness probe must
        # answer even when the "model" is overloaded.
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict[str, int]:
        """Mock-only helper for tests: request counters (not an OpenAI endpoint)."""
        return {
            "started": app.state.started,
            "completed": app.state.completed,
            "disconnected": app.state.disconnected,
        }

    def _injected_status() -> int | None:
        """Decide whether THIS request should fail, and with which status.

        Order is deliberate:
        1. fail_first_n FIRST — deterministic, so tests needing "fail once,
           then succeed" are reproducible regardless of the random rates;
        2. then the random 429/500 rates (each an independent coin flip).
        `app.state.started` was already incremented for this request, so the
        first-N hook counts the current attempt correctly.
        """
        if fail_first_n and app.state.started <= fail_first_n:
            return fail_first_n_status
        if error_rate_429 and random.random() < error_rate_429:
            return 429
        if error_rate_500 and random.random() < error_rate_500:
            return 500
        return None

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        # Count the attempt BEFORE anything else: each HTTP retry from the
        # client is a new request here, which is exactly what the
        # MOCK_FAIL_FIRST_N hook counts ("fail the first N attempts").
        app.state.started += 1
        body = await request.json()
        model = str(body.get("model") or "mock-model")
        messages = list(body.get("messages") or [])
        max_tokens = body.get("max_tokens")
        stream_options = body.get("stream_options") or {}

        # Inject failures BEFORE doing any work. This mirrors real servers,
        # where a rate limiter rejects a request before generation starts,
        # and it keeps retry tests fast (no latency is paid on failures).
        status = _injected_status()
        if status is not None:
            return _error_body(status, f"Mock backend injected failure (HTTP {status}).")

        # Token accounting (approximate!): prompt tokens cover the WHOLE
        # conversation (every message), completion tokens cover the reply —
        # matching how real servers count.
        prompt_text = " ".join(_message_text(m.get("content")) for m in messages if isinstance(m, dict))
        reply = build_reply(messages, model, max_tokens if isinstance(max_tokens, int) else None)
        usage = {
            "prompt_tokens": estimate_tokens(prompt_text),
            "completion_tokens": estimate_tokens(reply),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]

        # Streaming branch: hand the SSE generator to StreamingResponse and
        # return immediately — the chunks then flow asynchronously, which is
        # what makes this endpoint actually stream instead of buffering.
        if body.get("stream"):
            return StreamingResponse(
                _sse_stream(request, model, reply, usage, bool(stream_options.get("include_usage"))),
                media_type="text/event-stream",
            )

        # Non-streaming: charge the artificial delay once per completion
        # token, i.e. total delay ~= simulated generation time. That is what
        # makes MOCK_LATENCY_MS meaningful for load tests: slow "generation"
        # shows up as queueing and latency growth, like a real model.
        if latency_ms > 0:
            await asyncio.sleep(latency_ms * usage["completion_tokens"] / 1000)

        app.state.completed += 1
        # The OpenAI chat.completion response shape — every field matches
        # what vLLM's OpenAI server returns (see backend/README.md
        # "Assumptions about the OpenAI response format").
        return {
            "id": f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
            ],
            "usage": usage,
        }

    async def _sse_stream(
        request: Request, model: str, reply: str, usage: dict[str, int], include_usage: bool
    ) -> AsyncIterator[str]:
        """Generate the SSE body for one streaming completion.

        WIRE FORMAT (Server-Sent Events):
            data: <one JSON object>\n\n     per chunk
            data: [DONE]\n\n                final sentinel line (no JSON)
        Consumers (curl, httpx, the OpenAI SDKs, our Phase 1 client) parse
        exactly this framing, so it — not just the JSON — is the contract.
        """
        completion_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        # Split the reply into "token"-sized pieces. re.findall(r"\S+\s*")
        # keeps each word WITH its trailing whitespace, so concatenating all
        # deltas reproduces the reply byte-for-byte — the ordering tests in
        # tests/test_mock_backend.py and tests/test_client.py rely on that.
        # An empty reply still yields one empty chunk (never a zero-event stream).
        tokens = re.findall(r"\S+\s*", reply) or [""]

        def event(delta: dict[str, Any], finish: str | None = None, usage_payload: dict[str, int] | None = None) -> str:
            """Serialise one SSE event.

            Normal chunk: choices=[{index, delta, finish_reason}]
            Usage chunk:  choices=[] plus a top-level "usage" object — the
                          empty list is how consumers recognise it as the
                          accounting event rather than content.
            """
            payload: dict[str, Any] = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [] if usage_payload is not None else [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if usage_payload is not None:
                payload["usage"] = usage_payload
            return f"data: {json.dumps(payload)}\n\n"

        try:
            # First chunk carries the assistant role, mirroring the OpenAI
            # API (clients key role information off this first delta).
            yield event({"role": "assistant", "content": ""})
            for token in tokens:
                # MOCK_LATENCY_MS is a PER-TOKEN delay (per the plan) — the
                # knob load tests use to create observable, slow streams.
                if latency_ms > 0:
                    await asyncio.sleep(latency_ms / 1000)
                # Cooperative disconnect check: if the client went away, stop
                # generating. (Starlette also cancels this generator outright
                # when the connection drops — handled by CancelledError below;
                # the explicit check covers half-closed sockets where the
                # cancellation signal arrives late.)
                if await request.is_disconnected():
                    app.state.disconnected += 1
                    return
                yield event({"content": token})
            # Terminal content chunk: empty delta + finish_reason "stop" —
            # tells the consumer the answer is complete.
            yield event({}, "stop")
            if include_usage:
                # Final usage-only chunk (choices==[]) directly before [DONE] —
                # what stream_options.include_usage buys, and what the client
                # and gateway capture for token metering.
                yield event({}, usage_payload=usage)
            yield "data: [DONE]\n\n"
            app.state.completed += 1
        except asyncio.CancelledError:
            # The client disconnected and Starlette cancelled this generator.
            # Count it, then RE-RAISE: swallowing CancelledError breaks the
            # event loop's cancellation contract.
            app.state.disconnected += 1
            raise

    return app


app = create_app()


def main() -> None:
    import uvicorn

    host = os.environ.get("MOCK_HOST", "127.0.0.1")
    port = _env_int("MOCK_PORT", 8100)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()

