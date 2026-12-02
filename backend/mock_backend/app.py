"""Mock OpenAI-compatible chat-completions server. Label: MOCK.

Purpose (README task 0.6): a tiny FastAPI app imitating the parts of vLLM's
OpenAI server that this platform depends on, so tests, the client, and later
Kubernetes can run without a GPU:

- POST /v1/chat/completions (non-streaming and SSE streaming)
- GET /health -> {"status": "ok"}
- configurable artificial latency and injected 429/500 errors

Deliberate simplifications, documented and not hidden:
- The reply text is deterministic; no model is involved.
- Token counts are APPROXIMATE word-count estimates (see estimate_tokens),
  not tokenizer output. They must never be quoted as real vLLM usage.
- Only the chat-completions surface is mocked (no /v1/responses, no tools).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def estimate_tokens(text: str) -> int:
    """Approximate token count by word count — DOCUMENTED APPROXIMATION.

    Real tokenizers split many words into several tokens, so this heuristic
    (~1.33 tokens per word, minimum 1) under- and over-counts depending on
    the text. It exists so tests and demos have plausible usage numbers.
    Never present these numbers as real tokenizer output.
    """
    return max(1, math.ceil(len(text.split()) * 1.33))


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal-style content parts
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            text = _message_text(message.get("content"))
            if text.strip():
                return text
    return ""


def build_reply(messages: list[dict[str, Any]], model: str, max_tokens: int | None) -> str:
    """Deterministic reply so tests can assert on exact content."""
    user_text = _last_user_text(messages).strip()
    reply = f"Mock reply from {model}: {user_text}" if user_text else f"Mock reply from {model}."
    if max_tokens is not None and max_tokens > 0:
        reply = " ".join(reply.split()[:max_tokens])
    return reply


def _error_body(status: int, message: str) -> JSONResponse:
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

    MOCK_LATENCY_MS           per-token artificial delay in milliseconds
    MOCK_ERROR_RATE_429/500   fraction 0.0-1.0 of requests that fail (random)
    MOCK_FAIL_FIRST_N         deterministic test hook: fail the first N requests
    MOCK_FAIL_FIRST_N_STATUS  status used by that hook (default 429)
    """
    latency_ms = _env_int("MOCK_LATENCY_MS", 0) if latency_ms is None else latency_ms
    error_rate_429 = _env_float("MOCK_ERROR_RATE_429", 0.0) if error_rate_429 is None else error_rate_429
    error_rate_500 = _env_float("MOCK_ERROR_RATE_500", 0.0) if error_rate_500 is None else error_rate_500
    fail_first_n = _env_int("MOCK_FAIL_FIRST_N", 0) if fail_first_n is None else fail_first_n
    fail_first_n_status = _env_int("MOCK_FAIL_FIRST_N_STATUS", 429) if fail_first_n_status is None else fail_first_n_status

    app = FastAPI(title="aiat-mock-backend", version="0.1.0")
    app.state.started = 0
    app.state.completed = 0
    app.state.disconnected = 0

    @app.get("/health")
    async def health() -> dict[str, str]:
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
        """Deterministic first-N failures first, then random rates."""
        if fail_first_n and app.state.started <= fail_first_n:
            return fail_first_n_status
        if error_rate_429 and random.random() < error_rate_429:
            return 429
        if error_rate_500 and random.random() < error_rate_500:
            return 500
        return None

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        app.state.started += 1
        body = await request.json()
        model = str(body.get("model") or "mock-model")
        messages = list(body.get("messages") or [])
        max_tokens = body.get("max_tokens")
        stream_options = body.get("stream_options") or {}

        status = _injected_status()
        if status is not None:
            return _error_body(status, f"Mock backend injected failure (HTTP {status}).")

        prompt_text = " ".join(_message_text(m.get("content")) for m in messages if isinstance(m, dict))
        reply = build_reply(messages, model, max_tokens if isinstance(max_tokens, int) else None)
        usage = {
            "prompt_tokens": estimate_tokens(prompt_text),
            "completion_tokens": estimate_tokens(reply),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]

        if body.get("stream"):
            return StreamingResponse(
                _sse_stream(request, model, reply, usage, bool(stream_options.get("include_usage"))),
                media_type="text/event-stream",
            )

        # Non-streaming: charge the artificial delay once per completion token
        # so load tests can simulate generation time.
        if latency_ms > 0:
            await asyncio.sleep(latency_ms * usage["completion_tokens"] / 1000)

        app.state.completed += 1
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
        completion_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        tokens = re.findall(r"\S+\s*", reply) or [""]

        def event(delta: dict[str, Any], finish: str | None = None, usage_payload: dict[str, int] | None = None) -> str:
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
            # First chunk carries the assistant role, mirroring the OpenAI API.
            yield event({"role": "assistant", "content": ""})
            for token in tokens:
                if latency_ms > 0:
                    await asyncio.sleep(latency_ms / 1000)
                if await request.is_disconnected():
                    app.state.disconnected += 1
                    return
                yield event({"content": token})
            yield event({}, "stop")  # terminal content chunk
            if include_usage:
                # Final usage-only chunk with an empty choices list, then [DONE].
                yield event({}, usage_payload=usage)
            yield "data: [DONE]\n\n"
            app.state.completed += 1
        except asyncio.CancelledError:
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

