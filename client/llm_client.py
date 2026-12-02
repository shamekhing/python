"""Robust client for OpenAI-compatible /v1/chat/completions endpoints (Phase 1).

Design decisions where two reasonable choices existed (task 1.2):
- httpx instead of the official `openai` SDK: the backend is self-hosted vLLM
  (OpenAI-compatible, not OpenAI); owning retry/timeout/SSE handling keeps the
  dependency surface tiny and the behavior explicit and testable.
- Synchronous API: simplest correct thing for scripts and tests; the Phase 2
  gateway will use httpx's async API directly for streaming relay.
- Streaming retry rule (task 1.4): retries cover the request and the response
  status — everything before the first body byte/delta reaches the caller.
  Once a delta has been yielded, errors propagate; a partial answer is never
  replayed transparently.
- Streaming usage (task 1.5): stream_options.include_usage is always requested;
  if the server omits usage, result.usage stays unset — never guessed.

Configuration (task 1.1): LLM_BASE_URL, LLM_API_KEY, LLM_MODEL from the
environment (plus optional LLM_CONNECT_TIMEOUT / LLM_READ_TIMEOUT /
LLM_MAX_RETRIES). Missing required values fail fast at construction. The key
is never logged; `masked_key` is the only safe representation.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import httpx

try:  # optional convenience: read a local .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional
    pass

logger = logging.getLogger("aiat.client")

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

DEFAULT_CONNECT_TIMEOUT_S = 5.0
DEFAULT_READ_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_BASE_S = 0.5
DEFAULT_BACKOFF_CAP_S = 8.0
DEFAULT_MAX_ELAPSED_S = 30.0
DEFAULT_RETRY_AFTER_CAP_S = 60.0


class LLMConfigError(RuntimeError):
    """Missing or invalid configuration. Messages never contain the API key."""


class LLMError(RuntimeError):
    """Base class for chat request failures."""

    def __init__(self, message: str, *, status: int | None = None, request_id: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.request_id = request_id


class LLMBadRequestError(LLMError):
    """Non-retryable 4xx rejection (400/404 and other client errors)."""


class LLMAuthError(LLMError):
    """401/403 — key or permissions are wrong; retrying cannot help."""


class LLMRateLimitError(LLMError):
    """429 — optionally carries the server's Retry-After in seconds."""

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class LLMServerError(LLMError):
    """5xx that kept failing until the retry budget ran out."""


class LLMTransportError(LLMError):
    """Connection/timeout failure that kept failing until retries ran out."""


@dataclass
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_api(cls, data: Mapping[str, Any] | None) -> "Usage":
        if not data:
            return cls()
        return cls(
            prompt_tokens=data.get("prompt_tokens"),
            completion_tokens=data.get("completion_tokens"),
            total_tokens=data.get("total_tokens"),
        )


@dataclass
class ChatResult:
    text: str
    usage: Usage
    model: str
    request_id: str | None
    latency_s: float
    ttft_s: float | None  # None for non-streaming calls (no first-token event)


class StreamResult:
    """Iterator over text deltas that also records timing and final usage.

    Usage: ``stream = client.stream(messages)`` then ``for delta in stream``.
    After exhaustion, ``stream.usage``, ``stream.ttft_s``, ``stream.latency_s``,
    ``stream.finish_reason`` and ``stream.text`` are populated. This satisfies
    the plan's "generator yielding text deltas that exposes final usage"
    without any global state.
    """

    def __init__(self) -> None:
        self.usage = Usage()
        self.ttft_s: float | None = None
        self.latency_s: float | None = None
        self.finish_reason: str | None = None
        self.text: str | None = None
        self.request_id: str | None = None
        self._iterator: Iterator[str] | None = None

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        if self._iterator is None:  # pragma: no cover - misuse guard
            raise RuntimeError("StreamResult was not initialized by LLMClient.stream()")
        return next(self._iterator)


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Parse a Retry-After header given in seconds.

    HTTP-date form is intentionally unsupported (returns None) — self-hosted
    vLLM and the mock send delta-seconds. Documented simplification.
    """
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _with_attempts(error: LLMError, attempts: int) -> LLMError:
    """Rebuild the same typed error with an attempts suffix for clear messages."""
    kwargs: dict[str, Any] = {"status": error.status, "request_id": error.request_id}
    if isinstance(error, LLMRateLimitError):
        kwargs["retry_after"] = error.retry_after
    return type(error)(f"{error} (gave up after {attempts} attempt(s))", **kwargs)


class LLMClient:
    """Small httpx client for an OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        *,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        max_retries: int | None = None,
        backoff_base: float = DEFAULT_BACKOFF_BASE_S,
        backoff_cap: float = DEFAULT_BACKOFF_CAP_S,
        max_elapsed_s: float = DEFAULT_MAX_ELAPSED_S,
        retry_after_cap_s: float = DEFAULT_RETRY_AFTER_CAP_S,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        env = os.environ
        self.base_url = (base_url if base_url is not None else env.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else env.get("LLM_API_KEY", "")
        self.model = model if model is not None else env.get("LLM_MODEL", "")
        missing = [
            name
            for name, value in (
                ("LLM_BASE_URL", self.base_url),
                ("LLM_API_KEY", self.api_key),
                ("LLM_MODEL", self.model),
            )
            if not value
        ]
        if missing:
            raise LLMConfigError(
                "Missing required environment variable(s): " + ", ".join(missing)
                + ". Copy .env.example to .env and set real values."
            )

        def _setting(arg: float | None, env_name: str, default: float) -> float:
            if arg is not None:
                return arg
            raw = env.get(env_name)
            return float(raw) if raw else default

        self.connect_timeout = _setting(connect_timeout, "LLM_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT_S)
        self.read_timeout = _setting(read_timeout, "LLM_READ_TIMEOUT", DEFAULT_READ_TIMEOUT_S)
        if max_retries is None:
            raw = env.get("LLM_MAX_RETRIES")
            self.max_retries = int(raw) if raw else DEFAULT_MAX_RETRIES
        else:
            self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.max_elapsed_s = max_elapsed_s
        self.retry_after_cap_s = retry_after_cap_s
        self._sleep = sleep

        if client is not None:  # test hook: caller-owned client
            self._client = client
            self._owns_client = False
        else:
            # Separate connect and read timeouts (task 1.3). For streaming, the
            # read timeout applies per read() call — between chunks — not to
            # the whole response body.
            self._client = httpx.Client(
                timeout=httpx.Timeout(
                    connect=self.connect_timeout,
                    read=self.read_timeout,
                    write=self.connect_timeout,
                    pool=self.connect_timeout,
                ),
                transport=transport,
            )
            self._owns_client = True

    # ------------------------------------------------------------------ API

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> ChatResult:
        """Non-streaming chat call. Returns text plus usage and timings."""
        payload = self._payload(list(messages), temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        response = self._send_with_retries(f"{self.base_url}/chat/completions", payload, request_id, stream=False)
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(
                f"Backend returned a non-JSON body (HTTP {response.status_code}).",
                status=response.status_code,
                request_id=request_id,
            ) from exc
        latency = time.perf_counter() - started
        choices = data.get("choices") or []
        message = (choices[0].get("message") if choices else None) or {}
        result = ChatResult(
            text=message.get("content") or "",
            usage=Usage.from_api(data.get("usage")),
            model=data.get("model") or self.model,
            request_id=response.headers.get("x-request-id") or request_id,
            latency_s=latency,
            ttft_s=None,
        )
        logger.info(
            "chat ok rid=%s model=%s latency=%.3fs prompt_tokens=%s completion_tokens=%s",
            result.request_id,
            result.model,
            latency,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
        )
        return result

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> StreamResult:
        """Streaming chat call.

        Yields text deltas as they arrive. Retries happen only while nothing
        has been yielded (they cover the connection and the response status);
        once deltas flow, errors propagate — a partial answer cannot be
        transparently replayed (task 1.4).
        """
        result = StreamResult()
        result._iterator = self._stream_gen(list(messages), temperature, max_tokens, top_p, result)
        return result

    def _stream_gen(
        self,
        messages: list[Mapping[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
        result: StreamResult,
    ) -> Iterator[str]:
        payload = self._payload(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        payload["stream"] = True
        # Ask for the final usage chunk ourselves (task 1.5); servers that do
        # not support it simply omit usage and the result stays unset.
        payload["stream_options"] = {"include_usage": True}
        request_id = uuid.uuid4().hex
        url = f"{self.base_url}/chat/completions"
        started = time.perf_counter()
        parts: list[str] = []

        response = self._send_with_retries(url, payload, request_id, stream=True)
        result.request_id = response.headers.get("x-request-id") or request_id
        try:
            for line in response.iter_lines():
                if not line or line.startswith(":"):
                    continue  # empty line or SSE keep-alive comment
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    logger.warning("skipping unparseable SSE data line (rid=%s)", request_id)
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if result.ttft_s is None:
                            result.ttft_s = time.perf_counter() - started
                        parts.append(content)
                        yield content
                    if choices[0].get("finish_reason"):
                        result.finish_reason = choices[0]["finish_reason"]
                if chunk.get("usage"):
                    result.usage = Usage.from_api(chunk["usage"])
        except httpx.TransportError as exc:
            # Mid-stream failure: no transparent retry after delivery (task 1.4).
            raise LLMTransportError(
                f"Stream interrupted after {len(parts)} delta(s): {exc}",
                status=None,
                request_id=request_id,
            ) from exc
        finally:
            response.close()
            result.latency_s = time.perf_counter() - started
            result.text = "".join(parts)
        logger.info(
            "stream ok rid=%s deltas=%d ttft=%s total=%.3fs prompt_tokens=%s completion_tokens=%s",
            request_id,
            len(parts),
            f"{result.ttft_s:.3f}s" if result.ttft_s is not None else "n/a",
            result.latency_s,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
        )

    # ------------------------------------------------------------ internals

    def _payload(
        self,
        messages: list[Mapping[str, Any]],
        *,
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        return payload

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    @property
    def masked_key(self) -> str:
        """Safe-to-display representation of the key (for logs and debugging)."""
        if not self.api_key:
            return "(none)"
        if len(self.api_key) <= 8:
            return "***"
        return f"***{self.api_key[-4:]}"

    def _send_with_retries(
        self, url: str, payload: dict[str, Any], request_id: str, *, stream: bool
    ) -> httpx.Response:
        """POST with bounded retries (task 1.4).

        Retries: 429, 500, 502, 503, 504 and connection/timeout errors.
        No retry: 400, 401, 403, 404 and any other 4xx.
        Delay: Retry-After (capped) when present, else exponential backoff
        with jitter. Total wall-clock budget: ``max_elapsed_s``.
        """
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            try:
                request = self._client.build_request(
                    "POST",
                    url,
                    json=payload,
                    headers={**self._headers(), "X-Request-ID": request_id},
                )
                response = self._client.send(request, stream=stream)
            except httpx.TransportError as exc:
                error: LLMError = LLMTransportError(
                    f"Connection to LLM backend failed: {exc}", status=None, request_id=request_id
                )
                delay = self._delay_for(attempt, None)
                if self._give_up(attempt, started, delay):
                    raise _with_attempts(error, attempt) from exc
                self._log_retry(request_id, attempt, delay, f"transport error ({type(exc).__name__})")
                self._sleep(delay)
                continue

            if response.status_code < 400:
                if attempt > 1:
                    logger.info("rid=%s ok after %d attempt(s)", request_id, attempt)
                return response

            error = self._error_for_status(response, request_id)
            if response.status_code not in RETRYABLE_STATUS:
                response.close()
                raise error
            delay = self._delay_for(attempt, parse_retry_after(response.headers))
            response.close()
            if self._give_up(attempt, started, delay):
                raise _with_attempts(error, attempt)
            self._log_retry(request_id, attempt, delay, f"HTTP {response.status_code}")
            self._sleep(delay)

    def _give_up(self, attempt: int, started: float, delay: float) -> bool:
        """Stop when the attempt budget or the wall-clock budget is spent."""
        if attempt > self.max_retries:
            return True
        return (time.monotonic() - started) + delay > self.max_elapsed_s

    def _delay_for(self, attempt: int, retry_after: float | None) -> float:
        """Retry-After wins (capped); otherwise exponential backoff with jitter."""
        if retry_after is not None:
            return min(retry_after, self.retry_after_cap_s)
        ceiling = min(self.backoff_cap, self.backoff_base * (2 ** (attempt - 1)))
        return random.uniform(ceiling * 0.5, ceiling)

    def _log_retry(self, request_id: str, attempt: int, delay: float, reason: str) -> None:
        logger.warning("rid=%s retrying attempt=%d in %.2fs (%s)", request_id, attempt, delay, reason)

    def _error_for_status(self, response: httpx.Response, request_id: str) -> LLMError:
        """Map an error response to a typed exception; never includes the key."""
        status = response.status_code
        message = f"HTTP {status}"
        try:
            body = response.read()
            data = json.loads(body) if body else {}
            detail = data.get("error", {}).get("message") if isinstance(data, dict) else None
            if detail:
                message = str(detail)
        except (ValueError, AttributeError):
            pass
        if status == 429:
            return LLMRateLimitError(
                f"Rate limited by backend (HTTP 429): {message}",
                status=429,
                request_id=request_id,
                retry_after=parse_retry_after(response.headers),
            )
        if status in (401, 403):
            return LLMAuthError(
                f"Authentication failed (HTTP {status}): {message}", status=status, request_id=request_id
            )
        if 400 <= status < 500:
            return LLMBadRequestError(
                f"Request rejected (HTTP {status}): {message}", status=status, request_id=request_id
            )
        return LLMServerError(
            f"Backend error (HTTP {status}): {message}", status=status, request_id=request_id
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()



