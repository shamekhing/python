"""Robust client for OpenAI-compatible /v1/chat/completions endpoints (Phase 1).

LABEL: IMPLEMENTED + TESTED (see STATUS.md and docs/phases/phase-1/).

HOW A CALL FLOWS (the 30-second version)
----------------------------------------
chat():   build payload -> POST with bounded retries -> parse JSON response
          -> ChatResult(text, usage, latency, request_id)
stream(): build payload (+ stream_options.include_usage) -> POST with bounded
          retries in stream mode -> iterate SSE lines -> yield text deltas as
          they arrive -> StreamResult collects usage / TTFT / finish_reason
          while iterating and exposes them after the stream ends.

RETRY POLICY (README task 1.4) — the part interviewers probe
------------------------------------------------------------
Retried:       429, 500, 502, 503, 504 and transport errors (DNS failure,
               connection refused, timeouts while connecting).
Never retried: 400, 401, 403, 404 and any other 4xx — a bad request or a bad
               key will not fix itself; retrying just multiplies load.
Delay:         the server's Retry-After header when present (capped at
               retry_after_cap_s), otherwise exponential backoff with jitter:
               uniform(ceiling/2, ceiling) where the ceiling doubles per
               attempt (backoff_base, backoff_cap). Jitter prevents throttled
               clients from retrying in lockstep (thundering herd).
Budget:        max_retries EXTRA attempts AND a wall-clock budget
               (max_elapsed_s); whichever runs out first stops the retries.

STREAMING RULE (the subtle one)
-------------------------------
Retries cover the request and the response status — i.e. everything that
happens BEFORE the first body byte/delta reaches the caller. Once a delta has
been yielded, an error propagates instead of retrying: the caller may already
have displayed the earlier text, so a transparent replay would duplicate
output. Mid-stream failures raise LLMTransportError.

STREAMING USAGE (README task 1.5)
---------------------------------
The client always sends stream_options={"include_usage": True}. If the server
sends the final usage-only chunk, it populates stream.usage; if the server
omits it, usage stays unset — it is never estimated here (the backend's
tokenizer counts are the authoritative ones; the mock's word counts are an
approximation and are labelled as such).

CONFIGURATION (README task 1.1)
-------------------------------
LLM_BASE_URL, LLM_API_KEY, LLM_MODEL are required; LLM_CONNECT_TIMEOUT,
LLM_READ_TIMEOUT and LLM_MAX_RETRIES are optional overrides. Missing required
values raise LLMConfigError at construction (fail fast, naming the missing
variables — never the key). A local .env file is loaded via python-dotenv
when that package is installed; it stays optional on purpose.
"""

# Lazy annotation evaluation keeps `int | None` hints and forward references
# ("Usage", "LLMClient") simple and dependency-free.
from __future__ import annotations

import json     # parsing SSE payloads and OpenAI-style error bodies
import logging  # one logger, namespace "aiat.client"; never logs the key
import os       # reading configuration from the environment
import random   # jitter for exponential backoff
import time     # perf_counter (reported latencies), monotonic (retry budgets)
import uuid     # client-generated request ids (X-Request-ID)

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import httpx  # the only runtime dependency besides the standard library

# Optional convenience: load a local .env into os.environ at import time.
# Wrapped in try/except so the client also works without python-dotenv.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional
    pass

# All client log lines go through this one logger. Tests attach a capture
# handler to it to prove the API key never appears in any message.
logger = logging.getLogger("aiat.client")

# Status codes worth retrying: rate limiting plus the classic transient 5xx.
# 501/505 etc. are deliberately absent — they signal protocol problems that
# retrying cannot fix.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

# Defaults, all overridable per constructor argument or per environment:
DEFAULT_CONNECT_TIMEOUT_S = 5.0   # TCP/TLS setup: fail fast (backend is local/LAN)
DEFAULT_READ_TIMEOUT_S = 120.0    # per read(): between SSE chunks, so this must
                                  # tolerate slow token generation, NOT bound
                                  # the total duration of a long response
DEFAULT_MAX_RETRIES = 2           # extra attempts after the first try
DEFAULT_BACKOFF_BASE_S = 0.5      # first backoff ceiling (seconds)
DEFAULT_BACKOFF_CAP_S = 8.0       # ceiling growth stops here
DEFAULT_MAX_ELAPSED_S = 30.0      # total wall-clock retry budget
DEFAULT_RETRY_AFTER_CAP_S = 60.0  # never sleep longer than this on 429


# ---------------------------------------------------------------------------
# Error taxonomy. WHY TYPED ERRORS?
# Callers need to react differently: 429 -> back off / reschedule; 401/403 ->
# stop and fix credentials; 400/404 -> fix the request; 5xx/transport ->
# maybe retry with backoff. One generic "RequestFailed" would push that
# branching onto every caller. All of them subclass LLMError so a caller can
# also catch everything at once, and all carry .status and .request_id for
# correlation with logs.
# ---------------------------------------------------------------------------


class LLMConfigError(RuntimeError):
    """Missing or invalid configuration, raised at client construction.

    Fail-fast on purpose: a typo'd environment should crash at startup, not
    on the 50th request of a demo. The message names the missing VARIABLES —
    it never includes the API key itself.
    """


class LLMError(RuntimeError):
    """Base class for chat request failures.

    Carries the HTTP status (when there was one) and the request id, so error
    handlers can log and aggregate without parsing message strings.
    """

    def __init__(self, message: str, *, status: int | None = None, request_id: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.request_id = request_id


class LLMBadRequestError(LLMError):
    """Non-retryable 4xx rejection (400/404 and other client errors).

    Raised immediately — the request itself is wrong (malformed body, unknown
    model name); sending the same request again produces the same answer.
    """


class LLMAuthError(LLMError):
    """401/403 — key or permissions are wrong; retrying cannot help.

    Deliberately its own type: "restart with backoff" is exactly the WRONG
    response to a bad credential; an operator needs to fix the key.
    """


class LLMRateLimitError(LLMError):
    """429 — optionally carries the server's Retry-After in seconds.

    Keeping `retry_after` on the exception lets a caller (e.g. a job queue in
    a later phase) honour the server's hint even when it decides to give up.
    """

    def __init__(self, message: str, *, retry_after: float | None = None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after = retry_after


class LLMServerError(LLMError):
    """5xx that kept failing until the retry budget ran out."""


class LLMTransportError(LLMError):
    """Connection/timeout failure that kept failing until retries ran out.

    Also raised for a mid-STREAM connection drop after deltas were already
    delivered — the one place where a retry is forbidden (see module docstring).
    """


# ---------------------------------------------------------------------------
# Result objects. WHY SMALL CLASSES instead of tuples?
# The plan asks for (text, usage, timings). A tuple with 4-6 fields is
# unreadable at call sites ("which position was TTFT again?"); named records
# are self-documenting and can grow without breaking every caller.
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    """Token accounting as reported by the backend.

    Every field is Optional: backends are allowed to omit `usage` (some do in
    streaming unless asked). The client NEVER invents numbers — None means
    "the server did not say".
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_api(cls, data: Mapping[str, Any] | None) -> "Usage":
        """Build from an API `usage` object; missing/empty -> all-None."""
        if not data:
            return cls()
        return cls(
            prompt_tokens=data.get("prompt_tokens"),
            completion_tokens=data.get("completion_tokens"),
            total_tokens=data.get("total_tokens"),
        )


@dataclass
class ChatResult:
    """Outcome of a non-streaming chat() call."""

    text: str
    usage: Usage
    model: str
    request_id: str | None
    latency_s: float
    ttft_s: float | None  # always None here: a non-streaming response has no
    #                       "first token" event. The field exists so load-test
    #                       code can treat both result shapes uniformly.


class StreamResult:
    """Iterator over text deltas that also records timing and final usage.

    WHY AN OBJECT, NOT A PLAIN GENERATOR?
    The plan wants a generator that "yields text deltas ... and exposes final
    usage". A bare generator has nowhere to PUT the usage once the loop ends.
    Options were: (a) yield tuples — ugly for the common `for delta in
    stream` case; (b) global state — no; (c) a tiny iterator object that
    yields plain strings and accumulates metadata as a side effect. (c) keeps
    the calling code clean:

        stream = client.stream(messages)
        for delta in stream:                # plain strings, as expected
            print(delta, end="")
        print(stream.usage, stream.ttft_s)  # populated AFTER exhaustion
    """

    def __init__(self) -> None:
        self.usage = Usage()
        self.ttft_s: float | None = None       # latency of the FIRST content delta
        self.latency_s: float | None = None    # whole stream duration
        self.finish_reason: str | None = None  # e.g. "stop", from the last chunk
        self.text: str | None = None           # concatenation of all deltas
        self.request_id: str | None = None
        self._iterator: Iterator[str] | None = None

    def __iter__(self) -> Iterator[str]:
        # Returning self makes one StreamResult single-use, which is correct:
        # an HTTP response body cannot be replayed.
        return self

    def __next__(self) -> str:
        if self._iterator is None:  # pragma: no cover - misuse guard
            raise RuntimeError("StreamResult was not initialized by LLMClient.stream()")
        return next(self._iterator)


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Parse a Retry-After header given in delta-seconds ("Retry-After: 30").

    WHY NOT HTTP-DATE FORM? RFC 7231 allows either seconds or a date; vLLM
    and the mock always send seconds, and date parsing adds timezone handling
    for a case we never see — a documented simplification (returns None
    instead of guessing).
    """
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _with_attempts(error: LLMError, attempts: int) -> LLMError:
    """Rebuild the same typed error with an attempts suffix for clear messages.

    "Rate limited by backend (HTTP 429): ... (gave up after 3 attempt(s))"
    tells the operator instantly whether this was one bad response or a
    sustained outage — without changing the exception type.
    """
    kwargs: dict[str, Any] = {"status": error.status, "request_id": error.request_id}
    if isinstance(error, LLMRateLimitError):
        kwargs["retry_after"] = error.retry_after
    return type(error)(f"{error} (gave up after {attempts} attempt(s))", **kwargs)


class LLMClient:
    """Small httpx client for an OpenAI-compatible chat-completions endpoint.

    One instance is meant to be REUSED for many requests (httpx pools
    connections per client); create it once, call chat()/stream() often.
    """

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
        # --- configuration: explicit argument > environment > error -------
        # Task 1.1: configuration lives in the environment so the same code
        # runs against the mock, Gemma or Qwen without edits. Explicit
        # arguments exist for tests and for embedding this client elsewhere.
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
            # Fail fast HERE, not on the first request: a misconfigured
            # client should crash at startup with the variable NAMES (the
            # key value itself never appears in any message).
            raise LLMConfigError(
                "Missing required environment variable(s): " + ", ".join(missing)
                + ". Copy .env.example to .env and set real values."
            )

        def _setting(arg: float | None, env_name: str, default: float) -> float:
            """Resolve one optional numeric setting: arg > env > default."""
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
        # Injectable sleep: tests pass a recorder / no-op so retry logic runs
        # instantly and the chosen delays become assertable values.
        self._sleep = sleep

        if client is not None:  # test hook: caller-owned client
            self._client = client
            self._owns_client = False
        else:
            # Separate connect and read timeouts (task 1.3):
            #   connect: TCP/TLS setup — fail fast (5s; the backend is local).
            #   read:    applies PER read() call. For a streaming response
            #            that means "between chunks", NOT for the whole body —
            #            a long generation can legally take minutes in total
            #            while never pausing 120s between two chunks.
            #   write/pool: reuse the connect value; irrelevant for these
            #            small POST bodies but set explicitly because
            #            httpx.Timeout has no scalar default.
            self._client = httpx.Client(
                timeout=httpx.Timeout(
                    connect=self.connect_timeout,
                    read=self.read_timeout,
                    write=self.connect_timeout,
                    pool=self.connect_timeout,
                ),
                transport=transport,  # test hook: httpx.MockTransport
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
        """Non-streaming chat call. Returns text plus usage and timings.

        The sampling parameters (temperature / max_tokens / top_p) are
        keyword-only and OMITTED from the request entirely when None —
        sending explicit nulls can trip stricter OpenAI-compatible servers.
        """
        payload = self._payload(list(messages), temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        # A client-generated request id, sent as X-Request-ID. If the backend
        # echoes one, we prefer the echoed value so the id in our logs
        # matches the id in the backend's logs (end-to-end correlation).
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        response = self._send_with_retries(f"{self.base_url}/chat/completions", payload, request_id, stream=False)
        try:
            data = response.json()
        except ValueError as exc:
            # A 200 with a non-JSON body is a broken backend, not a client
            # bug — raise a typed error instead of leaking a raw traceback.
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
            ttft_s=None,  # no first-token event exists in non-streaming mode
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
        transparently replayed (task 1.4). After exhaustion the StreamResult
        carries usage / ttft_s / latency_s / finish_reason / text.
        """
        result = StreamResult()
        # The generator does not run until first iterated (Python generators
        # are lazy) — merely calling stream() sends nothing over the wire.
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
        """The actual SSE pump. Runs lazily on first next().

        Protocol being parsed (Server-Sent Events, as spoken by OpenAI/vLLM):
            data: {"...chat.completion.chunk..."}\n\n   (one JSON per event)
            data: [DONE]\n\n                            (terminal sentinel)
        Lines starting with ':' are SSE comments (keep-alives) and are
        skipped; blank lines separate events and carry no payload here.
        """
        payload = self._payload(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p)
        payload["stream"] = True
        # Ask for the final usage chunk ourselves (task 1.5): many servers
        # omit usage in streaming unless asked. A server that ignores the
        # option simply never sends a usage chunk, and result.usage stays
        # empty — we never fabricate numbers.
        payload["stream_options"] = {"include_usage": True}
        request_id = uuid.uuid4().hex
        url = f"{self.base_url}/chat/completions"
        started = time.perf_counter()
        parts: list[str] = []

        # _send_with_retries covers connection + status code, i.e. everything
        # that can fail BEFORE the first body byte reaches the caller. This
        # one line is the whole streaming-retry rule in action.
        response = self._send_with_retries(url, payload, request_id, stream=True)
        result.request_id = response.headers.get("x-request-id") or request_id
        try:
            for line in response.iter_lines():
                if not line or line.startswith(":"):
                    continue  # empty line or SSE keep-alive comment
                if not line.startswith("data:"):
                    continue  # any other SSE field (event:/id:) — unused here
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break  # the sentinel ends the stream; nothing follows
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    # Tolerate a malformed line without killing the whole
                    # stream (keep-alive garbage, truncation at chunk edges).
                    logger.warning("skipping unparseable SSE data line (rid=%s)", request_id)
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        # TTFT = time to the FIRST content delta. This is the
                        # definition the Phase 3 load tests will use: it
                        # captures queueing + prefill as a single number.
                        if result.ttft_s is None:
                            result.ttft_s = time.perf_counter() - started
                        parts.append(content)
                        yield content  # <- the moment the caller receives text
                    if choices[0].get("finish_reason"):
                        result.finish_reason = choices[0]["finish_reason"]
                if chunk.get("usage"):
                    # The final usage-only chunk (empty choices) — store it.
                    result.usage = Usage.from_api(chunk["usage"])
        except httpx.TransportError as exc:
            # Mid-stream failure: NO transparent retry after delivery (the
            # caller may already have shown earlier deltas to a user). Wrap
            # into a typed error so callers can handle it uniformly.
            raise LLMTransportError(
                f"Stream interrupted after {len(parts)} delta(s): {exc}",
                status=None,
                request_id=request_id,
            ) from exc
        finally:
            # close() returns the connection to the pool even on early exit
            # or exception; without it, abandoned streams could leak sockets.
            response.close()
            # Whatever happened, the stream object ends up fully populated.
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
        """Build the request body; optional params are OMITTED when unset.

        Omitting (vs sending null) matters: some OpenAI-compatible servers
        reject explicit nulls for sampling params, and omission is what the
        official SDKs do too.
        """
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        return payload

    def _headers(self) -> dict[str, str]:
        """Per-request headers.

        Built per request (not baked into the httpx.Client) so tests using
        MockTransport can assert on exactly what went out — and so a future
        caller could vary keys per request if ever needed.
        """
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    @property
    def masked_key(self) -> str:
        """Safe-to-display representation of the key (for manual debugging).

        Shows only the last 4 characters of longer keys (enough to tell two
        keys apart, never enough to reuse one); keys <= 8 chars are fully
        masked. The client's own log lines never print even this — the
        property exists for explicit, human-initiated debugging.
        """
        if not self.api_key:
            return "(none)"
        if len(self.api_key) <= 8:
            return "***"
        return f"***{self.api_key[-4:]}"

    def _send_with_retries(
        self, url: str, payload: dict[str, Any], request_id: str, *, stream: bool
    ) -> httpx.Response:
        """POST with bounded retries (task 1.4) — the heart of the client.

        Semantics:
        - Retries: 429, 500, 502, 503, 504 (RETRYABLE_STATUS) and any
          httpx.TransportError (DNS failure, refused connection, timeouts).
        - No retry: 400/401/403/404 and all other 4xx — raised immediately.
        - Delay: Retry-After when the server sent one (capped at
          retry_after_cap_s), else exponential backoff with jitter.
        - Two budgets: max_retries EXTRA attempts, and max_elapsed_s of
          wall-clock time; whichever expires first ends the loop.
        - stream=True only changes HOW the response is delivered (headers
          first, body iterated later by the caller) — the retry decisions
          are identical, which is what makes "retry before the first byte"
          work for streaming too.
        """
        # time.monotonic() for the retry budget: immune to NTP/clock jumps,
        # unlike time.time(). (Reported latencies use perf_counter instead,
        # which is the higher-resolution monotonic clock.)
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1  # attempt 1 = the first try; max_retries counts RETRIES after it
            try:
                request = self._client.build_request(
                    "POST",
                    url,
                    json=payload,
                    headers={**self._headers(), "X-Request-ID": request_id},
                )
                response = self._client.send(request, stream=stream)
            except httpx.TransportError as exc:
                # No response at all (DNS, refused, connect timeout). Build
                # the typed error now, then either retry or give up with it.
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
                    # Visible in logs: "it worked, but only after a retry" —
                    # a useful signal when a backend is flapping.
                    logger.info("rid=%s ok after %d attempt(s)", request_id, attempt)
                return response

            error = self._error_for_status(response, request_id)
            if response.status_code not in RETRYABLE_STATUS:
                response.close()  # release the connection before raising
                raise error
            # Retryable status: compute the delay from the server's hint (if
            # any) BEFORE closing the response — the header can only be read
            # while the response object is still open.
            delay = self._delay_for(attempt, parse_retry_after(response.headers))
            response.close()
            if self._give_up(attempt, started, delay):
                raise _with_attempts(error, attempt)
            self._log_retry(request_id, attempt, delay, f"HTTP {response.status_code}")
            self._sleep(delay)

    def _give_up(self, attempt: int, started: float, delay: float) -> bool:
        """Stop when the attempt budget or the wall-clock budget is spent.

        The PENDING delay is included in the check, so we never sleep past
        the deadline only to discover afterwards that we cannot retry.
        """
        if attempt > self.max_retries:
            return True
        return (time.monotonic() - started) + delay > self.max_elapsed_s

    def _delay_for(self, attempt: int, retry_after: float | None) -> float:
        """Retry-After wins (capped); otherwise exponential backoff + jitter.

        Backoff shape: the ceiling doubles per attempt (base, 2*base, 4*base,
        ... capped at backoff_cap) and the sleep is uniform(ceiling/2,
        ceiling) — "equal jitter". Pure exponential without randomness makes
        every throttled client retry in lockstep (thundering herd); full
        jitter uniform(0, ceiling) can pick ~0 and hammer the server. Equal
        jitter is the standard compromise between the two.
        """
        if retry_after is not None:
            return min(retry_after, self.retry_after_cap_s)
        ceiling = min(self.backoff_cap, self.backoff_base * (2 ** (attempt - 1)))
        return random.uniform(ceiling * 0.5, ceiling)

    def _log_retry(self, request_id: str, attempt: int, delay: float, reason: str) -> None:
        """One warning per retry: who, which attempt, how long, and WHY."""
        logger.warning("rid=%s retrying attempt=%d in %.2fs (%s)", request_id, attempt, delay, reason)

    def _error_for_status(self, response: httpx.Response, request_id: str) -> LLMError:
        """Map an error response to a typed exception; never includes the key.

        The server's own error.message (OpenAI-style {"error": {...}}) is
        preferred so operators see the backend's reason ("model not found",
        "rate limit exceeded") rather than just a status code.
        """
        status = response.status_code
        message = f"HTTP {status}"
        try:
            body = response.read()  # safe even for stream=True responses
            data = json.loads(body) if body else {}
            detail = data.get("error", {}).get("message") if isinstance(data, dict) else None
            if detail:
                message = str(detail)
        except (ValueError, AttributeError):
            pass  # non-JSON or odd body: fall back to the generic message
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
        """Release the pooled connections — but only if we OWN the client
        (an injected test client belongs to its caller)."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()



