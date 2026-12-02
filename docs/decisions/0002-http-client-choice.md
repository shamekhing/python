# Decision 0002 — HTTP client: plain httpx, synchronous, with owned retry/SSE logic

- Date: 2026-12-02
- Status: accepted
- Plan reference: `README` Phase 1, tasks 1.2–1.5
- Code: `client/llm_client.py`

## Context

Phase 1 needs a small client for any OpenAI-compatible `/v1/chat/completions`
endpoint: the mock in this repo, Gemma on vLLM 0.26.0, Qwen on vLLM 0.30.0.
Two decisions had genuinely defensible alternatives.

### Library choice

| Option | Pros | Cons |
|---|---|---|
| Official `openai` SDK | Battle-tested, streaming helpers, built-in retries | Hides retry/timeout/SSE internals (hard to explain line-by-line, which this build values); tuned for OpenAI's cloud, not self-hosted vLLM; extra dependency |
| Plain `httpx` (chosen) | Tiny dependency surface; every retry/timeout/SSE decision is visible, testable and explainable; identical code path for mock and vLLM | We own the bugs — mitigated by 17 targeted tests |
| `requests` | Familiar | No real SSE streaming support; no async for Phase 2 |

### API style

| Option | Pros | Cons |
|---|---|---|
| Synchronous (chosen for Phase 1) | Simple, debuggable, ideal for scripts and tests | Cannot serve many concurrent streams — acceptable: the client is a *caller*, not the server |
| Async | Needed for concurrent relaying | More complex; arrives with the Phase 2 gateway, which relays streams with `httpx.AsyncClient` |

## Decision (and the exact rules it fixes)

1. `httpx.Client` with a split `httpx.Timeout(connect=5, read=120, ...)`.
   The **read timeout applies per `read()` call** — i.e. between SSE chunks —
   never to the whole response; that is the only correct semantic for streaming.
2. Retries live in `_send_with_retries`: 429/500/502/503/504 plus transport
   errors are retried; 400/401/403/404 and all other 4xx are raised
   immediately. `Retry-After` is honoured when present (capped at 60 s);
   otherwise exponential backoff with equal jitter
   (`uniform(ceiling/2, ceiling)`, base 0.5 s, cap 8 s). Two budgets bound the
   loop: `max_retries=2` extra attempts and `max_elapsed_s=30` wall clock.
3. Streaming: retries cover connection + response status only — everything
   before the first delta is yielded. Mid-stream failures raise
   `LLMTransportError`; a delivered partial answer is never replayed.
4. `stream_options.include_usage=True` is always requested; usage is never
   estimated client-side (the backend's tokenizer is authoritative).
5. Typed errors (`LLMConfigError`, `LLMAuthError`, `LLMBadRequestError`,
   `LLMRateLimitError` carrying `.retry_after`, `LLMServerError`,
   `LLMTransportError`) so callers branch on meaning, not string matching.

## Consequences

- Retry policy is unit-testable without sockets (`httpx.MockTransport` +
  injectable `sleep`) and integration-testable against the mock over TCP.
- The Phase 2 gateway will reuse these *decisions* (same retry table, same
  SSE rules) but re-implement them on `httpx.AsyncClient`, because a relay
  must be async; the sync client stays for scripts, RAG callers and tests.
- If a future need is SDK-only (structured-output helpers, uploads), that is
  an additive decision and does not reopen this one.
