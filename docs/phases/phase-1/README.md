# Phase 1 — LLM client (deep dive)

Purpose: everything needed to understand, run and DEFEND Phase 1 without
external context. Labels: `IMPLEMENTED` + `TESTED` (tests vs the mock); the
live-streamed demo against real vLLM is `DESIGN ONLY` until run on the GPU
server.

## 1. What this phase delivers, task by task

| Task | Deliverable | Where in `client/llm_client.py` |
|---|---|---|
| 1.1 | Config from env, fail fast, key never logged | `LLMClient.__init__`, `masked_key` |
| 1.2 | Chat call returning text + usage | `chat()` |
| 1.3 | Separate connect/read timeouts | `httpx.Timeout(connect=..., read=...)` in `__init__` |
| 1.4 | Retries: statuses, backoff+jitter, Retry-After, budgets, streaming rule | `_send_with_retries`, `_give_up`, `_delay_for` |
| 1.5 | SSE parsing, `[DONE]`, deltas, `include_usage` | `_stream_gen` |
| 1.6 | Request id, latency, TTFT, tokens — logged AND returned | every call site + `ChatResult`/`StreamResult` |
| 1.7 | Tests: success, 429→success, 500→success, persistent failure, stream order, usage | `tests/test_client.py` |

## 2. The API in ten lines

```python
from client.llm_client import LLMClient

client = LLMClient()                     # reads LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
result = client.chat([{"role": "user", "content": "hi"}], max_tokens=64)
result.text, result.usage, result.latency_s, result.ttft_s

stream = client.stream([{"role": "user", "content": "hi"}])
for delta in stream:                     # plain text pieces, as they arrive
    print(delta, end="", flush=True)
stream.usage, stream.ttft_s, stream.latency_s, stream.finish_reason, stream.text
```

## 3. Non-streaming request lifecycle

1. `chat()` builds the payload — optional sampling params are OMITTED when
   unset (some OpenAI-compatible servers reject explicit nulls).
2. A client-generated request id (`uuid4`) is attached as `X-Request-ID`.
3. `_send_with_retries` POSTs. On success (< 400) the JSON is parsed; a
   non-JSON 200 becomes a typed `LLMError` (broken backend, not a traceback).
4. The response's `choices[0].message.content` and `usage` are wrapped into
   `ChatResult`; `latency_s` spans the whole call; `ttft_s` is `None`
   (a non-streaming response has no first-token event).
5. One INFO log line carries rid, model, latency, token counts.

## 4. Streaming request lifecycle (the part interviewers probe)

The wire format is Server-Sent Events:

```text
data: {"id":"...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"...","choices":[{"delta":{"content":"Mock "},...}]}
data: {"...","choices":[{"delta":{"content":"reply "},...}]}
...                                                          (one per token-ish chunk)
data: {"...","choices":[{"delta":{},"finish_reason":"stop"}]}
data: {"...","choices":[],"usage":{"prompt_tokens":6,...}}   (only because include_usage)
data: [DONE]
```

`_stream_gen` walks it line by line: skip blanks and `:`-comments, strip the
`data:` prefix, stop at `[DONE]`, parse each JSON chunk, yield every
non-empty `delta.content` to the caller, record TTFT at the first content
delta, capture `finish_reason` and the final usage-only chunk (`choices ==
[]`). The response is always `close()`d (in a `finally`), so connections
return to the pool even on early exit.

## 5. Retry policy deep dive

| Rule | Value | Why |
|---|---|---|
| Retried statuses | 429, 500, 502, 503, 504 | rate limiting + classic transient failures |
| Never retried | 400, 401, 403, 404, other 4xx | the request/key is wrong; retrying cannot fix it and just multiplies load |
| Transport errors | retried | DNS/refused/connect-timeouts are the classic transient case |
| Delay | `Retry-After` if present (capped 60 s), else backoff | the server's hint beats our guess |
| Backoff shape | ceiling doubles per attempt (0.5 s → 8 s cap); sleep ~ uniform(ceiling/2, ceiling) | "equal jitter": avoids thundering herd AND avoids ~0 delays hammering the server |
| Attempt budget | `max_retries=2` extra attempts | bounded work |
| Time budget | `max_elapsed_s=30` wall clock | callers must not hang forever; the PENDING delay is included in the check so we never sleep past the deadline |
| Clocks | `time.monotonic()` for budgets | immune to NTP/clock jumps |

**The streaming rule** (task 1.4): retries cover connection + response
status — everything before the first delta is yielded. Once a delta has been
delivered, an error propagates (`LLMTransportError`): the caller may already
have shown the earlier text, so a transparent replay would duplicate output.
Both halves have dedicated tests.

## 6. Design decisions where two choices were reasonable

- **httpx, not the `openai` SDK** — self-hosted vLLM is OpenAI-compatible,
  not OpenAI; owning ~150 lines of retry/SSE code keeps every decision
  visible and testable. Full trade-off table: `docs/decisions/0002`.
- **Synchronous now, async at the gateway** — the client is a caller;
  concurrency belongs to the Phase 2 relay, which will use `httpx.AsyncClient`.
- **`StreamResult` object, not a bare generator** — a generator has nowhere
  to put the final usage; the object yields plain strings (familiar loop)
  and exposes `usage/ttft/latency/finish_reason/text` after exhaustion.
- **Typed error hierarchy** — 429 vs 401 vs 400 vs 5xx demand different
  human responses; one generic error would push branching to every caller.
- **Usage is never estimated client-side** — `None` means "the server did
  not say"; estimating in the client would silently corrupt metering later.
- **`mask_key` shows the last 4 chars only** — enough to tell keys apart,
  never enough to reuse one; log lines never print even that.

## 7. Test strategy: two layers, and why both exist

`tests/test_client.py` (17 tests) + `tests/conftest.py`:

- **Layer 1 — `httpx.MockTransport` unit tests** (in-memory, injectable
  `sleep`): pin the retry POLICY exactly — no-retry on 400 (exactly one
  request), Retry-After used verbatim, backoff bounds per attempt
  (0.25–0.5 s then 0.5–1.0 s with base 0.5), 503-then-success, transport
  error typing, auth + request-id headers, and the key never appearing in
  any log record. Deterministic and instant because sleep is a recorder.
- **Layer 2 — real server over TCP** (`spin_mock` fixture starts uvicorn in
  a background thread on an ephemeral 127.0.0.1 port): proves the client
  works against actual HTTP — chunked SSE, real status codes, real
  connection handling. The mock's deterministic `MOCK_FAIL_FIRST_N` hook is
  what makes "429 then success" reproducible over the wire.

Why both: MockTransport cannot exercise sockets/timeouts/framing; a live
server alone cannot assert exact delay values. Together they cover both.

## 8. How to run (the three commands + tests)

```bash
cp .env.example .env                    # 1) configure (LLM_BASE_URL/KEY/MODEL)
.venv/bin/python -m backend.mock_backend.app   # 2) start a backend
.venv/bin/python -m client.cli chat "Say hello"   # 3a) non-streaming
.venv/bin/python -m client.cli stream "Count to five"  # 3b) streaming
./scripts/run_checks.sh                 # the test suite (27 tests)
```

Against real vLLM: change `.env` to `http://127.0.0.1:8002/v1` +
`gemma:latest` (or the Qwen runbook) after starting it on the GPU server —
no code changes; that is the point of the env-driven configuration.

## 9. What the client deliberately does NOT do (Phase 1 scope)

- No tool/function calling; no `/v1/responses` (Qwen's Responses API —
  documented in `backend/README.md`); no async API (arrives with the Phase 2
  gateway); no retries after the first delivered delta (by design, tested);
  no token estimation (backend `usage` is authoritative).

## 10. Interview one-liners for this phase

- **Why not just use the `openai` SDK?** OpenAI-compatible ≠ OpenAI; owning
  the retry/timeout/SSE code (~150 lines) keeps the behaviour explicit,
  testable and explainable — and identical across mock and vLLM.
- **What does OpenAI-compatible actually mean?** Same endpoint paths, same
  request/response JSON, same SSE streaming format — not the same model
  behaviour or full parameter support.
- **How do you handle 429 properly?** Back off with jitter, honour
  `Retry-After`, cap attempts AND total time, never retry other 4xx, and
  never transparently retry a stream after partial delivery.
- **What is TTFT and why return it?** Time to first token — queueing plus
  prefill in one number; the Phase 3 load tests consume it per request.
- **Why is the read timeout not the total response time?** httpx read
  timeouts apply per read() — between chunks — so a long generation is fine
  as long as tokens keep flowing.
