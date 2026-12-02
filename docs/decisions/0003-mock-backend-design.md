# Decision 0003 — Mock backend design: deterministic, knob-driven, contract-faithful

- Date: 2026-12-02
- Status: accepted
- Plan reference: `README` Phase 0, task 0.6
- Code: `backend/mock_backend/app.py`, `backend/mock_backend/Dockerfile`

## Context

Everything Python-side (tests, client, gateway, later a kind cluster) must run
without the GPU server. The mock must be trustworthy enough that tests against
it say something real about the system — which means it must copy the
CONTRACT (endpoints, response shapes, SSE framing, error bodies), not the
model behaviour.

## Choices and why

| Choice | Decision | Why |
|---|---|---|
| Framework | FastAPI + uvicorn | Same stack as the future gateway → shared patterns; in-process TestClient for cheap tests; async SSE for free |
| App construction | `create_app(**kwargs)` factory | Each test builds an isolated app with explicit knobs; a module-level `app` covers `uvicorn` / `python -m` use |
| Reply content | Deterministic: `Mock reply from <model>: <last user message>` | Tests assert exact content; demos never look nondeterministic |
| Token counts | `ceil(words * 1.33)`, minimum 1 — documented approximation | Plausible usage numbers without a tokenizer; never quoted as real usage |
| `max_tokens` | Truncate reply to N words | Approximate output cap, documented |
| Latency knob | `MOCK_LATENCY_MS` per token (streaming sleeps per chunk; non-streaming sleeps `latency × completion_tokens` once) | Matches the plan's "per-token delay"; lets load tests create realistic queueing |
| Error injection | Random rates `MOCK_ERROR_RATE_429/500` **plus** deterministic `MOCK_FAIL_FIRST_N[_STATUS]` | Random rates alone cannot produce "fail once, then succeed"; the hook makes retry tests reproducible |
| Failure placement | Before any work, before any latency | Mirrors real rate-limiters; keeps retry tests fast |
| Error bodies | OpenAI shape `{"error": {message, type, code}}` | The client's error parser (and official SDKs) read `error.message` |
| SSE framing | `data: {...}\n\n` chunks; assistant role on the first delta; terminal empty-delta chunk with `finish_reason:"stop"`; usage-only chunk (`choices: []`) when `include_usage`; final `data: [DONE]` | Byte-level parity with vLLM's OpenAI server; the gateway's strict add/strip-usage logic will depend on it |
| Disconnect handling | `await request.is_disconnected()` between chunks, plus a `CancelledError` counter | Phase 2 must prove "client gone → backend work stops"; `/stats` makes that assertable |
| `/stats` endpoint | Extra, mock-only | Not an OpenAI endpoint; pure test instrumentation |
| Dockerfile | `python:3.12-slim`, pinned deps, non-root UID 10001, `0.0.0.0` inside the container | Small image; no root in the container; internal `0.0.0.0` is correct — exposure is controlled by `-p 127.0.0.1:...` or the Kubernetes Service |

## Consequences

- The mock's contract is pinned by `tests/test_mock_backend.py`; changing any
  shape breaks tests before consumers.
- Known honest gaps (all labelled `MOCK`): no `/v1/responses` (Qwen-specific),
  no tool calls, no prompt-length-dependent behaviour, token counts are
  estimates.
