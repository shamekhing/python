# LLM client (Phase 1)

`client/llm_client.py` is a small, dependency-light client for any
OpenAI-compatible `POST /v1/chat/completions` endpoint: the mock backend in
this repo, or self-hosted vLLM. It uses plain **httpx** — not the `openai`
SDK — because the backend is self-hosted vLLM (OpenAI-compatible, but not
OpenAI), and owning the retry/timeout/SSE code keeps the behavior explicit,
tiny in dependencies, and fully testable.

## Three commands

```bash
# 1. Configure (then edit .env — .env.example holds placeholders only)
cp .env.example .env

# 2. Start a backend to talk to (mock here; see ../backend/README.md for vLLM)
.venv/bin/python -m backend.mock_backend.app

# 3. Call it (plus the test suite)
.venv/bin/python -m client.cli chat "Say hello in one sentence."
.venv/bin/python -m client.cli stream "Count from one to five."
.venv/bin/python -m pytest tests/test_client.py -v
```

## Configuration (task 1.1)

| Variable | Meaning | Default |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-compatible base URL, no trailing slash | required |
| `LLM_API_KEY` | Bearer token | required |
| `LLM_MODEL` | exact served model name (e.g. `gemma:latest`, `beast:small`) | required |
| `LLM_CONNECT_TIMEOUT` / `LLM_READ_TIMEOUT` | seconds | 5 / 120 |
| `LLM_MAX_RETRIES` | retry attempts after the first try | 2 |

Missing required variables raise `LLMConfigError` at construction (fail fast).
The key is never logged — `LLMClient.masked_key` is the only safe representation.

## Behavior

- **Timeouts:** separate connect and read timeouts. For streaming, the read
  timeout applies *between chunks* (per `read()`), not to the whole response.
- **Retries:** on 429/500/502/503/504 and connection/timeout errors. Never on
  400/401/403/404 — they will not fix themselves. Delay = `Retry-After`
  (capped at 60 s) when the server sends it, otherwise exponential backoff
  with jitter (0.5 s base, 8 s cap). Total wall-clock budget: 30 s.
- **Streaming (task 1.5):** SSE lines are parsed; blanks and keep-alive
  comments (`:`) are skipped; iteration stops at `data: [DONE]`.
  `stream_options.include_usage` is always requested; if the server sends the
  final usage chunk it populates `stream.usage`, otherwise usage stays unset
  (never guessed).
- **Retry rule for streams (task 1.4):** retries cover connection +
  response status — everything before the first delta is yielded. Once deltas
  flow, a failure raises `LLMTransportError`; a partial answer is never
  transparently re-sent.
- **Errors:** typed — `LLMRateLimitError` (carries `.retry_after`),
  `LLMAuthError`, `LLMBadRequestError`, `LLMServerError`,
  `LLMTransportError`; all are `LLMError` with `.status` and `.request_id`.
- **Observability (task 1.6):** every call logs a request ID (sent as
  `X-Request-ID`, echoed back when the server returns one), latency, time to
  first token, and token counts. TTFT is a first-class returned field:
  `ChatResult.ttft_s` (None for non-streaming) and `StreamResult.ttft_s`,
  because Phase 3 load tests consume it.

## API sketch

```python
from client.llm_client import LLMClient

client = LLMClient()  # reads the environment

result = client.chat([{"role": "user", "content": "hi"}], max_tokens=64)
print(result.text, result.usage, result.latency_s)

stream = client.stream([{"role": "user", "content": "hi"}])
for delta in stream:
    print(delta, end="", flush=True)
print(stream.usage, stream.ttft_s, stream.latency_s)
```

## Tested (`tests/test_client.py`, all against the mock)

Success + usage; 429 then success; 500 then success; persistent 429 raising a
clear error; no-retry on 400; Retry-After honored; exponential-backoff bounds;
streaming order + `[DONE]`; streaming usage matching non-streaming usage;
retry before the first delta; **no** retry after delivery; auth + request-ID
headers; the key never appearing in logs.

Not implemented (deliberate Phase 1 scope): tool calls, `/v1/responses`
(Qwen's Responses API — see `../backend/README.md`), an async API (arrives
with the Phase 2 gateway), and token estimation (the backend's `usage` is
authoritative).
