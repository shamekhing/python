# Workflow — from setup to running code

This is the operator's guide for everything built so far (Phases 0–1):
one-time setup, day-to-day commands, what happens on the wire during a
request, and troubleshooting. Deep dives per phase live in
`docs/phases/phase-0/` and `docs/phases/phase-1/`; every design choice is
recorded in `docs/decisions/`.

## 1. Repo map (what exists after Phase 0 + 1)

```text
README                the build plan (source of truth, never edited)
STATUS.md             evidence labels + per-task status (was README.md, renamed)
.env.example          placeholders for every environment variable
requirements.txt      notebook deps (pre-existing) + pinned platform deps
pyproject.toml        pytest configuration (testpaths, pythonpath)
scripts/run_checks.sh the one command that runs all automated checks

backend/
  README.md           real-vLLM runbooks (Gemma :8002, Qwen :8004) + mock docs
  mock_backend/
    app.py            the MOCK OpenAI-compatible server (create_app factory)
    Dockerfile        slim, pinned, non-root image for the K8s phase
client/
  llm_client.py       the Phase 1 client (chat + stream + retries)
  cli.py              command-line smoke tool (chat / stream)
  README.md           three commands + behaviour reference
tests/
  conftest.py         spins REAL mock servers on ephemeral 127.0.0.1 ports
  test_mock_backend.py  10 tests pinning the mock's contract
  test_client.py      17 tests pinning the client's behaviour
docs/                 environment, decisions/, phases/, workflow.md
```

Directories are created only when a phase needs them (plan rule: empty
folders look like unfinished work).

## 2. One-time setup (already done on this machine)

```bash
python3 -m venv .venv                 # Python 3.14.4 here
.venv/bin/pip install -r requirements.txt
cp .env.example .env                  # then edit: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
```

`.env` is git-ignored; `.env.example` carries placeholders only. The client
loads `.env` automatically if python-dotenv is installed (it is), so exports
are optional.

## 3. Day-to-day: run the mock, call it, run the tests

```bash
# terminal 1 — the mock backend (MOCK label), binds 127.0.0.1:8100 only
.venv/bin/python -m backend.mock_backend.app

# terminal 2 — verify it live
curl -s http://127.0.0.1:8100/health
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"hi"}]}'
# streaming (curl -N shows the deltas arriving one by one):
curl -sN http://127.0.0.1:8100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"m","messages":[{"role":"user","content":"hello"}],"stream":true,"stream_options":{"include_usage":true}}'
curl -s http://127.0.0.1:8100/stats    # mock-only counters

# the client against the mock (or any OpenAI-compatible endpoint)
.venv/bin/python -m client.cli chat "Say hello"
.venv/bin/python -m client.cli stream "Count from one to five"

# all automated checks
./scripts/run_checks.sh               # = pytest tests/ -v (27 tests)
```

Real vLLM is NOT started from this machine — follow `backend/README.md` on
the GPU server (Gemma on 8002, Qwen on 8004), then point `.env` at
`http://127.0.0.1:8002/v1` with `LLM_MODEL=gemma:latest`.

## 4. What happens on one request (the flows to be able to draw)

### Non-streaming

```mermaid
sequenceDiagram
    participant C as Client (client.cli / your code)
    participant M as Mock backend (127.0.0.1:8100)
    C->>M: POST /v1/chat/completions {model, messages, X-Request-ID}
    Note over M: inject failure? -> OpenAI-style 429/500 error body
    M->>C: 200 JSON {id, choices[].message, usage{prompt,completion,total}}
    Note over C: parse -> ChatResult(text, usage, latency_s, ttft_s=None)
```

Step by step: payload built (unset params omitted) → POST with retries →
JSON parsed → `ChatResult` → one INFO log line (rid, latency, tokens).

### Streaming

```mermaid
sequenceDiagram
    participant C as Client
    participant M as Mock backend
    C->>M: POST /v1/chat/completions {stream:true, stream_options.include_usage:true}
    M-->>C: data: {"delta":{"role":"assistant"}}      (first chunk)
    loop per token chunk
        M-->>C: data: {"delta":{"content":"word "}}
        Note over C: first content delta -> TTFT recorded, delta yielded
    end
    M-->>C: data: {"delta":{},"finish_reason":"stop"}
    M-->>C: data: {"choices":[],"usage":{...}}        (because include_usage)
    M-->>C: data: [DONE]
    Note over C: StreamResult.usage / ttft_s / latency_s / text now populated
```

Retry interaction: a 429/500 at STATUS time (before any `data:` line) is
retried transparently — the caller sees only the final, complete stream. A
drop AFTER deltas were delivered raises `LLMTransportError`; no replay.

### Where usage flows next (Phase 2 preview — no code yet)

The gateway will sit between callers and the backend: it authenticates a
tenant key, applies per-tenant rate limits and a daily token quota, relays
the stream, captures the same usage chunk the client captures today, and
writes one usage row per request (tenant, tokens, latency, TTFT, status,
`estimated` flag). Everything built here — exact usage semantics on both
modes, typed errors, `Retry-After` handling, disconnect counters — exists
so that metering can be proven correct, not guessed.

## 5. What runs where

| Concern | This laptop | GPU server |
|---|---|---|
| Mock backend, client, tests | runs here | n/a |
| Real vLLM (Gemma :8002 / Qwen :8004) | n/a | runbook in `backend/README.md` |
| Observability stack, Kubernetes | n/a | later-phase runbooks |
| Ground rule | nothing binds beyond 127.0.0.1 | publish `-p 127.0.0.1:PORT:8000` |

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `LLMConfigError: Missing ... LLM_BASE_URL` | env not set / `.env` missing | `cp .env.example .env` and fill it in |
| `Address already in use` on 8100 | a mock is already running | use another port: `MOCK_PORT=8101 .venv/bin/python -m backend.mock_backend.app` |
| `404` from the backend | wrong model name | use the exact served name (`gemma:latest`, `beast:small`, `mock-model`) |
| New file under `docs/` invisible to git | `docs/*` ignore (fail-safe) | add an explicit negation line in `.gitignore` (decision 0004) |
| Streaming prints one big block | output buffering | the CLI already uses `flush=True`; if you write your own loop, do the same |
| Client raises `LLMRateLimitError (gave up after N attempt(s))` | backend kept answering 429 | expected under sustained limiting; inspect `retry_after` on the exception |

## 7. Glossary

- **OpenAI-compatible** — same endpoint paths, request/response JSON and SSE
  streaming format; NOT the same model behaviour or full parameter support.
- **SSE (Server-Sent Events)** — `data: <payload>\n\n` events over one HTTP
  response; OpenAI chat streaming ends with `data: [DONE]`.
- **TTFT** — time to first token: queueing + prefill in one number.
- **`include_usage`** — streaming option that makes the server send one
  final usage-only chunk (`choices: []`) before `[DONE]`.
- **`Retry-After`** — server hint (seconds) for when to retry a 429/503.
- **Equal jitter** — random delay in `[ceiling/2, ceiling]` for backoff:
  avoids retry storms without ~0-second retries.
- **Evidence labels** — `MOCK`, `TESTED`, `DESIGN ONLY`, ... — the honesty
  vocabulary of this build (see `STATUS.md`).
