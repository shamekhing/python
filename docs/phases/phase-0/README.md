# Phase 0 — Repo, environment, backend (deep dive)

Purpose of this document: everything needed to understand, run and DEFEND
Phase 0 without any external context — what was built, why each choice was
made, how to run it, what is proven and what is not. Labels below are the
plan's evidence labels (`README` §2).

## 1. What this phase delivers, task by task

| Task | Deliverable | Label | Where |
|---|---|---|---|
| 0.1 | Repo scaffold: `.gitignore`, status page | IMPLEMENTED | `.gitignore`, `STATUS.md` (created as README.md, renamed — `docs/decisions/0004`) |
| 0.2 | Python environment, pinned dependencies | IMPLEMENTED | `.venv` (Python 3.14.4), `requirements.txt` |
| 0.3 | Environment record for both machines | MEASURED / transcribed | `docs/environment.md` |
| 0.4 | Backend decision (real vLLM + mock) | IMPLEMENTED | `docs/decisions/0001-backend.md` |
| 0.5 | Real-vLLM start runbooks | DESIGN ONLY (until run on the server) | `backend/README.md` |
| 0.6 | Mock OpenAI-compatible backend + tests | MOCK + TESTED | `backend/mock_backend/`, `tests/test_mock_backend.py` |

## 2. The two-machine reality (why this phase is shaped the way it is)

| | Build machine (this laptop) | GPU server (inference host) |
|---|---|---|
| GPU | RTX 4050 Laptop, 6 GB | RTX PRO 6000 Blackwell Max-Q, 96 GB |
| Driver / CUDA | 595.99.02 / CUDA 13.2 | 580.95.05 / CUDA 13.0 (from personal docs) |
| Containers | none installed | rootful Podman, GPU pinned by UUID |
| Role in the build | all Python code, all tests | real vLLM demos + measurements |

Consequence (recorded in `docs/decisions/0001`): build and test everything
against the MOCK here; run the real thing on the server from exact runbooks.
This is also the plan's own recommendation (task 0.4: "use real vLLM for
demos and the mock for tests and Kubernetes. Build both.").

## 3. `.gitignore` — the docs/ subtlety (task 0.1)

The repo predates this build; its `docs/` folder holds personal notes, some
with real credentials. Two requirements are in tension: ground rule 7 (no
secrets in Git) and the plan's requirement that docs under `docs/` be
COMMITTED (environment, decisions, architecture, measurements, references).

Solution (full rationale in `docs/decisions/0004`): ignore the direct
children with `docs/*`, then re-include only the platform-doc paths
(`!docs/decisions/`, `!docs/phases/`, `!docs/environment.md`, ...). Two
reasons this shape is correct:

- With a bare `docs/` rule, Git excludes the whole directory and CANNOT
  re-include anything beneath it — the negations would silently not work.
- With `docs/*`, anything new in `docs/` is ignored BY DEFAULT (fail-safe
  direction: a stray personal note cannot leak into a commit by accident;
  a new platform-doc path must be added to the negation list consciously).

Every un-ignored path was screened before committing: only files authored
fresh for this build are tracked, and they contain placeholders, never real
keys (the personal docs contain a real `VLLM_API_KEY` value and stay ignored).

Other task-0.1 additions: `.env` / `.env.*` + `!.env.example`,
`.pytest_cache/`, `*.sqlite`, `models/`, `data/private/`,
`loadtest/results/*.csv` — each exists to keep a specific future artefact
(usage DB, downloaded weights, load-run CSVs) out of Git by construction.

## 4. Dependencies (task 0.2)

Pinned after install on Python 3.14.4: fastapi 0.165.0, uvicorn 0.55.0,
httpx 0.29.0, pytest 9.2.0, python-dotenv 1.2.4. Recorded deviation: the
plan says "start with an empty requirements.txt", but the file already
existed with notebook dependencies — platform deps are appended (with a
comment) instead of rewriting history. Pinning happens per phase, once the
phase works, exactly as the plan asks.

## 5. The mock backend — every knob and why (task 0.6)

Full table with alternatives: `docs/decisions/0003`. The short version:

| Knob / feature | What it does | Why it exists |
|---|---|---|
| `MOCK_LATENCY_MS` | per-token delay; streaming sleeps per chunk, non-streaming sleeps `latency × completion_tokens` once | the plan asks for per-token latency so load tests can create observable queueing |
| `MOCK_ERROR_RATE_429/500` | random fraction of requests that fail (tests use 0.0/1.0 only) | exercises the client's retry paths against "a flaky backend" |
| `MOCK_FAIL_FIRST_N[_STATUS]` | deterministic: the first N requests fail with the given status, then all succeed | random rates cannot produce "fail once, then succeed"; this hook makes retry tests reproducible |
| `stream_options.include_usage` | when true, a final usage-only chunk (`choices: []`) is emitted before `[DONE]` | exactly vLLM/OpenAI behaviour; the client and the future gateway capture usage this way |
| `/stats` | counters: started / completed / disconnected | mock-only test instrumentation — lets Phase 2 PROVE that a disconnecting client cancelled backend work |
| word-count tokens | `ceil(words × 1.33)`, min 1, documented | plausible usage numbers without a tokenizer; never quoted as real |

Design choices worth being able to defend:
- **`create_app()` factory** — tests get isolated apps with explicit knobs;
  the module-level `app` serves `uvicorn` / `python -m` use.
- **Failures inject before any work** — mirrors real rate-limiters and keeps
  retry tests fast.
- **OpenAI-style error bodies** — the client (and official SDKs) parse
  `error.message`; a mock returning bare text would train wrong habits.
- **Dockerfile** — slim base, pinned deps, non-root UID, and `0.0.0.0` inside
  the container is CORRECT (exposure is controlled by the `-p 127.0.0.1:...`
  publish side or the Kubernetes Service, not by the process binding).

## 6. How to run everything (acceptance evidence)

```bash
.venv/bin/python -m backend.mock_backend.app      # 127.0.0.1:8100
curl -s http://127.0.0.1:8100/health              # {"status":"ok"}
./scripts/run_checks.sh                           # all tests, 27 passing
```

The two server acceptance checks (`curl /v1/models` listing the served name,
`curl /v1/chat/completions` returning `usage`) are recorded verbatim in
`backend/README.md` — they run on the GPU server; until then they stay
`DESIGN ONLY` in the status table, and the existing vLLM deployments are
labelled as the operator's prior, validated work (not re-verified from here).

## 7. Pitfalls hit during this phase (honest log)

- A test file was initially written without its import header; the first
  pytest run caught it immediately — evidence that "never skip the
  acceptance check" works.
- Starlette's TestClient emits a deprecation warning about httpx — cosmetic,
  noted, no action taken (it does not affect behaviour).
- The `-p 8002:8000` publish line in the personal docs exposes vLLM to the
  LAN; the runbooks here deliberately use `-p 127.0.0.1:8002:8000` (the one
  documented deviation, per ground rule 8).

## 8. Interview one-liners for this phase

- **Why pin GPUs by UUID?** Indices can change across reboots or when devices
  are added; a UUID is stable. (Straight from your validated Podman docs.)
- **Why does a gateway need `usage`?** Cost scales with tokens, and request
  sizes vary by orders of magnitude — quota and billing need per-request
  token truth from the serving stack, not estimates.
- **Why is a mock legitimate?** It replicates the CONTRACT (shapes, SSE
  framing, status codes, error bodies), not the model; it is labelled `MOCK`
  everywhere and is never presented as the real system.
- **Why bind to 127.0.0.1?** The model is a valuable, unauthenticated-by-
  default service; loopback publishing keeps it off the network until a
  deliberate exposure decision (with auth) is made.
