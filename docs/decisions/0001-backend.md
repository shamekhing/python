# Decision 0001 — Backend choice: real vLLM + mock backend

- Date: 2026-12-02
- Status: accepted
- Plan reference: `README` Phase 0, task 0.4

## Context

The platform needs an OpenAI-compatible `/v1/chat/completions` endpoint that returns token `usage`, supports streaming, and is reachable from tests, the client, and (later) Kubernetes. Two very different machines are involved: a 6 GB RTX 4050 laptop (this build machine) and a 96 GB RTX PRO 6000 GPU server that already runs vLLM in rootful Podman.

## Options considered

| Option | Verdict |
|---|---|
| Real vLLM (Gemma 4 26B NVFP4 / Qwen3.8 27B NVFP4) | Real metrics and demo value; needs the GPU server; heavy start; version-specific flags |
| Small model on vLLM locally | Still needs CUDA + Podman, neither available on this laptop |
| Mock OpenAI-compatible server (FastAPI) | Runs anywhere including `kind`, deterministic, fast; no real vLLM behavior — must be labelled `MOCK` |

## Decision

Follow the plan's recommendation: **build both.**

1. **Real vLLM** (existing, validated Podman deployments) is used for demos and real measurements, on the GPU server. Start commands are recorded in `backend/README.md` (transcribed from the personal docs, secrets replaced with placeholders, ports bound to loopback only).
2. **The mock backend** (`backend/mock_backend/`) is the backend for unit/integration tests, local development on this laptop, and later the Kubernetes cluster. It imitates the OpenAI chat completions API including SSE streaming, a `usage` object (approximate word-count tokens, documented), and configurable latency/error rates so retry and load-test behavior can be exercised deterministically.

## Consequences

- Every automated test in this repo is labelled `MOCK` + `TESTED`; claims about real vLLM behavior require the server runbook to be executed first and are labelled separately.
- The mock must keep the same response shape as vLLM's OpenAI server. Where the real backends differ (e.g. Qwen exposes the Responses API `/v1/responses`; the mock only implements chat completions), the difference is documented in `backend/README.md` rather than absorbed silently into the mock.
- The gateway (Phase 2) will be developed against the mock and only smoke-tested against real vLLM on the server.
