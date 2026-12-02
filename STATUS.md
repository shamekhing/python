# AI:AT Platform — Build Status

This repository implements the build plan in [`README`](./README) (no extension; **that file is the plan of record and is never edited**). This `STATUS.md` — created as `README.md` for task 0.1 and renamed at the owner's request so that only the plan file keeps the "README" name (see `docs/decisions/0004`) — is the working status page: it carries the evidence-label definitions and a status table that is updated as phases complete.

One line of honesty up front: all automated tests in this repo run against the **mock backend** (`MOCK`). The real vLLM backends live on a separate GPU server; every server-dependent step ships as an exact runbook in [`backend/README.md`](backend/README.md) and is labelled accordingly until it is re-run there.

## Documentation map (read in this order to understand the build)

1. [`README`](./README) — the build plan (never edited; note: truncated after Phase 10, appendices missing).
2. [`docs/workflow.md`](docs/workflow.md) — from setup to running code: repo map, day-to-day commands, request-flow diagrams, troubleshooting.
3. [`docs/phases/phase-0/`](docs/phases/phase-0/README.md) and [`docs/phases/phase-1/`](docs/phases/phase-1/README.md) — per-phase deep dives: what was built, every design choice with its why, how to run, what is proven vs deferred.
4. [`docs/decisions/`](docs/decisions/) — ADR-style records: `0001` backend choice, `0002` httpx client, `0003` mock design, `0004` repo/docs/ignore layout.
5. [`docs/environment.md`](docs/environment.md) — measured facts about both machines.
6. The code itself — fully commented; every module docstring explains why the file exists and how it works.

## Evidence labels

| Label | Meaning |
|---|---|
| `READ` | You read the documentation or paper. |
| `UNDERSTOOD` | You can explain it without notes. |
| `IMPLEMENTED` | You built it and it ran once. |
| `TESTED` | Automated tests or a defined evaluation cover it. |
| `MEASURED` | You collected numbers and recorded how. |
| `DEPLOYED-LOCAL` | It runs in a local container or local cluster. |
| `DESIGN ONLY` | Written or drawn but never executed. |
| `MOCK` | A stand-in component that imitates a real one. |
| `INTERVIEW-READY` | Explained aloud, with trade-offs and limits. |

Rule: `DESIGN ONLY` and `MOCK` items must be called that in the interview.

## Status

| Phase / task | Item | Label(s) | Notes |
|---|---|---|---|
| 0.1 | Repo scaffold: `.gitignore`, this status file | IMPLEMENTED | env files, caches, sqlite, load-test CSVs ignored; personal `docs/` stays ignored, platform docs re-included |
| 0.2 | Python environment (`.venv` + pinned deps) | IMPLEMENTED | Python 3.14.4; platform deps pinned in `requirements.txt` (deviation recorded below) |
| 0.3 | `docs/environment.md` | MEASURED | build machine measured 2026-12-02; GPU-server profile transcribed from personal docs (labelled as such) |
| 0.4 | `docs/decisions/0001-backend.md` | IMPLEMENTED | real vLLM for demos + MOCK for tests/K8s, per the plan's recommendation |
| 0.5 | `backend/README.md` vLLM runbook | DESIGN ONLY | exact commands transcribed from validated personal docs; secrets replaced with placeholders; re-run on the GPU server pending |
| 0.6 | Mock backend (`backend/mock_backend/`) | MOCK, TESTED | OpenAI-compatible chat completions (stream + non-stream), usage, latency/error knobs; pytest green |
| 1.1–1.6 | `client/llm_client.py` | IMPLEMENTED, TESTED | httpx, env fail-fast, split timeouts, retries + jitter + Retry-After, SSE streaming, TTFT/token capture |
| 1.7 | Client tests (`tests/test_client.py`) | TESTED | success, 429→success, 500→success, persistent 429, no-retry on 400, stream order, usage capture |
| docs | Phase deep-dives (`docs/phases/`), decision records 0002–0004, workflow guide (`docs/workflow.md`), fully commented code | IMPLEMENTED | the build is explainable without external help |
| 0/1 acceptance | Real-vLLM curls + live streamed demo | DESIGN ONLY | runs on the GPU server; steps recorded in `backend/README.md` |

## Deviations from the plan (recorded honestly)

1. `README` (the plan) is truncated after Phase 10 — its listed Appendices A–E are missing from the file. The status table here serves as the working checklist instead.
2. `requirements.txt` already contained notebook dependencies when this build started. Platform deps are appended (pinned) instead of starting from an empty file.
3. `docs/` contains personal notes (some containing credentials) and is git-ignored. Only the platform-doc paths re-included in `.gitignore` are committed; those files are authored fresh for this build and contain no secrets.
4. This build machine has an RTX 4050 Laptop (6 GB) and no Podman/kind/kubectl. Real vLLM, the observability stack, and the Kubernetes phases run on the GPU server via runbooks; everything Python-side is built and tested here against the mock.
5. Task 0.1 asked for a `README.md` status page; it was renamed to `STATUS.md` at the owner's request so that only the plan file (`README`, no extension) carries that name. The plan file itself is never edited.
