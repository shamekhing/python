# Decision 0004 — Repository layout, docs/ ignore strategy, status-file rename

- Date: 2026-12-02
- Status: accepted (rename on the owner's instruction)
- Plan reference: `README` Phase 0 tasks 0.1–0.3; ground rules 6–8

## Context

This repo mixes two worlds: pre-existing personal notes under `docs/` (some
containing real credentials, e.g. `docs/whisper_not/whisper.env`) and the new
platform build, which must commit architecture docs, decision records and
phase deep-dives. Ground rule 7 forbids secrets in Git; the plan requires
committed docs under `docs/`.

## Decisions

1. **`.gitignore` uses `docs/*` plus explicit negations**, not a bare `docs/`:
   with a bare `docs/`, Git excludes the whole directory and *cannot*
   re-include anything beneath it. `docs/*` ignores only the direct children,
   so negated paths (`!docs/decisions/`, `!docs/phases/`,
   `!docs/architecture/`, `!docs/theory/`, `!docs/interview/`,
   `!docs/environment.md`, `!docs/measurements.md`, `!docs/references.md`,
   `!docs/workflow.md`) become trackable while every other personal note —
   and everything inside it — stays excluded. Verified with `git check-ignore`
   before the first commit.
2. **Secrets screen before every docs commit**: only files authored fresh for
   this build are un-ignored, and they contain placeholders only
   (`GPU-<uuid-from-nvidia-smi -L>`, `<set-at-runtime>`).
3. **Other task-0.1 ignore additions**: `.env` / `.env.*` + `!.env.example`,
   `.pytest_cache/`, `*.sqlite` / `*.sqlite3`, `models/`, `data/private/`,
   `loadtest/results/*.csv`.
4. **Status file renamed `README.md` → `STATUS.md`** (owner instruction):
   only the plan file — `README`, no extension — keeps the "README" name, and
   it is never edited. Task 0.1's intent (a status page with the
   evidence-label table) is preserved; the rename is recorded here and in
   STATUS.md's deviation list.
5. **Documentation set for standalone understanding** (owner request: the
   build must be explainable without external help): `docs/phases/phase-0/`
   and `docs/phases/phase-1/` (deep dives: what, why, how to run, what is
   proven), `docs/workflow.md` (setup → running → request flows →
   troubleshooting), `docs/decisions/000N-*.md` (every choice with
   alternatives and consequences), and fully commented code.

## Consequences

- Anyone reading the repo can reconstruct both the system and the reasoning
  without the original working sessions.
- Personal notes stay private by construction, not by discipline.
- A new platform-doc path must be added to the negation list explicitly — a
  new file under `docs/` is ignored by default (the fail-safe direction).
