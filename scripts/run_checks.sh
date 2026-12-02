#!/usr/bin/env bash
# Run the automated checks for the AI:AT platform (Phase 0 onwards).
# Usage: ./scripts/run_checks.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

echo "== pytest =="
"$PY" -m pytest tests/ -v
