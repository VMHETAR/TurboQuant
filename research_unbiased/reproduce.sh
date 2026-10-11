#!/bin/bash
# One-command reproduction of every number in REPORT.md.
# Usage: bash research_unbiased/reproduce.sh   (CPU-only, ~15 min)
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-.venv/bin/python}"
"$PY" "$ROOT/research_unbiased/run_experiments.py"
"$PY" "$ROOT/research_unbiased/analyze.py"
