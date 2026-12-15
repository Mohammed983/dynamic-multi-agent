#!/bin/bash
# One terminal command; no shell sourcing of .env and no Codex polling.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
exec caffeinate -is "$project_dir/.venv/bin/python" -u \
  "$project_dir/experiments/timing_then_accuracy.py" run \
  --pipeline "$project_dir/results/timing_then_accuracy_20261213_v1" "$@"
