#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$#" != 2 || "${1:-}" != "--funding-confirmed" || "${2:-}" != "--confirm-exact-failed-request-replacement" ]]; then
  echo "Usage: bash experiments/run_six_parallel.sh --funding-confirmed --confirm-exact-failed-request-replacement"
  echo "Launches six methods within original cumulative budgets; replaces only the historical slots in the prepared plan."
  exit 2
fi
output="results/parallel_sample_580_20261211_v6"
# The run command verifies the complete packet under caffeinate before authorizing.
# Python loads OPENAI_API_KEY from the project .env; never shell-source credentials.
exec caffeinate -is .venv/bin/python -u -m experiments.parallel_sample_580 run \
  --output "$output" --funding-confirmed --confirm-exact-failed-request-replacement
