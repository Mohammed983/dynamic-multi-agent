#!/bin/bash
# Four workers per method; resume all accepted responses from the stopped run.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$#" != 1 || "${1:-}" != "--funding-confirmed" ]]; then
  echo "Usage: bash experiments/run_six_parallel_4_workers.sh --funding-confirmed"
  echo "Resumes the prepared four-worker continuation within the original dollar/call caps."
  exit 2
fi
exec caffeinate -is .venv/bin/python -u -m experiments.parallel_sample_580 run \
  --output results/parallel_sample_580_4_workers_20261211_v1 \
  --funding-confirmed --confirm-exact-failed-request-replacement
