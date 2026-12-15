#!/bin/bash
# Resume the locked 580-question run, preserving completed calls and held charges.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" != "--confirm-exact-failed-request-replacement" || "$#" != 1 ]]; then
  echo "Usage: bash experiments/resume_static_sparse.sh --confirm-exact-failed-request-replacement"
  echo "Authorizes paid continuation and one exact failed-request replacement under the original \$40 cap."
  exit 2
fi
# The baseline runner loads OPENAI_API_KEY from the project .env when needed.

recovery="results/baselines_sample_580/recovery_20261211_static_sparse_v1"
if [[ ! -f "$recovery/recovery.json" ]]; then
  .venv/bin/python -m experiments.recover_baseline_sample prepare \
    --method static_sparse --output "$recovery"
fi
mkdir -p results/baselines_sample_580/logs
caffeinate -is .venv/bin/python -u -m experiments.recover_baseline_sample run \
  --recovery "$recovery" --confirm-exact-failed-request-replacement \
  2>&1 | tee -a results/baselines_sample_580/logs/static_sparse_recovery.log
