#!/bin/bash
# Explicit paid continuation, sequentially in the original output directories.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--confirm-exact-failed-request-replacement" || "$#" != 1 ]]; then
  echo "Usage: bash experiments/resume_empty_and_fully_connected.sh --confirm-exact-failed-request-replacement"
  echo "Authorizes paid continuation and one replacement per prepared failure under each original \$40 cap."
  exit 2
fi
for method in empty fully_connected; do
  recovery="results/baselines_sample_580/recovery_20261210_${method}_v1"
  if [[ ! -f "$recovery/recovery.json" ]]; then
    .venv/bin/python -m experiments.recover_baseline_sample prepare --method "$method" --output "$recovery"
  fi
  .venv/bin/python -u -m experiments.recover_baseline_sample run \
    --recovery "$recovery" --confirm-exact-failed-request-replacement \
    2>&1 | tee -a "results/baselines_sample_580/logs/${method}_recovery.log"
done
