#!/bin/bash
# Prepare offline by default. Live execution is explicit and detached by default.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
python="$project_dir/.venv/bin/python"
output="$project_dir/results/single_worker_timing_20261214_v1"
command="${1:---check}"
if [[ "$#" -gt 0 ]]; then shift; fi
case "$command" in
  --prepare)
    exec "$python" -u -m experiments.single_worker_timing prepare --output "$output" "$@"
    ;;
  --check|--report)
    exec "$python" -u -m experiments.single_worker_timing "${command#--}" --output "$output" "$@"
    ;;
  --funding-confirmed)
    # Usage: bash experiments/run_single_worker_timing.sh --funding-confirmed --budget-usd-per-method 5
    exec "$python" -u -m experiments.single_worker_timing detach --output "$output" --funding-confirmed "$@"
    ;;
  --foreground)
    exec /usr/bin/caffeinate -is "$python" -u -m experiments.single_worker_timing run --output "$output" "$@"
    ;;
  *)
    echo 'Usage: bash experiments/run_single_worker_timing.sh --prepare|--check|--report'
    echo '       bash experiments/run_single_worker_timing.sh --funding-confirmed --budget-usd-per-method USD'
    echo '       bash experiments/run_single_worker_timing.sh --foreground --funding-confirmed --budget-usd-per-method USD'
    exit 2
    ;;
esac
