#!/bin/bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
output="$project_dir/results/single_worker_timing_recovery_20261214_v2"
command="${1:---check}"
if [[ "$#" -gt 0 ]]; then shift; fi
case "$command" in
 --prepare|--check|--report)
  exec "$project_dir/.venv/bin/python" -u -m experiments.resume_single_worker_timing_v2 "${command#--}" --output "$output" "$@" ;;
 --funding-confirmed)
  exec "$project_dir/.venv/bin/python" -u -m experiments.resume_single_worker_timing_v2 detach --output "$output" --funding-confirmed "$@" ;;
 *) echo 'Use --check, --report, or --funding-confirmed --restart-interrupted-trial --budget-usd-per-method USD';exit 2 ;;
esac
