#!/bin/bash
# Resume the prepared accuracy continuation, then audit all six methods.
set -euo pipefail

if [[ "$#" != 1 || ( "${1:-}" != "--funding-confirmed" && "${1:-}" != "--check" ) ]]; then
  echo "Usage: bash experiments/run_remaining_sample_580.sh --funding-confirmed"
  echo "       bash experiments/run_remaining_sample_580.sh --check"
  exit 2
fi

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
output="$project_dir/results/parallel_sample_580_repaired_20261213_v1"
python="$project_dir/.venv/bin/python"
frozen_launch="$output/source/experiments/frozen_launch.py"

if [[ "$1" == "--check" ]]; then
  exec /usr/bin/caffeinate -is "$python" -u "$frozen_launch" \
    --output "$output" --module experiments.parallel_sample_580_offline -- \
    check --output "$output"
fi

# Keep generation, scoring and the final offline audit awake together.
# The existing capsule owns source/membership checks, funding and safe shutdown.
exec /usr/bin/caffeinate -is /bin/bash -s -- "$project_dir" <<'RUN'
set -euo pipefail
project_dir="$1"
cd "$project_dir"
output="$project_dir/results/parallel_sample_580_repaired_20261213_v1"
python="$project_dir/.venv/bin/python"
frozen_launch="$output/source/experiments/frozen_launch.py"

echo "Resuming DyTopo, G-Designer, DySCo and TodyComm with four workers each."
echo "Saved ST-EVO and AgentPrune results are retained. Logs: $output/<method>/run.log"
"$python" -u "$frozen_launch" \
  --output "$output" --module experiments.parallel_sample_580 -- \
  run --output "$output" --funding-confirmed --key-file "$project_dir/.env"

report="$output/completion_$(date -u +%Y%m%dT%H%M%SZ)_$$.json"
echo "Generation and scoring finished; checking all six methods."
"$python" -u "$frozen_launch" \
  --output "$output" --module experiments.parallel_sample_580_offline -- \
  audit-completion --output "$output" --report "$report"
"$python" - "$report" <<'PY'
import json
import sys
from pathlib import Path

report = Path(sys.argv[1])
if json.loads(report.read_text()).get('complete') is not True:
    raise SystemExit('Completion audit found missing or unscored questions: ' + str(report))
print('COMPLETE: all six methods have 580 saved and scored outcomes.')
print('Completion report: ' + str(report))
PY
RUN
