#!/bin/bash
# Explicitly replace the one reviewed unanswered call, then finish DySCo only.
set -euo pipefail
if [[ "$#" != 2 || "$1" != "--funding-confirmed" || "$2" != "--confirm-exact-failed-request-replacement" ]]; then
  echo "Usage: bash experiments/resume_dysco_sample_580.sh --funding-confirmed --confirm-exact-failed-request-replacement"
  exit 2
fi
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
exec /usr/bin/caffeinate -is /bin/bash -s -- "$project_dir" <<'RUN'
set -euo pipefail
project_dir="$1"
cd "$project_dir"
output="$project_dir/results/dysco_accuracy_recovery_20261214_v1"
python="$project_dir/.venv/bin/python"
launcher="$output/source/experiments/frozen_launch.py"
"$python" -u "$launcher" --output "$output" --module experiments.parallel_sample_580 -- \
  run --output "$output" --funding-confirmed --confirm-exact-failed-request-replacement --key-file "$project_dir/.env"
report="$output/completion_$(date -u +%Y%m%dT%H%M%SZ)_$$.json"
"$python" -u "$launcher" --output "$output" --module experiments.parallel_sample_580_offline -- \
  audit-completion --output "$output" --report "$report"
"$python" - "$report" <<'PY'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
if json.loads(path.read_text()).get('complete') is not True:
    raise SystemExit('Completion audit found missing or unscored questions: '+str(path))
print('COMPLETE: all six methods have 580 saved and scored outcomes.')
print('Completion report: '+str(path))
PY
RUN
