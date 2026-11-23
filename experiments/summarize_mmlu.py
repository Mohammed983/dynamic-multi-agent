"""Summarize compatible MMLU results separately, with optional planned-cohort reconciliation."""
import argparse
import json
from pathlib import Path

from src.arithmetic_data import digest
from src.mmlu_reporting import summarize_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for path in args.files for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    report = summarize_records(records, args.plan)
    report['source_files'] = {str(path.resolve()): digest(path) for path in args.files}
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as handle:
            handle.write(rendered + '\n')
    print(rendered)


if __name__ == '__main__':
    main()
