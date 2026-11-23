"""Summarize one frozen HumanEval topology run and its separate evaluation results."""
import argparse
import json
from pathlib import Path

from src.arithmetic_data import digest
from src.humaneval_reporting import summarize_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generations', type=Path)
    parser.add_argument('evaluations', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    journal = args.generations.with_suffix('.calls.jsonl')
    report = summarize_records(read(args.generations), read(args.evaluations), args.plan,
                               generation_hash=digest(args.generations), calls=read(journal) if journal.exists() else ())
    report['source_files'] = {str(p.resolve()): digest(p) for p in (args.generations, args.evaluations, args.plan, journal) if p.exists()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
