"""Fetch, prepare, check, or plan HumanEval without credentials or inference."""
import argparse
import json
from pathlib import Path

import yaml

from src.humaneval_data import SOURCE_LOCK, DEFAULT_CACHE, SPLITS, fetch_sources, prepare_data, check_preparation
from src.arithmetic_data import digest
from src.experiment_plan import TOPOLOGIES, write_plan, check_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fetch = sub.add_parser('fetch')
    prepare = sub.add_parser('prepare')
    for command in (fetch, prepare):
        command.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
        command.add_argument('--source-lock', type=Path, default=SOURCE_LOCK)
    prepare.add_argument('--output', type=Path, required=True)
    check = sub.add_parser('check')
    target = check.add_mutually_exclusive_group(required=True)
    target.add_argument('--prepared-data', type=Path)
    target.add_argument('--plan', type=Path)
    plan = sub.add_parser('plan')
    plan.add_argument('--prepared-data', type=Path, required=True)
    plan.add_argument('--config', type=Path, required=True)
    plan.add_argument('--split', choices=SPLITS)
    selection = plan.add_mutually_exclusive_group()
    selection.add_argument('--limit', type=int)
    selection.add_argument('--all', action='store_true')
    plan.add_argument('--selection-seed', type=int, default=42)
    plan.add_argument('--topologies', nargs='+', choices=TOPOLOGIES, default=['empty', 'ring', 'fully_connected'])
    plan.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'fetch':
        result = fetch_sources(args.cache, args.source_lock)
    elif args.command == 'prepare':
        result = prepare_data(args.output, args.cache, args.source_lock)
    elif args.command == 'check':
        if args.plan:
            verified, _ = check_plan(args.plan)
            result = {'valid': True, 'plan_sha256': digest(args.plan), 'selected_count': verified['selected_count']}
        else:
            verified = check_preparation(args.prepared_data)
            result = {'valid': True, 'counts': verified['counts']}
    else:
        config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        if config.get('benchmark') != 'humaneval':
            parser.error('HumanEval planning requires benchmark: humaneval.')
        if args.split:
            config['split'] = args.split
        result = write_plan(args.output, args.prepared_data, config, limit=args.limit,
                            selection_seed=args.selection_seed, topologies=tuple(args.topologies))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
