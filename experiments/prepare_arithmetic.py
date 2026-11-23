"""Fetch, prepare, check, or plan Multi-Arith/SVAMP without inference or credentials."""
import argparse
import json
from pathlib import Path

import yaml

from src.arithmetic_data import (SOURCE_LOCK, DEFAULT_CACHE, NAMES, SPLITS, fetch_sources,
                                 prepare_data, check_preparation, digest)
from src.arithmetic_plan import write_plan, check_plan, TOPOLOGIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    fetch = sub.add_parser('fetch')
    fetch.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    fetch.add_argument('--source-lock', type=Path, default=SOURCE_LOCK)
    fetch.add_argument('--benchmark', choices=NAMES, nargs='+', default=list(NAMES))
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    prepare.add_argument('--source-lock', type=Path, default=SOURCE_LOCK)
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--partition-seed', type=int, default=42)
    prepare.add_argument('--validation-fraction', type=float, default=.2)
    check = sub.add_parser('check')
    check.add_argument('--prepared-data', type=Path)
    check.add_argument('--plan', type=Path)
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
        result = fetch_sources(args.cache, args.source_lock, tuple(args.benchmark))
    elif args.command == 'prepare':
        result = prepare_data(args.output, args.cache, args.source_lock, args.partition_seed, args.validation_fraction)
    elif args.command == 'check':
        if (args.prepared_data is None) == (args.plan is None):
            parser.error('Check exactly one of --prepared-data or --plan.')
        if args.plan:
            checked, _ = check_plan(args.plan)
            result = {'valid': True, 'plan_sha256': digest(args.plan), 'selected_count': checked['selected_count']}
        else:
            result = {'valid': True, 'counts': check_preparation(args.prepared_data)['counts']}
    else:
        config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        if args.split:
            config['split'] = args.split
        limit = None if args.all else args.limit if args.limit is not None else config.get('limit', 40)
        result = write_plan(args.output, args.prepared_data, config, limit=limit,
                            selection_seed=args.selection_seed, topologies=tuple(args.topologies))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
