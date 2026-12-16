"""Held-out MLP lifecycle. Preparation and an absent receipt send no provider calls."""
import argparse
import json
from pathlib import Path
import sys

from src import mlp_final as mlp


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--checked-at', required=True)
    prepare.add_argument('--lock', type=Path, default=None,
                        help='Held-out lock YAML (default answer-only; use configs/mlp_heldout_dual.yaml for HumanEval).')
    check = commands.add_parser('check')
    check.add_argument('--plan', type=Path, required=True)
    authorize = commands.add_parser('authorize')
    authorize.add_argument('--plan', type=Path, required=True)
    authorize.add_argument('--output', type=Path, required=True)
    authorize.add_argument('--stage', required=True, choices=('smoke', 'poster'))
    authorize.add_argument('--funding-confirmed', action='store_true')
    run = commands.add_parser('run')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--authorization', type=Path, required=True)
    run.add_argument('--stage', required=True, choices=('smoke', 'poster'))
    run.add_argument('--resume', action='store_true')
    report = commands.add_parser('report')
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            result = mlp.prepare(args.output, checked_at=args.checked_at, lock_path=args.lock)
        elif args.command == 'check':
            manifest, _ = mlp.check(args.plan)
            result = dict(plan_id=manifest['plan_id'], questions=manifest['selected_count'],
                          poster=len(manifest['poster_keys']), provider_calls_made=0)
        elif args.command == 'authorize':
            result = mlp.authorize(args.plan, args.output, stage=args.stage,
                                   funding_confirmed=args.funding_confirmed)
        elif args.command == 'run':
            result = mlp.run(args.plan, args.output, args.authorization,
                             stage=args.stage, resume=args.resume)
        else:
            result = mlp.report(args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'MLP held-out operation stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
