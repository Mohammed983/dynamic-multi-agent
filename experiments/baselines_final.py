"""Held-out baseline lifecycle. Preparation and an absent receipt send no provider calls."""
import argparse
import json
from pathlib import Path
import sys

from src import baselines_final as baselines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--checked-at', required=True)
    prepare.add_argument('--sample', action='store_true',
                         help='Prepare the locked 580-question test. Omit for the historical 2,286 plan.')
    check = commands.add_parser('check')
    check.add_argument('--plan', type=Path, required=True)
    authorize = commands.add_parser('authorize')
    authorize.add_argument('--plan', type=Path, required=True)
    authorize.add_argument('--output', type=Path, required=True)
    authorize.add_argument('--method', required=True, choices=baselines.METHODS)
    authorize.add_argument('--stage', required=True, choices=('smoke', 'poster', 'remaining', 'sample'))
    authorize.add_argument('--funding-confirmed', action='store_true')
    run = commands.add_parser('run')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--authorization', type=Path, required=True)
    run.add_argument('--method', required=True, choices=baselines.METHODS)
    run.add_argument('--stage', required=True, choices=('smoke', 'poster', 'remaining', 'sample'))
    run.add_argument('--resume', action='store_true')
    report = commands.add_parser('report')
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            prepare_plan = baselines.prepare_sample if args.sample else baselines.prepare
            result = prepare_plan(args.output, checked_at=args.checked_at)
        elif args.command == 'check':
            manifest, _ = baselines.check(args.plan)
            result = dict(plan_id=manifest['plan_id'], questions=manifest['selected_count'], provider_calls_made=0)
        elif args.command == 'authorize':
            result = baselines.authorize(args.plan, args.output, method=args.method, stage=args.stage,
                                        funding_confirmed=args.funding_confirmed)
        elif args.command == 'run':
            result = baselines.run(args.plan, args.output, args.authorization, args.method,
                                   stage=args.stage, resume=args.resume)
        else:
            result = baselines.report(args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'Baseline final-test operation stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
