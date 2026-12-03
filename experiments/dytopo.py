"""DyTopo controlled comparison: offline planning/scoring, explicitly funded runs."""
import argparse
import json
from pathlib import Path
import sys

from src.methods.dytopo import plan, study
from src.methods.dytopo.encoder import fetch, verify_artifacts
from src.paired_execution import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--config', type=Path, default=plan.ROOT / 'configs/dytopo.yaml')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--budget-usd', required=True, help='Proposed total study ceiling; not authorization.')
    p = commands.add_parser('check')
    p.add_argument('--plan', type=Path, required=True)
    for name in ('fetch-encoder', 'check-encoder'):
        p = commands.add_parser(name)
        p.add_argument('--config', type=Path, default=plan.ROOT / 'configs/dytopo.yaml')
    p = commands.add_parser('authorize')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--funding-confirmed', action='store_true')
    p.add_argument('--stage', choices=['smoke', 'remaining'], default='smoke')
    p.add_argument('--run-output', type=Path)
    p = commands.add_parser('run')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--authorization-file', type=Path, required=True)
    p.add_argument('--stage', choices=['smoke', 'remaining'], default='smoke')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--retry-failed-slot', action='append', default=[],
                   help='Exact known-usage failed slot; preserves prior calls/cost. No ambiguous-send retry.')
    p = commands.add_parser('score')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    for name in ('inspect', 'report'):
        p = commands.add_parser(name)
        p.add_argument('output', type=Path)
    p = commands.add_parser('compare')
    p.add_argument('output', type=Path)
    p.add_argument('--baseline-output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            result = plan.prepare(args.config, args.output, args.budget_usd)
        elif args.command == 'check':
            result = plan.summary(plan.check(args.plan)[0])
        elif args.command in {'fetch-encoder', 'check-encoder'}:
            cfg = plan.configuration(args.config)
            spec = read_json(plan.resolve(cfg['encoder_spec']))
            if spec != read_json(plan.ROOT / 'configs/dytopo_encoder.json'):
                raise ValueError('Use the pinned encoder manifest.')
            result = (fetch if args.command == 'fetch-encoder' else verify_artifacts)(
                plan.resolve(cfg['encoder_path']), spec)
        elif args.command == 'authorize':
            result = study.authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                                     stage=args.stage, run_output=args.run_output)
        elif args.command == 'run':
            result = study.run(args.plan, args.output, stage=args.stage, authorization_file=args.authorization_file,
                               resume=args.resume, retry_slots=args.retry_failed_slot)
        elif args.command == 'score':
            result = study.score(args.plan, args.output)
        elif args.command == 'compare':
            result = study.paired_comparison(args.output, args.baseline_output)
        else:
            result = study.report(args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'DyTopo stopped: {exc}', file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
