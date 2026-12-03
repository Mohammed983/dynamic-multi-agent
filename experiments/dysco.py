"""Offline DySCo preparation/fixtures and separately authorized live execution."""
import argparse
import json
from pathlib import Path
import sys

from src.arithmetic_data import ROOT
from src.methods.dysco import plan, study, reporting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--config', type=Path, default=ROOT/'configs/dysco.yaml')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--budget-usd', required=True, help='New multi-call study ceiling; not authorization.')
    p = commands.add_parser('check')
    p.add_argument('--plan', type=Path, required=True)
    p = commands.add_parser('budget', help='Offline method-specific token and cost bounds; no authorization.')
    p.add_argument('--plan', type=Path, required=True)
    p = commands.add_parser('verify-resume', help='Retain proof that a scored stage resumes without generation.')
    p.add_argument('output', type=Path)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--stage', choices=('smoke', 'remaining'), default='smoke')
    p = commands.add_parser('compare', help='Compare identity-matched saved single-agent outcomes offline.')
    p.add_argument('output', type=Path)
    p.add_argument('--baseline', type=Path, required=True)
    p = commands.add_parser('authorize')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=('smoke', 'remaining'), default='smoke')
    p.add_argument('--funding-confirmed', action='store_true')
    p.add_argument('--smoke-reviewed', action='store_true')
    for name in ('run', 'simulate'):
        p = commands.add_parser(name)
        p.add_argument('--plan', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--stage', choices=('smoke', 'remaining'), default='smoke')
        p.add_argument('--resume', action='store_true')
        p.add_argument('--restart-slot', action='append', default=[])
        if name == 'run':
            p.add_argument('--authorization-file', type=Path)
    for name in ('score', 'inspect', 'report'):
        p = commands.add_parser(name)
        p.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            result = plan.prepare(args.config, args.output, budget_usd=args.budget_usd)
        elif args.command == 'check':
            result = plan.summary(plan.check(args.plan)[0])
        elif args.command == 'budget':
            result = reporting.budget(args.plan)
        elif args.command == 'verify-resume':
            result = reporting.verify_resume(args.output, args.plan, stage=args.stage)
        elif args.command == 'compare':
            result = reporting.compare(args.output, args.baseline)
        elif args.command == 'authorize':
            result = study.authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                                     stage=args.stage, smoke_reviewed=args.smoke_reviewed)
        elif args.command in {'run', 'simulate'}:
            result = study.run(args.plan, args.output, stage=args.stage, resume=args.resume,
                               restart_slots=args.restart_slot, authorization=getattr(args, 'authorization_file', None),
                               fixture_backend=study.ConsensusFixture() if args.command == 'simulate' else None)
        elif args.command == 'score':
            result = study.score(args.output)
        else:
            result = study.report(args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'DySCo stopped: {exc}', file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
