"""Explicit bounded DySCo development validation; no implicit paid action."""
import argparse
import json

from src.methods.dysco import validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--historical-run', action='append', required=True)
    prepare.add_argument('--per-benchmark', type=int, default=8)
    prepare.add_argument('--budget-usd', default='1')
    for name in ('check','authorize','run','report'):
        sub = commands.add_parser(name)
        sub.add_argument('--output', required=True)
        if name == 'authorize':
            sub.add_argument('--receipt', required=True)
            sub.add_argument('--funding-confirmed', action='store_true')
        if name == 'run':
            sub.add_argument('--authorization')
            sub.add_argument('--limit', type=int)
            sub.add_argument('--resume', action='store_true')
            sub.add_argument('--simulate', action='store_true')
        if name == 'report':
            sub.add_argument('--simulated', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        value = validation.prepare(args.output,args.historical_run,per_benchmark=args.per_benchmark,budget_usd=args.budget_usd)
    elif args.command == 'check':
        value = validation.check(args.output)[0]
    elif args.command == 'authorize':
        value = validation.authorize(args.output,args.receipt,funding_confirmed=args.funding_confirmed)
    elif args.command == 'run':
        value = validation.run(args.output,authorization=args.authorization,limit=args.limit,resume=args.resume,
                               fixture_factory=validation.study.ConsensusFixture if args.simulate else None)
    else:
        value = validation.report(args.output,simulated=args.simulated)
    print(json.dumps(value,indent=2))


if __name__ == '__main__':
    main()
