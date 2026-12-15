"""Separate HumanEval SC lifecycle; offline commands never construct a provider."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
from src import self_consistency_humaneval as sc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'check', 'authorize', 'generate', 'inspect', 'aggregate', 'score', 'report'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--scope', default='humaneval_test_80')
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--budget-usd', type=Decimal)
    parser.add_argument('--checked-at')
    parser.add_argument('--funding-confirmed', action='store_true')
    parser.add_argument('--allocation-confirmed', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            if args.budget_usd is None or args.budget_usd*10**9 != int(args.budget_usd*10**9):
                raise ValueError('Explicit budget in integer nano-USD required.')
            result = sc.prepare(args.plan, args.scope, args.samples, int(args.budget_usd*10**9), args.checked_at)
        elif args.command == 'check':
            result = sc.check(args.plan)
        else:
            if args.root is None:
                raise ValueError('--root is required.')
            if args.command in {'authorize', 'generate'} and args.receipt is None:
                raise ValueError('--receipt is required.')
            if args.command == 'authorize':
                result = sc.authorize(args.plan, args.root, args.receipt, funding_confirmed=args.funding_confirmed,
                                      allocation_confirmed=args.allocation_confirmed)
            elif args.command == 'generate':
                result = sc.generate(args.plan, args.root, args.receipt)
            elif args.command == 'score':
                result = sc.score(args.plan, args.root)
            else:
                if args.command == 'aggregate':
                    from src.method_execution import writer
                    with writer(args.root):
                        result = sc.report(args.plan, args.root, recover=True)
                else:
                    result = sc.report(args.plan, args.root)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f'HumanEval SC stopped: {exc}\n')


if __name__ == '__main__':
    main()
