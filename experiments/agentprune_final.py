"""Separate AgentPrune final-test lifecycle; preparation never authorizes spending."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from src.methods.agentprune import final_plan, final_execution as execution


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    prepare = subs.add_parser('prepare')
    prepare.add_argument('--plan', required=True)
    prepare.add_argument('--banks', default=str(final_plan.DEFAULT_BANKS))
    prepare.add_argument('--budget-nano-usd', type=int, default=20_000_000_000)
    check = subs.add_parser('check')
    check.add_argument('--plan', required=True)
    preflight = subs.add_parser('preflight')
    preflight.add_argument('--plan', required=True)
    preflight.add_argument('--check-evaluator', action='store_true')
    init = subs.add_parser('initialize')
    init.add_argument('--plan', required=True)
    init.add_argument('--run', required=True)
    init.add_argument('--backend', choices=['fixture','openai'], required=True)
    for command in ('authorize','evaluate','score','report','recover'):
        sub = subs.add_parser(command)
        sub.add_argument('--run', required=True)
        if command == 'authorize':
            sub.add_argument('--output', required=True)
            sub.add_argument('--funding-confirmed', action='store_true')
            sub.add_argument('--rates-confirmed', action='store_true')
        if command == 'evaluate':
            sub.add_argument('--backend', choices=['fixture','openai'], required=True)
            sub.add_argument('--authorization-file')
            sub.add_argument('--scope', choices=('full','poster'), default='full')
        if command == 'recover':
            sub.add_argument('--call-id', action='append', required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        final_plan.prepare(args.plan, bank_root=args.banks, budget_nano_usd=args.budget_nano_usd)
        result = final_plan.check(args.plan)
    elif args.command == 'check':
        result = final_plan.check(args.plan)
    elif args.command == 'preflight':
        result = execution.preflight(args.plan, check_evaluator=args.check_evaluator)
    elif args.command == 'initialize':
        result = execution.initialize(args.plan, args.run, simulated=args.backend=='fixture')
    elif args.command == 'authorize':
        result = execution.authorize(args.run,args.output, funding_confirmed=args.funding_confirmed,
                                     rates_confirmed=args.rates_confirmed)
    elif args.command == 'evaluate':
        backend = execution.FixtureBackend() if args.backend=='fixture' else execution.LiveBackend(args.run,args.authorization_file)
        awake = None
        try:
            if args.backend=='openai' and sys.platform=='darwin':
                awake = subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())])
            result = execution.evaluate(args.run,backend,scope=args.scope)
        finally:
            if hasattr(backend,'close'):
                backend.close()
            if awake is not None:
                awake.terminate()
                awake.wait(timeout=10)
    elif args.command == 'score':
        result = execution.score(args.run)
    elif args.command == 'recover':
        result = execution.recover(args.run,args.call_id)
    else:
        result = execution.report(args.run)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
