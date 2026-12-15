"""Prepare/check an offline AgentPrune final-test freeze; never runs inference."""
import argparse
import json
from src.methods.agentprune import final_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'check'])
    parser.add_argument('--plan', required=True)
    parser.add_argument('--banks', default=str(final_plan.DEFAULT_BANKS))
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        final_plan.prepare(args.plan, bank_root=args.banks, sample=args.sample)
    print(json.dumps(final_plan.check(args.plan), indent=2))


if __name__ == '__main__':
    main()
