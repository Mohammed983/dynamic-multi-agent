"""Offline preparation and reporting; live reasoning runs need fresh authorization."""
import argparse
import json
from pathlib import Path
import sys

from src import reasoning_modes as modes
from src import single_agent_poc as poc


def save_report(prefix, result):
    prefix = Path(prefix)
    paths = [prefix.with_suffix(ext) for ext in ('.json', '.md')]
    if any(p.exists() for p in paths):
        raise ValueError('Report destination exists; choose a fresh prefix.')
    lines = ['# Reasoning modes validation comparison', '', result['scope'], '',
             f"Plan: `{result['plan_id']}`", f"Model: `{result['model']}`", '',
             f"Physical API calls: {result['api_calls']}; known API cost: ${result['known_api_cost_usd']}.",
             f"Unresolved maximum reservations: ${result['unresolved_maximum_cost_usd']}.", '']
    for mode, row in result['modes'].items():
        lines += [f'## {mode}', '']
        for benchmark, metric in row['benchmarks'].items():
            if not metric['applicable']:
                lines += [f'- {benchmark}: not applicable ({metric["reason"]}).']
                continue
            partial = '; provisional' if metric['provisional'] else ''
            lines += [f"- {benchmark}: {metric['correct']}/{metric['planned']} correct "
                      f"({metric['accuracy']:.1%}{partial}); {metric['scored']} scored; "
                      f"{metric['api_calls']} API calls; known cost ${metric['known_api_cost_usd']}; "
                      f"input/output tokens {metric['known_provider_tokens']['input_tokens']}/"
                      f"{metric['known_provider_tokens']['output_tokens']}; "
                      f"ties {metric['unresolved_ties']}; no valid answers {metric['unresolved_no_valid_answers']}."]
        shared = row['shared_five_benchmark_comparison']
        lines += ['', f"Shared five benchmarks: {shared['correct']}/{shared['planned']} correct "
                  f"({shared['accuracy']:.1%}); scored {shared['scored']}.", '']
    lines += ['## Interpretation', '', *[f'- {c}' for c in result['caveats']], '']
    prefix.parent.mkdir(parents=True, exist_ok=True)
    poc.write_json(paths[0], result)
    with paths[1].open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--config', type=Path, default=poc.ROOT / 'configs/reasoning_modes.yaml')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--modes', nargs='+', choices=modes.MODES)
    p.add_argument('--samples', type=int)
    p.add_argument('--budget-usd', required=True, help='New proposed study ceiling, not live authorization.')
    p = commands.add_parser('check')
    p.add_argument('--plan', type=Path, required=True)
    p = commands.add_parser('authorize')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--funding-confirmed', action='store_true')
    p.add_argument('--stage', choices=['smoke', 'remaining'], default='smoke')
    p.add_argument('--smoke-reviewed', action='store_true')
    p = commands.add_parser('run')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['smoke', 'remaining'], default='smoke')
    p.add_argument('--authorization-file', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--restart-item', action='append', default=[], metavar='SLOT_KEY')
    p = commands.add_parser('score')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    for name in ('inspect', 'report'):
        p = commands.add_parser(name)
        p.add_argument('output', type=Path)
        if name == 'report':
            p.add_argument('--save-prefix', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            result = modes.prepare(args.config, args.output, modes=args.modes,
                                   samples=args.samples, budget_usd=args.budget_usd)
        elif args.command == 'check':
            result = modes.plan_summary(modes.check_plan(args.plan)[0])
        else:
            # This CLI accepts only the new schema; the legacy CLI is unchanged.
            plan_path = args.plan if hasattr(args, 'plan') else args.output / 'plan'
            modes.check_plan(plan_path, current=args.command in {'authorize', 'run', 'score'})
            if args.command == 'authorize':
                result = poc.authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                                       stage=args.stage, smoke_reviewed=args.smoke_reviewed)
            elif args.command == 'run':
                result = poc.run(args.plan, args.output, stage=args.stage, authorization_file=args.authorization_file,
                                 resume=args.resume, restart_items=args.restart_item)
            elif args.command == 'score':
                result = poc.score(args.plan, args.output)
            else:
                result = poc.report(args.output)
                if args.command == 'report' and args.save_prefix:
                    save_report(args.save_prefix, result)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'Reasoning study stopped: {exc}', file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
