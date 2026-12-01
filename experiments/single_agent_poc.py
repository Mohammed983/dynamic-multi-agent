"""Prepare/inspect offline; live POC runs require explicit plan-bound funding approval."""
import argparse
import json
from pathlib import Path
import sys

from src.arithmetic_data import ROOT
from src.single_agent_poc import (NAMES, authorize, check_plan, configuration, native_source,
                                  plan_summary, prepare, report, run, score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('fetch', 'prepare'):
        p = commands.add_parser(name)
        p.add_argument('--config', type=Path, default=ROOT / 'configs/gpt4o_mini_single_agent_poc.yaml')
        if name == 'prepare':
            p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('check')
    p.add_argument('--plan', type=Path, required=True)
    p = commands.add_parser('authorize', help='Write a local receipt only after OpenAI funding is confirmed.')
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
    p.add_argument('--restart-item', action='append', default=[], metavar='ITEM_KEY')
    p = commands.add_parser('score')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    for name in ('inspect', 'report'):
        p = commands.add_parser(name)
        p.add_argument('output', type=Path)
        if name == 'report':
            p.add_argument('--save-prefix', type=Path, help='Fresh destination for JSON and Markdown reports.')
    args = parser.parse_args()
    try:
        if args.command == 'fetch':
            cfg = configuration(args.config)
            result = {'downloaded_public_sources': {}}
            for name in NAMES[:2]:
                rows, sources = native_source(cfg, name, fetch=True)
                result['downloaded_public_sources'][name] = dict(counts={k: len(v) for k, v in rows.items()}, files=len(sources))
            result['provider_calls_made'] = 0
        elif args.command == 'prepare':
            result = prepare(args.config, args.output)
        elif args.command == 'check':
            result = plan_summary(check_plan(args.plan)[0])
        elif args.command == 'authorize':
            result = authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                               stage=args.stage, smoke_reviewed=args.smoke_reviewed)
        elif args.command == 'run':
            result = run(args.plan, args.output, stage=args.stage, authorization_file=args.authorization_file,
                         resume=args.resume, restart_items=args.restart_item)
        elif args.command == 'score':
            result = score(args.plan, args.output)
        else:
            result = report(args.output)
            if args.command == 'report' and args.save_prefix:
                _save_report(args.save_prefix, result)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        # These errors originate in local validation or sanitized boundaries.
        # Do not print tracebacks, SDK response bodies, request headers, or .env.
        print(f'POC stopped: {exc}', file=sys.stderr)
        raise SystemExit(1) from None


def _save_report(prefix, result):
    if 'modes' in result:
        from experiments.reasoning_modes import save_report
        return save_report(prefix, result)
    from src.single_agent_poc import write_json
    prefix = Path(prefix)
    paths = [prefix.with_suffix(ext) for ext in ('.json', '.md')]
    if any(path.exists() for path in paths):
        raise ValueError('Report destination exists; choose a fresh prefix.')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {result['model']} single-agent validation sanity check", '', result['scope'], '',
             f"Model: `{result['model']}`", f"Plan: `{result['plan_id']}`", '',
             f"Known API consumption / conditional payable cost: ${result['known_api_cost_usd']}.",
             result.get('cost_condition') or '',
             f"Unresolved maximum reservations: ${result['unresolved_maximum_cost_usd']}.",
             f"Physical reserved attempts: {result['physical_attempts']}.", '']
    for name, row in result['benchmarks'].items():
        accuracy = f"{row['accuracy']:.1%}" if row['accuracy'] is not None else 'not scored'
        interval = row['wilson_95_interval']
        ci = f"; descriptive 95% Wilson interval {interval[0]:.1%}–{interval[1]:.1%}" if interval else ''
        lines += [f'## {name}', '',
                  f"{row['correct']}/{row['scored']} correct ({accuracy}{ci}); {row['planned']} planned.",
                  f"Invalid: {row['invalid']}; truncated: {row['truncated']}; failed: {row['failed']}; "
                  f"ambiguous: {row['ambiguous']}; scoring pending: {row['scoring_pending']}.",
                  row['observation'], '']
    lines += ['## Interpretation limits', '', *[f'- {c}' for c in result['caveats']], '']
    write_json(paths[0], result)
    with paths[1].open('x', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))


if __name__ == '__main__':
    main()
