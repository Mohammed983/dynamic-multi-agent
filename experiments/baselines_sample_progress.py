"""Shared authorize/run helper for the 580-question baseline scripts with progress prints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src import baselines_final as baselines
from src import single_agent_poc as poc

DEFAULT_PLAN = Path('results/baselines_sample_580/plan')
PROGRESS_METHODS = ('cot', 'self_consistency', 'fully_connected', 'empty', 'ring', 'static_sparse')


def _print_progress(event):
    kind = event['event']
    if kind == 'start':
        print(f"{event['method']}: {event['done']} already done, "
              f"{event['remaining']} remaining of {event['total']}.", flush=True)
        return
    if kind == 'question':
        cost = poc.dollars(event['known_cost_nano_usd'])
        tokens = event['known_tokens']
        print(
            f"[{event['index']}/{event['total']}] {event['method']} "
            f"{event['benchmark']} status={event['outcome_status']} correct={event['correct']} "
            f"calls={event['question_calls']} latency_s={event['question_latency_seconds']:.2f} "
            f"known_cost_usd={cost} "
            f"tokens={tokens['total_tokens']} "
            f"key={event['key']}",
            flush=True,
        )
        return
    if kind == 'done':
        report = event['report']
        cost = poc.dollars(event['known_cost_nano_usd'])
        tokens = event['known_tokens']
        print(
            f"{event['method']} finished: scored={report['scored']} correct={report['correct']} "
            f"unsupported={report['unsupported']} physical_calls={event['physical_calls']} "
            f"known_cost_usd={cost} tokens={tokens['total_tokens']}",
            flush=True,
        )


def main(method, argv=None):
    if method not in PROGRESS_METHODS:
        raise SystemExit(f'This progress runner covers {", ".join(PROGRESS_METHODS)}.')
    parser = argparse.ArgumentParser(
        description=f'Authorize and run the locked 580-question {method} baseline with progress prints.')
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--output', type=Path, default=Path(f'results/baselines_sample_580/{method}'))
    parser.add_argument('--authorization', type=Path,
                        default=Path(f'results/baselines_sample_580_{method}_approval.json'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--funding-confirmed', action='store_true',
                        help='Required to write a fresh authorization receipt before provider calls.')
    parser.add_argument('--authorize-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        if not args.authorization.is_file():
            if not args.funding_confirmed:
                raise ValueError(
                    f'No receipt at {args.authorization}. Re-run with --funding-confirmed to write one.')
            auth = baselines.authorize(args.plan, args.authorization, method=method, stage='sample',
                                       funding_confirmed=True)
            print(json.dumps(auth, indent=2, allow_nan=False), flush=True)
            if args.authorize_only:
                return 0
        elif args.authorize_only:
            print(json.dumps(dict(authorization_file=str(args.authorization), method=method, stage='sample',
                                  provider_calls_made=0), indent=2, allow_nan=False), flush=True)
            return 0
        result = baselines.run(args.plan, args.output, args.authorization, method, stage='sample',
                               resume=args.resume, progress=_print_progress)
        print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'{method} sample run stopped: {exc}', file=sys.stderr)
        return 1
    return 0
