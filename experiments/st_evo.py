"""ST-EVO offline preparation, gated execution, inspection, and scoring."""
import argparse
import json
from pathlib import Path
import sys

from src import single_agent_poc as poc
from src.method_cohort import load_frozen_cohort
from src.methods.st_evo import planning, study
from src.methods.st_evo.artifacts import encode_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('embed', help='Local-only MiniLM embedding compute, no model download')
    p.add_argument('--cohort', type=Path, default=poc.ROOT/'results/gpt4o_mini_poc_v1/plan')
    p.add_argument('--model-dir', required=True, type=Path)
    p.add_argument('--revision', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--include-training', action='store_true')
    p.add_argument('--count', type=int, default=40)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--development', type=int, default=8)
    for name in ('prepare', 'prepare-training', 'prepare-holdout'):
        p = sub.add_parser(name)
        p.add_argument('--cohort', type=Path, default=poc.ROOT/'results/gpt4o_mini_poc_v1/plan')
        p.add_argument('--embeddings', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--budget-usd', required=True)
        p.add_argument('--seed', type=int, default=42)
        if name != 'prepare-training':
            p.add_argument('--rate-state-path', type=Path)
        p.add_argument('--recovery-call-allowance', type=int, default=0)
        if name in {'prepare-training', 'prepare-holdout'}:
            p.add_argument('--benchmark', choices=poc.NAMES, required=True)
            if name == 'prepare-holdout':
                p.add_argument('--checkpoint', required=True, type=Path)
            p.add_argument('--count', type=int, default=40)
            p.add_argument('--development', type=int, default=8)
        else:
            p.add_argument('--checkpoints', type=Path, required=True, help='JSON map of all six benchmark names to checkpoint paths')
    p = sub.add_parser('check')
    p.add_argument('--plan', type=Path, required=True)
    p = sub.add_parser('authorize')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=('training', 'holdout', 'smoke', 'remaining'), default='smoke')
    p.add_argument('--funding-confirmed', action='store_true')
    p.add_argument('--smoke-reviewed', action='store_true')
    for name in ('run', 'train', 'score', 'inspect', 'report'):
        p = sub.add_parser(name)
        p.add_argument('--plan', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        if name in {'run', 'train'}:
            p.add_argument('--authorization-file', type=Path)
            p.add_argument('--restart-slot', action='append', default=[])
        if name == 'run':
            p.add_argument('--stage', choices=('smoke', 'remaining', 'holdout'), default='smoke')
            p.add_argument('--benchmark', choices=poc.NAMES)
    args = parser.parse_args()
    try:
        if args.command == 'embed':
            cohort, items, _ = load_frozen_cohort(args.cohort)
            if args.include_training:
                items = planning.embedding_items(cohort, items, args.count, args.seed, args.development)
            result = encode_local(items, args.model_dir, args.revision, args.output)
        elif args.command in {'prepare', 'prepare-training', 'prepare-holdout'}:
            options = (dict(benchmark=args.benchmark, count=args.count, seed=args.seed, development=args.development)
                       if args.command in {'prepare-training', 'prepare-holdout'} else dict(checkpoints=json.loads(args.checkpoints.read_text()), seed=args.seed))
            if args.command != 'prepare-training':
                options['rate_state_path'] = args.rate_state_path
            if args.command == 'prepare-holdout':
                options['holdout_checkpoint'] = args.checkpoint
            result = planning.prepare(args.cohort, args.embeddings, args.output, budget_usd=args.budget_usd,
                                      recovery_call_allowance=args.recovery_call_allowance, **options)
        elif args.command == 'check':
            result = planning.summary(planning.check(args.plan)[0])
        elif args.command == 'authorize':
            result = study.authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                                     stage=args.stage, smoke_reviewed=args.smoke_reviewed)
        elif args.command in {'run', 'train'}:
            options = dict(authorization_file=args.authorization_file, restart_slots=args.restart_slot)
            if args.command == 'run':
                options['stage'] = args.stage
                options['benchmark'] = args.benchmark
            result = getattr(study, args.command)(args.plan, args.output, **options)
        elif args.command == 'score':
            result = study.score(args.plan, args.output)
        else:
            result = study.report(args.plan, args.output)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'ST-EVO stopped: {exc}', file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
