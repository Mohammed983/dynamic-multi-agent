"""G-Designer offline preparation/parity and explicitly authorized frozen evaluation."""
import argparse
import json
from pathlib import Path
import sys
import yaml

from src.methods.g_designer import study
from src.methods.g_designer.policy import Policy
from src.methods.g_designer.upstream import Source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--cohort', type=Path, default=Path('results/gpt4o_mini_poc_v1/plan'))
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--budget-usd', required=True)
    checkpoint_args = p.add_mutually_exclusive_group()
    checkpoint_args.add_argument('--checkpoint', type=Path)
    checkpoint_args.add_argument('--checkpoints', type=Path, help='JSON mapping each supported benchmark to its trained checkpoint directory')
    p.add_argument('--embeddings', type=Path)
    p.add_argument('--tool-context')
    p.add_argument('--tool-image')
    p.add_argument('--native-only', action='store_true')
    p.add_argument('--config', type=Path, default=Path('configs/g_designer/controlled.yaml'))
    p.add_argument('--agents', type=int)
    p.add_argument('--rounds', type=int)
    p = commands.add_parser('prepare-training')
    p.add_argument('--cohort', type=Path, default=Path('results/gpt4o_mini_poc_v1/plan'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--benchmark', choices=study.BENCHMARKS, required=True)
    p.add_argument('--count', type=int, choices=[40,80], default=40)
    p.add_argument('--seed', type=int, default=42)
    p = commands.add_parser('check-training')
    p.add_argument('plan', type=Path)
    p = commands.add_parser('verify-encoder')
    p.add_argument('--embeddings', type=Path, required=True)
    p.add_argument('--embedding-revision', required=True)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('verify-tools')
    p.add_argument('--tool-context', required=True)
    p.add_argument('--tool-image', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--evaluator-config', type=Path, default=Path('configs/humaneval.yaml'))
    p = commands.add_parser('prepare-training-launch')
    p.add_argument('--training-plan', type=Path, required=True)
    p.add_argument('--cohort', type=Path, default=Path('results/gpt4o_mini_poc_v1/plan'))
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--embeddings', type=Path, required=True)
    p.add_argument('--embedding-revision', required=True)
    p.add_argument('--tool-context', required=True)
    p.add_argument('--tool-image', required=True)
    p.add_argument('--budget-usd', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=.1)
    p.add_argument('--config', type=Path, default=Path('configs/g_designer/controlled.yaml'))
    initial = p.add_mutually_exclusive_group(required=True)
    initial.add_argument('--initial-seed', type=int)
    initial.add_argument('--initial-checkpoint', type=Path)
    p = commands.add_parser('retry-training-tool')
    p.add_argument('output', type=Path)
    p.add_argument('--key', required=True)
    p = commands.add_parser('inspect-training')
    p.add_argument('output', type=Path)
    p = commands.add_parser('check-training-launch')
    p.add_argument('plan', type=Path)
    p = commands.add_parser('authorize-training')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--funding-confirmed', action='store_true')
    p.add_argument('--model-access-confirmed', action='store_true')
    p.add_argument('--rates-confirmed', action='store_true')
    p = commands.add_parser('train')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--authorization-file', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p = commands.add_parser('inspect-checkpoint')
    p.add_argument('checkpoint', type=Path)
    p = commands.add_parser('check')
    p.add_argument('plan', type=Path)
    for name in ('audit-source', 'parity'):
        p = commands.add_parser(name)
        p.add_argument('--upstream', type=Path, required=True)
        if name == 'parity':
            p.add_argument('--reference-deps', type=Path)
    p = commands.add_parser('authorize')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--funding-confirmed', action='store_true')
    p.add_argument('--stage', choices=['smoke', 'remaining'], default='smoke')
    p.add_argument('--smoke-reviewed', action='store_true')
    p = commands.add_parser('run')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--authorization-file', type=Path)
    p.add_argument('--stage', choices=['smoke', 'remaining'], default='smoke')
    p.add_argument('--resume', action='store_true')
    for name in ('inspect', 'report', 'score'):
        p = commands.add_parser(name)
        p.add_argument('output', type=Path)
    p = commands.add_parser('retry-public-tool')
    p.add_argument('output', type=Path)
    p.add_argument('--key', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            values = yaml.safe_load(args.config.read_text())
            if args.agents is not None:
                values['agents'] = args.agents
            if args.rounds is not None:
                values['rounds'] = args.rounds
            if args.native_only:
                values['extensions'] = False
            result = study.prepare(args.cohort, args.upstream, args.output, budget_usd=args.budget_usd,
                                   checkpoint_path=args.checkpoint,
                                   checkpoints=json.loads(args.checkpoints.read_text()) if args.checkpoints else None,
                                   embedding_path=args.embeddings,
                                   tool_context=args.tool_context, tool_image=args.tool_image,
                                   policy=Policy(**values))
        elif args.command == 'prepare-training':
            from src.methods.g_designer.training import prepare
            result = prepare(args.cohort, args.output, args.benchmark, count=args.count, seed=args.seed)
        elif args.command == 'check-training':
            from src.methods.g_designer.training import check
            result = check(args.plan)[0]
        elif args.command == 'verify-encoder':
            from src.methods.g_designer.deployment import verify_encoder
            result = verify_encoder(args.embeddings, args.embedding_revision, args.output)
        elif args.command == 'verify-tools':
            from src.methods.g_designer.deployment import verify_tools
            result = verify_tools(args.tool_context, args.tool_image, args.output,
                                  evaluator=yaml.safe_load(args.evaluator_config.read_text())['evaluator'])
        elif args.command == 'prepare-training-launch':
            from src.methods.g_designer import launch
            result = launch.prepare(args.training_plan, args.cohort, args.upstream, args.embeddings,
                                    args.embedding_revision, args.output, tool_context=args.tool_context,
                                    tool_image=args.tool_image, budget_usd=args.budget_usd,
                                    initial_seed=args.initial_seed, initial_checkpoint=args.initial_checkpoint,
                                    iterations=args.iterations, batch_size=args.batch_size,
                                    learning_rate=args.learning_rate,
                                    policy=Policy(**yaml.safe_load(args.config.read_text())))
        elif args.command == 'retry-training-tool':
            from src.methods.g_designer import launch
            result = launch.retry_tool(args.output, args.key)
        elif args.command == 'inspect-training':
            from src.methods.g_designer import launch
            result = launch.report(args.output)
        elif args.command == 'check-training-launch':
            from src.methods.g_designer import launch
            result = launch.check(args.plan)[0]
        elif args.command == 'authorize-training':
            from src.methods.g_designer import launch
            result = launch.authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                                      model_access_confirmed=args.model_access_confirmed,
                                      rates_confirmed=args.rates_confirmed)
        elif args.command == 'train':
            from src.methods.g_designer import launch
            result = launch.run(args.plan, args.output, authorization_file=args.authorization_file, resume=args.resume)
        elif args.command == 'inspect-checkpoint':
            result = study.checkpoint.inspect(args.checkpoint)
        elif args.command == 'check':
            result = study.summary(study.check(args.plan)[0])
        elif args.command == 'audit-source':
            source = Source(args.upstream)
            result = dict(upstream_commit=study.UPSTREAM_COMMIT, source_files=source.audit(), provider_calls_made=0)
        elif args.command == 'parity':
            if args.reference_deps:
                sys.path.insert(0, str(args.reference_deps.resolve()))
            from src.methods.g_designer.parity import verify
            result = verify(Source(args.upstream))
        elif args.command == 'authorize':
            result = study.authorize(args.plan, args.output, funding_confirmed=args.funding_confirmed,
                                     stage=args.stage, smoke_reviewed=args.smoke_reviewed)
        elif args.command == 'run':
            result = study.run(args.plan, args.output, authorization_file=args.authorization_file,
                               stage=args.stage, resume=args.resume)
        elif args.command == 'score':
            result = study.score(args.output)
        elif args.command == 'retry-public-tool':
            from src.paired_execution import writer
            plan = study.check(args.output/'plan')[0]
            with writer(args.output):
                study.ledger(args.output, plan).allow_tool_retry(args.key)
            result = dict(key=args.key, public_tool_retry_authorized=True, provider_retry_authorized=False)
        else:
            result = study.report(args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'G-Designer stopped: {exc}', file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
