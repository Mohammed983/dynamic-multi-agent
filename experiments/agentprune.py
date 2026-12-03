"""Explicit AgentPrune workflow. Nothing dispatches unless train/evaluate is requested."""
import argparse
import json
from pathlib import Path
import yaml
from src.methods.agentprune.config import Config
from src.methods.agentprune import study
from src.methods.agentprune.runtime import FixtureBackend, LiveBackend, authorize


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--cohort', default='results/gpt4o_mini_poc_v1/plan')
    prepare.add_argument('--config', default='configs/agentprune.yaml')
    prepare.add_argument('--output', required=True)
    for name in ('check', 'preflight', 'train', 'evaluate', 'score', 'report', 'authorize', 'recover'):
        sub = commands.add_parser(name)
        sub.add_argument('--study', required=True)
        if name == 'preflight':
            sub.add_argument('--checkout', help='Reviewed official checkout for the optional 108-case oracle.')
            sub.add_argument('--check-evaluator', action='store_true', help='Check pinned Docker runtime and run public synthetic pass/fail probes.')
        if name in ('train', 'evaluate'):
            sub.add_argument('--backend', choices=('fixture', 'openai'), default='fixture')
            sub.add_argument('--authorization-file')
            sub.add_argument('--arm', choices=('pruned', 'dense'), default='pruned')
            if name == 'evaluate':
                sub.add_argument('--stage', choices=('smoke', 'remaining'), default='smoke')
        if name == 'recover':
            sub.add_argument('--call-id', action='append', required=True)
        if name == 'authorize':
            sub.add_argument('--output', required=True)
            sub.add_argument('--stage', choices=('setup', 'smoke', 'remaining'), required=True)
            sub.add_argument('--arm', choices=('pruned', 'dense'), default='pruned')
            sub.add_argument('--funding-confirmed', action='store_true')
            sub.add_argument('--rates-confirmed', action='store_true')
            sub.add_argument('--smoke-reviewed', action='store_true')
    reference = commands.add_parser('verify-reference')
    reference.add_argument('--checkout', required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        values = yaml.safe_load(Path(args.config).read_text())
        result = study.prepare(args.cohort, Config(**values['method']), args.output, values['limits'])
    elif args.command == 'verify-reference':
        from src.methods.agentprune.reference import verify_reference
        result = verify_reference(args.checkout)
    elif args.command == 'check':
        plan, config, public, private = study.load(args.study)
        result = dict(study_id=study.identity(plan), evaluation_items=len(public), setup_items=len(private['training']),
                      profile=config.profile, fixture=plan['fixture'], limits=plan['limits'])
    elif args.command == 'preflight':
        result = study.preflight(args.study, checkout=args.checkout, check_evaluator=args.check_evaluator)
    elif args.command == 'recover':
        result = study.recover(args.study, args.call_id)
    elif args.command == 'authorize':
        result = authorize(args.study, args.output, stage=args.stage, arm=args.arm,
                           funding_confirmed=args.funding_confirmed, rates_confirmed=args.rates_confirmed,
                           smoke_reviewed=args.smoke_reviewed)
    elif args.command in ('train', 'evaluate'):
        if args.backend == 'openai' and not args.authorization_file:
            parser.error('OpenAI requires a study-bound authorization receipt; no provider initialized.')
        stage = 'setup' if args.command == 'train' else args.stage
        backend = (FixtureBackend() if args.backend == 'fixture' else
                   LiveBackend(args.study, args.authorization_file, stage, args.arm))
        try:
            result = (study.train(args.study, backend) if args.command == 'train' else
                      study.evaluate(args.study, backend, stage=stage, arm=args.arm))
        finally:
            if hasattr(backend, 'close'):
                backend.close()
    elif args.command == 'score':
        result = study.score(args.study)
    else:
        result = study.report(args.study)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
