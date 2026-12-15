"""Frozen DySCo held-out lifecycle. Offline preparation does not fund inference."""
import argparse
import json
from pathlib import Path

from src.arithmetic_data import ROOT
from src.methods.dysco import final
from src.methods.dysco.study import ConsensusFixture
from src.methods.dysco.code import CodeFixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--config',type=Path,default=ROOT/'configs/dysco_final.yaml')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sample',action='store_true')
    p.add_argument('--humaneval',action='store_true')
    for name in ('check','preflight','budget','authorize','run','simulate'):
        p = commands.add_parser(name)
        p.add_argument('--plan',type=Path,required=True)
        if name in {'authorize','run','simulate'}:
            p.add_argument('--output',type=Path,required=True)
        if name == 'authorize':
            p.add_argument('--funding-confirmed',action='store_true')
        if name == 'run':
            p.add_argument('--authorization-file',type=Path)
            p.add_argument('--scope',choices=('full','poster'),default='full')
        if name in {'run','simulate'}:
            p.add_argument('--resume',action='store_true')
    for name in ('score','report','verify-resume'):
        p = commands.add_parser(name)
        p.add_argument('output',type=Path)
        if name == 'verify-resume':
            p.add_argument('--fixture',action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            value = final.prepare(args.config,args.output,sample=args.sample,humaneval=args.humaneval)
        elif args.command == 'check':
            value = final.summary(final.check(args.plan)[0])
        elif args.command == 'preflight':
            value = final.local_preflight(args.plan)
        elif args.command == 'budget':
            from src.methods.dysco.final_reporting import forecast
            value = forecast(args.plan)
        elif args.command == 'authorize':
            value = final.authorize(args.plan,args.output,funding_confirmed=args.funding_confirmed)
        elif args.command == 'run':
            value = final.run(args.plan,args.output,authorization_file=args.authorization_file,resume=args.resume,scope=args.scope)
        elif args.command == 'simulate':
            manifest,items,_ = final.check(args.plan)
            keys = [next(i['key'] for i in items if i['benchmark']==name) for name in final.SUPPORTED+('humaneval',)]
            value = final.run(args.plan,args.output,resume=args.resume,fixture_factory=(CodeFixture if manifest.get('code_contract') else ConsensusFixture),fixture_keys=keys)
        elif args.command == 'score':
            value = final.score(args.output)
        elif args.command == 'verify-resume':
            value = final.verify_resume(args.output,fixture=args.fixture)
        else:
            value = final.report(args.output)
        print(json.dumps(value,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,OSError,ImportError,KeyError,TypeError) as exc:
        print(f'DySCo final-test operation stopped: {exc}')
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
