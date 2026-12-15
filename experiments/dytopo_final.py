"""DyTopo final held-out test lifecycle. Preparation is not spending approval."""
import argparse
import json
from pathlib import Path

from src.methods.dytopo import final, study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare')
    p.add_argument('--config',type=Path,default=final.plan.ROOT/'configs/dytopo_final.yaml')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sample',action='store_true')
    for name in ('check','preflight'):
        p=commands.add_parser(name)
        p.add_argument('--plan',type=Path,required=True)
    p=commands.add_parser('authorize')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--funding-confirmed',action='store_true')
    p=commands.add_parser('run')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--authorization-file',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--scope',choices=('full','poster'),default='full')
    p=commands.add_parser('score')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('report')
    p.add_argument('output',type=Path)
    args=parser.parse_args()
    try:
        if args.command=='prepare':
            result=final.prepare(args.config,args.output,sample=args.sample)
        elif args.command=='check':
            result=final.summary(final.check(args.plan)[0])
        elif args.command=='preflight':
            result=final.local_preflight(args.plan)
        elif args.command=='authorize':
            result=final.authorize(args.plan,args.output,funding_confirmed=args.funding_confirmed)
        elif args.command=='run':
            result=final.run(args.plan,args.output,authorization_file=args.authorization_file,resume=args.resume,scope=args.scope)
        elif args.command=='score':
            final.check(args.plan)
            result=study.score(args.plan,args.output)
        else:
            result=study.report(args.output)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,OSError,ImportError,KeyError,TypeError) as exc:
        print(f'DyTopo final-test operation stopped: {exc}')
        raise SystemExit(1) from None


if __name__=='__main__':
    main()
