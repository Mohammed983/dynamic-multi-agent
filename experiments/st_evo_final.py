"""ST-EVO held-out final lifecycle. Preparation never authorizes inference."""
import argparse,json
from pathlib import Path
from src import final_cohort
from src.methods.st_evo import final,final_plan,artifacts


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('embed');p.add_argument('--cohort-config',type=Path,default=final_plan.poc.ROOT/'configs/final_test_cohort.yaml')
    p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('prepare');p.add_argument('--config',type=Path,default=final_plan.CONFIG)
    p.add_argument('--embeddings',type=Path,required=True);p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rate-state-path',type=Path,required=True)
    p.add_argument('--sample',action='store_true')
    for name in ('check','preflight','authorize','run','score','report'):
        p=commands.add_parser(name);p.add_argument('--plan',type=Path,required=True)
        if name in {'authorize','run','score','report'}:p.add_argument('--output',type=Path,required=True)
        if name in {'authorize','run'}:p.add_argument('--stage',choices=('smoke','poster','remaining','sample'),default='smoke')
        if name=='authorize':
            p.add_argument('--funding-confirmed',action='store_true');p.add_argument('--smoke-reviewed',action='store_true')
        if name=='run':p.add_argument('--authorization-file',type=Path)
    args=parser.parse_args()
    try:
        if args.command=='embed':
            _,items,_=final_cohort.build(args.cohort_config)
            result=artifacts.encode_local(items,args.model_dir,args.revision,args.output)
        elif args.command=='prepare':
            result=final_plan.prepare(args.config,args.embeddings,json.loads(args.checkpoints.read_text()),args.output,rate_state_path=args.rate_state_path,sample=args.sample)
        elif args.command=='check':result=final_plan.summary(final_plan.check(args.plan)[0])
        elif args.command=='preflight':result=final.preflight(args.plan)
        elif args.command=='authorize':result=final.authorize(args.plan,args.output,funding_confirmed=args.funding_confirmed,stage=args.stage,smoke_reviewed=args.smoke_reviewed)
        elif args.command=='run':result=final.run(args.plan,args.output,stage=args.stage,authorization_file=args.authorization_file)
        else:result=getattr(final,args.command)(args.plan,args.output)
        print(json.dumps(result,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,OSError,ImportError,KeyError,TypeError) as exc:
        parser.exit(1,f'ST-EVO final-test operation stopped: {exc}\n')


if __name__=='__main__':main()
