"""G-Designer final-test lifecycle. Paid execution requires separate funding authorization."""
import argparse
import json
from pathlib import Path

from src.methods.g_designer import final, study
from src.paired_execution import read_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--deployment-plan',type=Path,required=True,help='Reviewed development deployment manifest directory')
    p.add_argument('--checkpoints',type=Path,required=True,help='Six benchmark to checkpoint-directory bindings')
    p.add_argument('--cohort-config',default='configs/final_test_cohort.yaml')
    p.add_argument('--budget-usd',required=True,help='Proposed cap only; does not authorize spending')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sample',action='store_true')
    for name in ('check','preflight'):
        p=sub.add_parser(name);p.add_argument('--plan',type=Path,required=True)
    for name in ('score','report'):
        p=sub.add_parser(name);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('graph-preflight');p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('authorize');p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--funding-confirmed',action='store_true')
    p=sub.add_parser('run');p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--authorization-file',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--scope',choices=('full','poster'),default='full')
    args=parser.parse_args()
    try:
        if args.command=='prepare':
            deployment=read_json(args.deployment_plan/'manifest.json')
            # The old executable hash stays historical; deployment identities are
            # independently rebound to today's source and the complete final cohort.
            policy=None
            if args.sample:
                from src.methods.g_designer.policy import Policy
                policy=Policy(**deployment['policy'])
            result=final.prepare(args.output,checkpoints=read_json(args.checkpoints),
                cohort_config=args.cohort_config,budget_usd=args.budget_usd,policy=policy,sample=args.sample,
                **{k:deployment[k] for k in ('upstream_path','embedding_path','tool_context','tool_image','evaluator','generation')})
        elif args.command=='check':result=final.summary(final.check(args.plan)[0])
        elif args.command=='preflight':result=final.preflight(args.plan)
        elif args.command=='authorize':result=final.authorize(args.plan,args.output,funding_confirmed=args.funding_confirmed)
        elif args.command in {'run','graph-preflight'}:
            from src.methods.g_designer import final_execution
            result=(final_execution.run(args.plan,args.output,authorization_file=args.authorization_file,resume=args.resume,scope=getattr(args,'scope','full'))
                    if args.command=='run' else final_execution.graph_preflight(args.plan,args.output))
        else:
            final.check(args.output/'plan')
            result=study.score(args.output) if args.command=='score' else study.report(args.output)
        print(json.dumps(result,indent=2))
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,ImportError) as exc:
        parser.exit(1,f'G-Designer final-test operation stopped: {exc}\n')


if __name__=='__main__':main()
