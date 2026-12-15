"""Credential-free timing membership, preparation, verification and estimation."""
import argparse
import json
from pathlib import Path


def main():
    from experiments.parallel_sample_580_offline import disable_network
    disable_network()
    from src.runtime_timing import membership,plans,reporting
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['freeze','inventory','prepare','check','score','estimate','test','review-recovery','prepare-recovery'])
    p.add_argument('--design',type=Path,default=membership.DESIGN)
    p.add_argument('--membership',type=Path,default=membership.DEFAULT)
    p.add_argument('--parent',type=Path)
    p.add_argument('--native-bindings',type=Path)
    p.add_argument('--evidence',type=Path)
    p.add_argument('--repair-verification',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--target',type=Path)
    p.add_argument('--report',type=Path)
    p.add_argument('--review',type=Path)
    p.add_argument('--policy',type=Path)
    p.add_argument('--bootstrap-draws',type=int,default=10000)
    p.add_argument('--bootstrap-seed',type=int,default=20261213)
    args=p.parse_args()
    if args.command=='test':
        import pytest
        return pytest.main(['-q','tests/test_runtime_timing.py','tests/test_parallel_repair.py',
            '--basetemp=/private/tmp/runtime_timing_tests','--tb=short'])
    if args.command=='review-recovery':
        from src.runtime_timing.recovery import audit
        r=audit(args.parent,args.output)
    elif args.command=='prepare-recovery':
        from src.runtime_timing.recovery import prepare
        r=prepare(args.review,args.policy,args.output)
    elif args.command=='freeze':r=membership.freeze(args.membership,args.design)
    elif args.command=='inventory':r=plans.inventory(args.membership,args.parent,args.output)
    elif args.command=='prepare':r=plans.prepare(args.membership,args.native_bindings,args.evidence,args.repair_verification,args.output)
    elif args.command=='check':r=plans.check(args.output)
    elif args.command=='score':
        from src.runtime_timing.runtime import score_saved
        r=score_saved(args.output)
    else:
        if args.target:
            from src.arithmetic_data import ROOT,digest
            if digest(args.target)!=digest(ROOT/'configs/final_test_sample_580.yaml'):raise ValueError('Estimator target must be the locked 580 sample.')
        r=reporting.report(args.output,args.report,draws=args.bootstrap_draws,seed=args.bootstrap_seed)
    print(json.dumps({k:v for k,v in r.items() if k in ('plan_id','membership_id','inventory_id','additional_call_bound','purpose','provider_calls_made')},indent=2))
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        raise SystemExit('Offline timing stopped: '+type(exc).__name__+': '+str(exc))
