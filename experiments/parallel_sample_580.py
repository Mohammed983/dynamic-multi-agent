"""Prepare/check offline, then explicitly launch the six-method parallel sample."""
import argparse
import json
from pathlib import Path
from src.parallel_eval.preparation import DEFAULT,prepare,load
from src.parallel_eval.broker import Broker,METHODS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','status','run','worker'])
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--receipt',type=Path)
    parser.add_argument('--key-file',type=Path)
    parser.add_argument('--funding-confirmed',action='store_true')
    parser.add_argument('--confirm-exact-failed-request-replacement',action='store_true')
    args=parser.parse_args()
    if args.command=='run':
        from src.parallel_eval.launch_support import command_started
        command_started(args.output,'experiments.parallel_sample_580')
    try:
        if args.command=='prepare':
            raise ValueError('Legacy initial preparation retired; use offline audit-parent and continue-repaired.')
        if args.command=='check':
            p=load(args.output);Broker(args.output).verify()
            print(json.dumps(dict(plan_id=p['plan_id'],provider_calls_made=0,methods=Broker(args.output).status()),indent=2));return 0
        if args.command=='status':print(json.dumps(Broker(args.output).status(),indent=2));return 0
        from src.parallel_eval.launch_support import ensure_frozen,load_key
        import sys
        ensure_frozen(args.output,'experiments.parallel_sample_580',sys.argv[1:])
        from src.parallel_eval.runner import launch,run_method
        if args.command=='worker':
            if not args.method or not args.receipt:parser.error('worker needs --method and --receipt')
            if args.key_file:load_key(args.key_file)
            print(json.dumps(run_method(args.output,args.method,args.receipt),indent=2));return 0
        return launch(args.output,funding=args.funding_confirmed,replacements=args.confirm_exact_failed_request_replacement,key_file=args.key_file)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        # Exceptions from providers never expose raw SDK diagnostics or secrets.
        parser.exit(1,f'Parallel evaluation stopped: {type(exc).__name__}: {exc}\n')

if __name__=='__main__':raise SystemExit(main())
