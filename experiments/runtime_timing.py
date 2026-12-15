"""Separately funded sequential validation timing; preparation is always offline."""
import argparse
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['run','worker'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--funding-decision',type=Path)
    p.add_argument('--funding-confirmed',action='store_true')
    p.add_argument('--method')
    p.add_argument('--receipt',type=Path)
    p.add_argument('--key-file',type=Path)
    args=p.parse_args()
    if args.command=='run':
        from src.parallel_eval.launch_support import command_started
        command_started(args.output,'experiments.runtime_timing')
    if args.command=='run' and (not args.funding_confirmed or not args.funding_decision):
        p.error('run requires an explicit timing funding decision and --funding-confirmed')
    from src.parallel_eval.launch_support import ensure_frozen,load_key
    ensure_frozen(args.output,'experiments.runtime_timing',sys.argv[1:])
    from src.runtime_timing.runtime import launch,run_worker
    if args.command=='worker':
        if not args.method or not args.receipt or not args.key_file:p.error('internal worker requires method, receipt and key file')
        load_key(args.key_file);run_worker(args.output,args.method,args.receipt);return 0
    return launch(args.output,args.funding_decision,funding=args.funding_confirmed,key_file=args.key_file)


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        raise SystemExit('Timing stopped: '+type(exc).__name__+': '+str(exc))
