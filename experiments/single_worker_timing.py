"""Offline preparation/checking and explicit paid single-worker timing launch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'check', 'run', 'worker', 'report', 'detach'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--funding-confirmed', action='store_true')
    parser.add_argument('--budget-usd-per-method', type=str)
    parser.add_argument('--key-file', type=Path)
    parser.add_argument('--method')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    # All live/check/report operations execute the immutable prepared capsule.
    if args.command not in ('prepare', 'detach'):
        p = json.loads((args.output/'plan.json').read_text())
        capsule = args.output.resolve()/'source'
        for name, expected in p['source'].items():
            if hashlib.sha256((capsule/name).read_bytes()).hexdigest() != expected:
                raise RuntimeError('Frozen source changed.')
        if project != capsule:
            os.execv(sys.executable, [sys.executable, '-u', str(capsule/'experiments/single_worker_timing.py'), *sys.argv[1:]])
        os.environ['DMA_FROZEN_ROOT'] = str(capsule)
        from experiments.frozen_launch import bind_project_data
        bind_project_data(p['project_root'], p['source'])
    from src.runtime_timing.serial import prepare, check, launch, worker, summarize
    if args.command == 'prepare':
        p = prepare(args.output)
        print('Prepared; provider calls=0; question workers=1; methods='+str(len(p['methods'])))
    elif args.command == 'check':
        p = check(args.output)
        print('PASS: one worker, one method, 120 measured + 24 warm-ups per method; provider calls=0')
        print('Plan: '+p['plan_id'])
    elif args.command == 'report':
        path, report = summarize(args.output)
        print(str(path)); print('Complete: '+str(report['complete']))
    elif args.command == 'worker':
        if not args.method or not args.receipt:
            parser.error('worker requires method and receipt')
        worker(args.output, args.method, args.receipt)
    elif args.command == 'run':
        from decimal import Decimal
        budget = Decimal(args.budget_usd_per_method) if args.budget_usd_per_method else None
        if budget is not None and not budget.is_finite():
            parser.error('Budget must be finite')
        return launch(args.output, funding=args.funding_confirmed, budget_usd=budget, key_file=args.key_file)
    elif args.command == 'detach':
        # New session ignores terminal hangup. Save PID/log paths before returning.
        import signal
        import subprocess
        check(args.output)
        if not args.funding_confirmed or not args.budget_usd_per_method:
            parser.error('detach requires --funding-confirmed and --budget-usd-per-method')
        output = args.output.resolve()
        command = ['/usr/bin/caffeinate', '-is', sys.executable, '-u',
            str(output/'source/experiments/single_worker_timing.py'), 'run', '--output', str(output),
            '--funding-confirmed', '--budget-usd-per-method', args.budget_usd_per_method,
            '--key-file', str((args.key_file or project/'.env').resolve())]
        log = output/'supervisor.log'
        with log.open('ab') as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        from src.runtime_timing.serial import save
        save(output/'detached_launch.json', dict(pid=child.pid, log=str(log), command_excludes_credentials=True))
        print('Started detached, caffeinate-protected job PID '+str(child.pid))
        print('Log: '+str(log)); print('Keep AC power and lid open; caffeinate does not override lid sleep.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        # Safe category only: never print environment values or SDK exception blobs.
        raise SystemExit('Single-worker timing stopped: '+type(exc).__name__)
