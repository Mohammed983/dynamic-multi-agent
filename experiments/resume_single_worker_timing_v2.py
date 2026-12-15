"""Prepare or explicitly launch the reviewed single-worker method-boundary recovery."""
import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','check','report','run','detach'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--funding-confirmed',action='store_true')
    p.add_argument('--restart-interrupted-trial',action='store_true')
    p.add_argument('--budget-usd-per-method')
    p.add_argument('--key-file',type=Path)
    a=p.parse_args();project=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(project))
    if a.command != 'prepare':
        packet=json.loads((a.output/'plan.json').read_text());capsule=a.output.resolve()/'source'
        for name,h in packet['source'].items():
            if hashlib.sha256((capsule/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Capsule changed.')
        if project!=capsule:
            os.execv(sys.executable,[sys.executable,'-u',str(capsule/'experiments/resume_single_worker_timing_v2.py'),*sys.argv[1:]])
        os.environ['DMA_FROZEN_ROOT']=str(capsule)
        from experiments.frozen_launch import bind_project_data
        bind_project_data(packet['project_root'],packet['source'])
    from src.runtime_timing import serial_recovery_v2 as r
    if a.command=='prepare':
        r.prepare(a.output);print('Prepared offline: reuse seven complete methods; fresh DyTopo + five unstarted methods; ONE worker; zero provider calls.')
    elif a.command=='check':
        r.check(a.output);print('PASS: parent evidence bound; seven reused, six fresh trials; ONE worker; zero provider calls.')
    elif a.command=='report':
        path,report=r.report(a.output);print(str(path));print('complete='+str(report['complete']))
    elif a.command in ('run','detach'):
        budget=Decimal(a.budget_usd_per_method) if a.budget_usd_per_method else None
        if not a.funding_confirmed or not a.restart_interrupted_trial or budget is None or not budget.is_finite() or budget<=0:
            p.error('Requires --funding-confirmed --restart-interrupted-trial --budget-usd-per-method USD')
        if a.command=='run':
            return r.launch(a.output,funding=True,restart=True,budget=budget,key_file=a.key_file)
        r.check(a.output)
        output=a.output.resolve()
        if (output/'detached_launch.json').exists():raise RuntimeError('Detached recovery was already launched; inspect logs instead.')
        command=['/usr/bin/caffeinate','-is',sys.executable,'-u',str(output/'source/experiments/resume_single_worker_timing_v2.py'),
            'run','--output',str(output),'--funding-confirmed','--restart-interrupted-trial',
            '--budget-usd-per-method',str(budget),'--key-file',str((a.key_file or Path(packet['project_root'])/'.env').resolve())]
        with (output/'supervisor.log').open('ab') as f:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        from src.runtime_timing.serial import save
        save(output/'detached_launch.json',dict(pid=child.pid,log=str(output/'supervisor.log')))
        print('Detached PID '+str(child.pid)+'; log='+str(output/'supervisor.log'))
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        raise SystemExit('Single-worker recovery stopped: '+type(exc).__name__)
