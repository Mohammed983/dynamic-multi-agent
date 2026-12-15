"""Drain the existing coordinator at G-Designer, omit DySCo, retain TodyComm funding.

No native executable, response, budget, call ceiling or historical hash is edited.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT/'results/single_worker_timing_recovery_20261214_v2'
CONTROL = OUTPUT/'skip_dysco_handoff'
EXPECTED = ['vanilla','cot','self_consistency','fully_connected','empty','ring','static_sparse',
            'dytopo','st_evo','agentprune','g_designer','todycomm']


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(value,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=raw:raise RuntimeError('Immutable handoff evidence differs.')
        return
    with path.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())


def frozen(output):
    p=read(output/'plan.json')
    for name,h in p['source'].items():
        if digest(output/'source'/name)!=h:raise RuntimeError('Frozen study source changed.')
    return p


def live(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return True


def prepare(output=OUTPUT, control=CONTROL):
    output=Path(output).resolve();control=Path(control).resolve()
    if control.exists():raise RuntimeError('Handoff already prepared; inspect its status.')
    p=frozen(output)
    receipt=output/'funding_receipt.json';r=read(receipt)
    if r['plan_id']!=p['plan_id'] or r['workers']!=1 or not r['funding_confirmed'] or 'todycomm' not in r['methods']:
        raise RuntimeError('Existing one-worker TodyComm funding is absent.')
    if (output/'dysco/started.json').exists() or (output/'todycomm/started.json').exists():
        raise RuntimeError('DySCo/TodyComm already started; inspect before changing scope.')
    lock=output/'supervisor/writer.lock'
    if not lock.exists() or not live(int(lock.read_text())):
        raise RuntimeError('Original supervisor is not active; inspect its results first.')
    control.mkdir(parents=True)
    source=control/'coordinator.py';source.write_bytes(Path(__file__).read_bytes());source.chmod(0o444)
    plan=dict(purpose='omit_unstarted_dysco_at_method_boundary',output=str(output),
        study_plan_id=p['plan_id'],funding_receipt_sha256=digest(receipt),source_sha256=digest(source),
        original_supervisor_pid=int(lock.read_text()),requested_methods=EXPECTED,excluded_methods=['dysco'],
        finish_through='g_designer',remaining_method='todycomm',question_workers=1,
        reuse_existing_funding=True,new_call_allowance=0,new_budget_allowance=0,
        todycomm_budget_nano_usd=r['budgets']['todycomm'],todycomm_call_cap=r['call_caps']['todycomm'],
        created_utc=datetime.now(timezone.utc).isoformat())
    save(control/'plan.json',plan)
    return plan


def validate(plan,control):
    output=Path(plan['output']);p=frozen(output)
    if p['plan_id']!=plan['study_plan_id'] or digest(control/'coordinator.py')!=plan['source_sha256']:
        raise RuntimeError('Handoff source/study binding changed.')
    receipt=output/'funding_receipt.json'
    if digest(receipt)!=plan['funding_receipt_sha256']:
        raise RuntimeError('Existing receipt changed.')
    r=read(receipt)
    if datetime.now(timezone.utc)>=datetime.fromisoformat(r['expires_at']):raise RuntimeError('Funding receipt expired.')
    if plan['question_workers']!=1 or plan['excluded_methods']!=['dysco'] or plan['requested_methods']!=EXPECTED:
        raise RuntimeError('Scope changed.')
    if (r['budgets']['todycomm']!=plan['todycomm_budget_nano_usd'] or
            r['call_caps']['todycomm']!=plan['todycomm_call_cap'] or plan['new_budget_allowance'] or plan['new_call_allowance']):
        raise RuntimeError('Existing budget/call allowance changed.')
    return output


def boundary(output,control,plan,*,sleep=time.sleep,signal_fn=os.kill):
    """Wait for a durable complete G-Designer trial before touching the supervisor."""
    supervisor=plan['original_supervisor_pid'];marker=output/'g_designer/complete.json'
    while not marker.exists():
        if (output/'dysco/started.json').exists():raise RuntimeError('DySCo started before handoff.')
        if (control/'STOP').exists():raise RuntimeError('Handoff cancelled.')
        if not live(supervisor):raise RuntimeError('Supervisor stopped before G-Designer completed; inspect results.')
        sleep(1)
    validate(plan,control)
    if (output/'dysco/started.json').exists() or (output/'todycomm/started.json').exists():
        raise RuntimeError('Another method started; no duplicate dispatch.')
    lock=output/'supervisor/writer.lock'
    if not lock.exists() or int(lock.read_text())!=supervisor:raise RuntimeError('Supervisor identity changed.')
    # There is a 60-second inter-method gap plus reporting. Stop the parent,
    # not an active generation process; allow normal drain and report writes.
    signal_fn(supervisor,signal.SIGINT)
    deadline=time.monotonic()+600
    while lock.exists() or (output/'active_method/writer.lock').exists():
        if time.monotonic()>deadline:raise RuntimeError('Coordinator did not drain; do not launch another worker.')
        sleep(1)
    if not marker.exists() or (output/'g_designer/interrupted.json').exists():
        raise RuntimeError('G-Designer is not a complete eligible trial.')
    if (output/'dysco/started.json').exists():raise RuntimeError('DySCo began; inspect before proceeding.')
    save(control/'boundary_drained.json',dict(g_designer_complete=True,dysco_started=False,
        supervisor_pid=supervisor,finished_utc=datetime.now(timezone.utc).isoformat()))


def run(control):
    control=Path(control).resolve();plan=read(control/'plan.json');output=validate(plan,control)
    project=Path(read(output/'plan.json')['project_root'])
    lock=control/'writer.lock'
    fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    child=None;handlers={}
    try:
        print('Waiting for G-Designer to finish; DySCo will be omitted; existing one-worker trials continue.',flush=True)
        boundary(output,control,plan)
        if (control/'STOP').exists():raise RuntimeError('Handoff cancelled.')
        validate(plan,control)
        if (output/'todycomm/started.json').exists():raise RuntimeError('TodyComm already started; do not replay.')
        # Use the SAME immutable worker, output, receipt, ledger cap and budget.
        command=[sys.executable,'-u',str(output/'source/experiments/single_worker_timing.py'),
            'worker','--output',str(output),'--method','todycomm','--receipt',str(output/'funding_receipt.json')]
        env=dict(os.environ,DMA_KEY_FILE=str(project/'.env'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
            TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        def stop(*args):
            if child and child.poll() is None:child.send_signal(signal.SIGINT)
            raise RuntimeError('Operator stopped handoff; preserve all partial evidence.')
        handlers={s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
        log=output/'todycomm/run.log';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as f:
            child=subprocess.Popen(command,cwd=project,env=env,stdout=f,stderr=subprocess.STDOUT)
            print('Started TodyComm: ONE worker; DySCo skipped; original funding retained.',flush=True)
            status=child.wait()
        # Keep the original all-13 report honest; publish a separate scope-12 view.
        reporting=[sys.executable,'-u',str(output/'source/experiments/resume_single_worker_timing_v2.py'),
            'report','--output',str(output)]
        subprocess.run(reporting,cwd=project,check=True)
        latest=sorted(output.glob('combined_report_*.json'))[-1];full=read(latest)
        result=dict(purpose='requested_timing_scope_without_dysco',source_report=str(latest),
            excluded_methods=['dysco'],requested_methods=EXPECTED,question_workers=1,
            requested_scope_complete=all(full['methods'][m]['primary_eligible'] for m in EXPECTED),
            methods={m:full['methods'][m] for m in EXPECTED},
            cumulative_known_cost_usd=full['cumulative_known_cost_usd'],todycomm_exit_code=status)
        save(control/'requested_scope_report.json',result)
        print('Requested 12-method scope complete='+str(result['requested_scope_complete']),flush=True)
        return int(bool(status or not result['requested_scope_complete']))
    except BaseException as exc:
        save(control/'stopped.json',dict(error_type=type(exc).__name__,reason=str(exc),automatic_retry=False))
        raise
    finally:
        if child and child.poll() is None:child.send_signal(signal.SIGINT);child.wait()
        for s,h in handlers.items():signal.signal(s,h)
        lock.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','start','run'])
    p.add_argument('--control',type=Path,default=CONTROL);a=p.parse_args()
    if a.command=='prepare':prepare(control=a.control);print('Prepared method-boundary handoff; no inference.')
    elif a.command=='run':return run(a.control)
    else:
        plan=read(a.control/'plan.json');validate(plan,a.control)
        if (a.control/'detached_launch.json').exists():raise RuntimeError('Handoff already launched.')
        with (a.control/'run.log').open('ab') as f:
            child=subprocess.Popen(['/usr/bin/caffeinate','-is',sys.executable,'-u',str(a.control/'coordinator.py'),
                'run','--control',str(a.control.resolve())],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        save(a.control/'detached_launch.json',dict(pid=child.pid,log=str(a.control/'run.log')))
        print('Handoff watcher detached PID '+str(child.pid))
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        raise SystemExit('DySCo skip handoff stopped: '+str(exc))
