"""Reviewed method-boundary continuation; complete trials reused, censored trial retained."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time

from ..arithmetic_data import ROOT, digest, object_hash
from ..method_execution import writer
from ..parallel_eval.broker import Broker, MODEL
from . import serial

PARENT = ROOT/'results/single_worker_timing_20261214_v1'
PREVIOUS = ROOT/'results/single_worker_timing_recovery_20261214_v1'
REUSED = ('vanilla', 'cot', 'self_consistency', 'fully_connected', 'empty', 'ring', 'static_sparse')
ACTIVE = ('dytopo', 'st_evo', 'agentprune', 'g_designer', 'dysco', 'todycomm')


def parent_audit(parent):
    """Bind all seven valid trials and both retained censored epochs."""
    previous = PREVIOUS.resolve()
    command = [sys.executable, '-u', str(previous/'source/experiments/resume_single_worker_timing.py'),
        'check', '--output', str(previous)]
    verified = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if verified.returncode:
        raise ValueError('Frozen preceding recovery check failed: '+verified.stdout+verified.stderr)
    if list(previous.glob('**/writer.lock')) or list(PARENT.glob('**/writer.lock')):
        raise ValueError('A parent is still active; do not duplicate inference.')
    packet = serial.read(previous/'plan.json')
    lineage = serial.read(previous/'recovery.json')
    report_path = sorted(previous.glob('combined_report_*.json'))[-1]
    report = serial.read(report_path)
    if report['plan_id'] != packet['plan_id'] or report['recovery_id'] != lineage['recovery_id']:
        raise ValueError('Preceding report/plan identity differs.')
    bound = dict(lineage['audit']['files'])
    for f in [previous/'plan.json',previous/'recovery.json',report_path]:
        bound[str(f)] = digest(f)
    accounting = {}; evidence = {}
    for method in (*REUSED, 'dytopo'):
        root = Path(report['methods'][method]['evidence_root'])
        if method == 'dytopo':root = previous/method
        evidence[method] = str(root)
        broker = Broker(root); broker.verify(); status = broker.status()[method]
        accounting[method] = dict(status)
        with broker.read() as db:
            accounting[method]['physical_calls'] = db.execute('SELECT count(*) FROM calls WHERE started IS NOT NULL').fetchone()[0]
            if db.execute('SELECT count(*) FROM calls WHERE state!="response"').fetchone()[0]:
                raise ValueError('Unresolved request requires a separate exact review; no replacements authorized.')
            outcomes = {r['key']:r['sha256'] for r in db.execute('SELECT key,sha256 FROM outcomes')}
        if status['held']:raise ValueError('Unknown charges remain.')
        if method in REUSED:
            if (not report['methods'][method]['primary_eligible'] or status['committed'] != 144 or status['halt'] or
                    not (root/'complete.json').exists() or (root/'interrupted.json').exists()):
                raise ValueError('A proposed reused trial is incomplete/interrupted.')
            expected = {i['key']:i for i in serial.read(previous/'membership.json')['items']}
            complete = serial.read(root/'complete.json')
            traces = [serial.read(f) for f in (root/'traces').glob('*.json')]
            if len(traces)!=144 or {t['key'] for t in traces}!=set(expected) or set(outcomes)!=set(expected):
                raise ValueError('Reused trial membership differs.')
            if any(not t['complete'] or t['cached'] or t.get('sleep_detected') or t['workers']!=1 or
                    t['session']!=complete['session'] or t['outcome_sha256']!=outcomes[t['key']] or
                    any(t[k]!=expected[t['key']][k] for k in ('benchmark','phase')) for t in traces):
                raise ValueError('Reused trace/session/outcome binding differs.')
        elif not (root/'measurement_interrupted.json').exists() or (root/'complete.json').exists():
            raise ValueError('Expected the named censored DyTopo trial.')
        for f in root.rglob('*'):
            if f.is_file() and f.suffix in ('.json','.jsonl'):bound[str(f)]=digest(f)
        with broker.read() as db:
            bound[str(root/'controller.event_head')]=dict(db.execute('SELECT id,sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone())
    if any((previous/m/'started.json').exists() for m in ACTIVE if m!='dytopo'):
        raise ValueError('A supposedly unstarted method has begun; review first.')
    # Include BOTH old interrupted trials. Never reset paid cost/call counters.
    new_known = sum(Broker(previous/m).status()[m]['known'] for m in ('static_sparse','dytopo'))
    historic_nanos = sum(v['known'] for v in lineage['audit']['accounting'].values())+new_known
    if abs(historic_nanos/1e9-report['cumulative_known_cost_usd']) > 1e-9:
        raise ValueError('Historical cost lineage differs.')
    return dict(parent=str(previous),parent_plan_id=packet['plan_id'],files=bound,
        reused_methods=list(REUSED),fresh_trial_methods=list(ACTIVE),accounting=accounting,
        reused_evidence=evidence,parent_report=str(report_path),historical_known_nano_usd=historic_nanos,
        provider_calls_made=0)


def prepare(output):
    audit = parent_audit(PARENT)
    decision = serial.read(ROOT/'configs/single_worker_timing_recovery_20261214_v2.json')
    if decision['reused_complete_methods'] != list(REUSED) or decision['fresh_method_trials'] != list(ACTIVE):
        raise ValueError('Recovery decision changed.')
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a fresh recovery directory.')
    original = serial.read(PARENT/'plan.json')
    output.mkdir(parents=True)
    shutil.copyfile(PARENT/'membership.json', output/'membership.json')
    shutil.copytree(PARENT/'native_st_evo', output/'native_st_evo')
    # Preserve every original executable byte. Only add recovery orchestration;
    # scientific workspace edits are deliberately excluded from this study.
    source = dict(original['source'])
    additions = ['src/runtime_timing/serial_recovery_v2.py', 'experiments/resume_single_worker_timing_v2.py',
        'experiments/resume_single_worker_timing_v2.sh', 'configs/single_worker_timing_recovery_20261214_v2.json']
    if set(additions) & set(source):
        raise ValueError('Recovery additions unexpectedly overlap frozen scientific sources.')
    for name, expected in original['source'].items():
        old = PARENT/'source'/name
        if digest(old) != expected:
            raise ValueError('Original source capsule changed.')
        target = output/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, target)
    for name in additions:
        target = output/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        source[name] = digest(target)
    p = dict(original, source=source, output_root=str(output))
    p['methods'] = [dict(row, asset_path=str(output/'native_st_evo')) if row['method']=='st_evo' else dict(row)
        for row in original['methods']]
    p.pop('plan_id')
    p['plan_id'] = object_hash(p)
    serial.save(output/'plan.json', p)
    for f in (output/'source').rglob('*'):
        if f.is_file():f.chmod(0o444)
    for d in sorted((f for f in (output/'source').rglob('*') if f.is_dir()), key=lambda x:len(x.parts), reverse=True):
        d.chmod(0o555)
    (output/'source').chmod(0o555)
    # Separate immutable binding, without changing either study's plan/hash.
    recovery = dict(purpose='single_worker_method_boundary_recovery', decision=decision, plan_id=p['plan_id'],
        audit=audit, workers=1, active_methods_at_once=1, retained_interrupted_method='dytopo',
        fresh_dytopo_call_cap=next(r['cap'] for r in p['methods'] if r['method']=='dytopo'),
        previous_dytopo_physical_calls=audit['accounting']['dytopo']['physical_calls'], unknown_request_replacement_allowance=0,
        requires_explicit_fresh_interrupted_trial_confirmation=True, provider_calls_made=0)
    recovery['recovery_id'] = object_hash(recovery)
    serial.save(output/'recovery.json', recovery)
    return recovery


def check(output):
    output = Path(output).resolve()
    p = serial.check(output)
    r = serial.read(output/'recovery.json')
    if r['decision'] != serial.read(output/'source/configs/single_worker_timing_recovery_20261214_v2.json'):
        raise ValueError('Recovery decision mismatch.')
    if r['plan_id'] != p['plan_id'] or r['recovery_id'] != object_hash({k:v for k,v in r.items() if k!='recovery_id'}):
        raise ValueError('Recovery binding corrupt.')
    # Pin the complete reused trials and the historical censored attempt.
    for name, expected in r['audit']['files'].items():
        if name.endswith('/controller.event_head'):
            with Broker(Path(name).parent).read() as db:
                actual = dict(db.execute('SELECT id,sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone())
            if actual != expected:
                raise ValueError('Parent controller changed.')
        elif digest(Path(name)) != expected:
            raise ValueError('Parent evidence changed.')
    if r['audit']['reused_methods'] != list(REUSED) or r['audit']['fresh_trial_methods'] != list(ACTIVE):
        raise ValueError('Recovery method scope changed.')
    return p, r


def report(output):
    output = Path(output).resolve()
    p, r = check(output)
    _, fresh = serial.summarize(output)
    parent = serial.read(r['audit']['parent_report'])
    methods = {}
    for method in REUSED:
        methods[method] = dict(parent['methods'][method], evidence_root=r['audit']['reused_evidence'][method],
            collection='complete_original_single_worker_trial')
    for method in ACTIVE:
        methods[method] = dict(fresh['methods'][method], evidence_root=str(output/method),
            collection='fresh_recovery_trial')
    result = dict(plan_id=p['plan_id'], recovery_id=r['recovery_id'], workers=1, methods=methods,
        complete=all(v['primary_eligible'] for v in methods.values()),
        retained_censored_trial=str(Path(r['audit']['parent'])/'dytopo'),
        note='Seven complete single-worker trials reused. Both interrupted Static sparse and DyTopo trials remain diagnostic and charged. New whole DyTopo trial is measured separately. Collection epochs differ.')
    result['historical_known_cost_usd'] = r['audit']['historical_known_nano_usd']/1e9
    result['fresh_known_cost_usd'] = sum(Broker(output/m).status()[m]['known'] for m in ACTIVE if (output/m/'controller.sqlite3').exists())/1e9
    result['cumulative_known_cost_usd'] = result['historical_known_cost_usd']+result['fresh_known_cost_usd']
    path = output/f'combined_report_{time.time_ns()}.json'
    serial.save(path, result)
    return path, result


def launch(output, *, funding=False, restart=False, budget=None, key_file=None):
    from ..parallel_eval.launch_support import load_key
    if not funding or not restart or budget is None or not budget.is_finite() or budget <= 0:
        raise ValueError('Explicit funding, per-method cap and fresh DyTopo trial confirmation required.')
    output = Path(output).resolve()
    p, r = check(output)
    with writer(output/'supervisor'):
        if any((output/m/'started.json').exists() for m in ACTIVE):
            raise ValueError('Recovery already started; no automatic replay of interrupted measurements.')
        load_key(key_file or ROOT/'.env')
        receipt = output/'funding_receipt.json'
        nanos = int(budget*1_000_000_000)
        if nanos <= 0:
            raise ValueError('Budget must be at least one nano-USD.')
        serial.save(receipt, dict(purpose=serial.PURPOSE, plan_id=p['plan_id'], output=str(output),
            workers=1, active_methods_at_once=1, funding_confirmed=True, new_replacement_allowance=0,
            recovery_id=r['recovery_id'], fresh_interrupted_trial_confirmed=True,
            model=MODEL, rpm=500, reserved_tpm=200000, methods=list(ACTIVE),
            budgets={m:nanos for m in ACTIVE}, call_caps={x['method']:x['cap'] for x in p['methods'] if x['method'] in ACTIVE},
            expires_at=(datetime.now(timezone.utc)+timedelta(hours=72)).isoformat()))
        child = None
        stopped = threading.Event()
        def stop(*args):
            stopped.set()
            if child and child.poll() is None:
                child.send_signal(signal.SIGINT)
        old = {sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        status = 0
        try:
            for method in ACTIVE:
                if child:
                    # Interruptible waiting; never block operator stop for a full minute.
                    for _ in range(120):
                        if stopped.is_set():break
                        time.sleep(.5)
                if stopped.is_set() or (output/'STOP').exists():
                    status = 1; break
                log = output/method/'run.log';log.parent.mkdir(parents=True,exist_ok=True)
                env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
                command = [sys.executable,'-u',str(output/'source/experiments/single_worker_timing.py'),
                    'worker','--output',str(output),'--method',method,'--receipt',str(receipt)]
                with log.open('a') as f:
                    child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
                    print(f'Started {method}: ONE worker; log={log}',flush=True)
                    status = child.wait()
                path, result = report(output)
                print(f'Combined report: {path}; complete={result["complete"]}',flush=True)
                if status:break
        finally:
            if child and child.poll() is None:
                child.send_signal(signal.SIGINT);child.wait()
            for sig,handler in old.items():signal.signal(sig,handler)
            path, result = report(output)
            print(f'Combined report: {path}; complete={result["complete"]}',flush=True)
        return int(bool(status or stopped.is_set() or not result['complete']))
