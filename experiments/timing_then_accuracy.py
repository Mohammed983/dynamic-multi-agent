"""Terminal-only orchestration of frozen timing and remaining accuracy packets.

Uses only the standard library. Native code runs in its existing verified source
capsules; this coordinator never loads a key or changes a scientific setting.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import sqlite3
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'results/timing_then_accuracy_20261213_v1'
METHODS = ('dytopo', 'st_evo', 'agentprune', 'g_designer', 'dysco', 'todycomm')
SOURCES = ('experiments/timing_then_accuracy.py', 'experiments/run_timing_then_accuracy.sh')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value, *, replace=False):
    path = Path(path)
    target = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp') if replace else path
    with target.open('x') as handle:
        os.chmod(target, 0o600)
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    if replace:
        os.replace(target, path)


def verify_packet(root, purpose, *, verify_source=True):
    root = Path(root).resolve(); packet = read(root/'plan.json')
    if (packet.get('schema') != 2 or packet.get('purpose') != purpose or
            packet.get('output_root') != str(root) or
            identity({k:v for k,v in packet.items() if k!='plan_id'}) != packet.get('plan_id') or
            read(root/'prepared.json').get('plan_id') != packet['plan_id'] or
            packet.get('workers_per_method') != 4):
        raise ValueError('Prepared packet identity, purpose, root or worker binding differs: '+str(root))
    if verify_source:
        for name, checksum in packet['source'].items():
            if digest(root/'source'/name) != checksum:
                raise ValueError('Frozen source changed: '+name)
    return packet


def prepare(output, timing, accuracy, funding_decision, key_file):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a fresh pipeline output; existing records are preserved.')
    timing, accuracy = Path(timing).resolve(), Path(accuracy).resolve()
    tp = verify_packet(timing, 'validation_timing')
    ap = verify_packet(accuracy, 'final_accuracy_continuation')
    if tp['project_root'] != ap['project_root'] or set(tp['active_methods']) != set(METHODS):
        raise ValueError('The two packets must bind the same project and six-method timing study.')
    if tp['source'] != ap['source']:
        raise ValueError('Timing and accuracy executable capsules differ.')
    decision = read(funding_decision)
    if decision.get('plan_id') != tp['plan_id'] or decision.get('purpose') != 'validation_timing':
        raise ValueError('Funding decision does not bind this timing packet.')
    output.mkdir(parents=True)
    project = Path(tp['project_root'])
    source = {name:digest(project/name) for name in SOURCES}
    for name in source:
        target = output/'source'/name; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((project/name).read_bytes()); target.chmod(0o444)
    for directory in [output/'source/experiments', output/'source']:
        directory.chmod(0o555)
    packet = dict(schema=1, purpose='timing_then_accuracy', output_root=str(output),
        project_root=str(project), python=platform.python_version(), source=source,
        timing=dict(root=str(timing), plan_id=tp['plan_id'], plan_sha256=digest(timing/'plan.json')),
        accuracy=dict(root=str(accuracy), plan_id=ap['plan_id'], plan_sha256=digest(accuracy/'plan.json')),
        funding_decision=dict(path=str(Path(funding_decision).resolve()), sha256=digest(funding_decision)),
        key_file=str(Path(key_file).resolve()), bootstrap_draws=10000, bootstrap_seed=20261213,
        stages=['validation_timing', 'standalone_estimates', 'parallel_accuracy', 'completion_audit'],
        policy='attach_live_runs; never_restart_partial_timing; no_new_failure_retries; preserve_paid_evidence_and_caps',
        timing_call_caps={r['method']:r['cap'] for r in tp['methods']},
        accuracy_budgets={r['method']:r['budget'] for r in ap['methods']},
        accuracy_call_caps={r['method']:r['cap'] for r in ap['methods']},
        provider_calls_made=0, funding_receipts_created=0)
    packet['pipeline_id'] = identity(packet); write(output/'pipeline.json', packet)
    return packet


def load(output):
    output = Path(output).resolve(); packet = read(output/'pipeline.json')
    if (packet.get('output_root') != str(output) or packet.get('purpose') != 'timing_then_accuracy' or
            identity({k:v for k,v in packet.items() if k!='pipeline_id'}) != packet.get('pipeline_id') or
            packet['python'] != platform.python_version()):
        raise ValueError('Pipeline identity, root or Python changed.')
    for name, checksum in packet['source'].items():
        if digest(output/'source'/name) != checksum:
            raise ValueError('Pipeline source capsule changed.')
    for kind, purpose in [('timing','validation_timing'), ('accuracy','final_accuracy_continuation')]:
        row = packet[kind]; root = Path(row['root'])
        if digest(root/'plan.json') != row['plan_sha256']:
            raise ValueError('Bound '+kind+' plan changed.')
        bound = verify_packet(root, purpose)
        if bound['plan_id'] != row['plan_id']:
            raise ValueError('Bound plan ID changed.')
    if digest(packet['funding_decision']['path']) != packet['funding_decision']['sha256']:
        raise ValueError('Timing funding decision changed.')
    return packet


def snapshot(root):
    """Cheap RO WAL snapshot; no model import, journal scan or writer lock."""
    root = Path(root); sessions = [dict(file=str(p), value=read(p)) for p in sorted(root.glob('launch_*_timing.json'))]
    result = dict(exists=(root/'controller.sqlite3').exists(), methods=[], global_halt=None,
                  unresolved=0, new_dispatches=0, sessions=sessions,
                  supervisor_lock=(root/'supervisor/writer.lock').exists(), owner_alive=None)
    if result['supervisor_lock']:
        try:
            owner = (root/'supervisor/writer.lock').read_text().strip()
        except FileNotFoundError:
            result['supervisor_lock'] = False
            owner = ''
        if owner.isdecimal() and int(owner)>0:
            pid = int(owner); result['owner_pid'] = pid
            try:
                os.kill(pid, 0); result['owner_alive'] = True
            except ProcessLookupError:
                result['owner_alive'] = False
            except PermissionError:
                pass
    if result['exists'] and not (root/'controller.identity.json').exists():
        # Broker.create publishes identity only after committing the schema.
        result.update(exists=False, initializing=True)
    if not result['exists']:
        return result
    packet=read(root/'plan.json')
    result['launch_methods']=packet.get('timing_recovery',{}).get('new_trial_methods',list(METHODS))
    result['timing_recovery_id']=packet.get('timing_recovery',{}).get('review_id')
    connection = sqlite3.connect((root/'controller.sqlite3').resolve().as_uri()+'?mode=ro', uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute('BEGIN')
        result['identity'] = json.loads(connection.execute('SELECT value FROM meta WHERE key="identity"').fetchone()[0])
        result['global_halt'] = json.loads(connection.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0])
        result['methods'] = [dict(r) for r in connection.execute('''SELECT m.name,c.committed,c.scored,
            c.dispatched,m.base_calls,m.known,m.held,m.halt FROM methods m JOIN counts c ON m.name=c.name''')]
        result['unresolved'] = connection.execute('SELECT count(*) FROM calls WHERE state!="response"').fetchone()[0]
        result['new_dispatches'] = sum(r['dispatched'] for r in result['methods'])
    finally:
        connection.close()
    return result


def state(root, kind, plan_id):
    s = snapshot(root)
    if s['exists'] and (s['identity']['plan_id'] != plan_id or
            s['identity'].get('purpose') != ('validation_timing' if kind=='timing' else 'final_accuracy_continuation')):
        raise ValueError('Live controller identity differs from the bound plan.')
    if s['global_halt'] or any(r['halt'] for r in s['methods']):
        return 'failed', s
    if s['supervisor_lock']:
        return ('stale_lock' if s['owner_alive'] is False else 'running'), s
    target = 144 if kind=='timing' else 580
    complete = len(s['methods'])==6 and {r['name'] for r in s['methods']}==set(METHODS) and all(
        r['committed']==r['scored']==target for r in s['methods'])
    if s['sessions']:
        clean = False
        if kind=='timing' and len(s['sessions'])==1:
            launch = s['sessions'][0]['value']
            held={r['method']:r.get('held',0) for r in s['identity'].get('initial_methods',[])}
            clean = (launch.get('interrupted') is False and set(launch.get('methods',{}))==set(s.get('launch_methods',METHODS)) and
                all(type(v) is int and v==0 for v in launch['methods'].values()) and all(r['held']==held.get(r['name'],0) for r in s['methods']))
        elif kind=='accuracy':
            launch = s['sessions'][-1]['value']
            windows = launch.get('method_windows',{})
            clean = (launch.get('interrupted') is False and bool(windows) and
                     all(w.get('exit_code')==0 for w in windows.values()))
        return ('complete' if complete and clean and s['unresolved']==0 else 'failed'), s
    if list(Path(root).glob('*_approval.json')) or s['new_dispatches'] or s['unresolved']:
        return 'partial_without_supervisor', s
    if kind=='timing' and s['exists']:
        reused=s['identity'].get('reused_timing_methods',[])
        if (not s.get('timing_recovery_id') or s['identity'].get('timing_recovery_id')!=s['timing_recovery_id'] or
            any(r['committed']!=r['scored'] or r['committed']!=(144 if r['name'] in reused else 0) for r in s['methods'])):
            return 'partial_without_supervisor', s
    return 'ready', s


def failure_detail(root, snapshot_value):
    """Use safe error metadata, never raw provider diagnostics or task text."""
    failed={r['name']:r['halt'] for r in snapshot_value['methods'] if r['halt']}
    latest={}
    for file in (Path(root)/'telemetry').glob('*.jsonl'):
        for line in file.open():
            try:row=json.loads(line)
            except json.JSONDecodeError:continue
            method=row.get('method')
            if method in failed and row.get('operation')=='call_error' and row.get('phase')=='provider':
                if row.get('utc',0)>latest.get(method,{}).get('utc',0):latest[method]=row
    details=[]
    for method,reason in failed.items():
        row=latest.get(method,{});status=row.get('http_status')
        details.append(method+' halt='+reason+(' HTTP '+str(status) if type(status) is int else '')+
            '; worker log '+str(Path(root)/method/'run.log'))
    return ' | '.join(details)


@contextmanager
def exclusive(output):
    lock = Path(output)/'writer.lock'
    descriptor = os.open(lock, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    try:
        os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
        yield
    finally:
        lock.unlink()


class Pipeline:
    def __init__(self, output, packet, *, poll_seconds=30):
        self.output = Path(output); self.packet = packet; self.poll_seconds = poll_seconds
        self.child = None; self.stopped = False; self.stage = 'starting'; self.last_progress = None

    def log(self, message):
        line = '['+datetime.now().astimezone().isoformat(timespec='seconds')+'] '+message
        print(line, flush=True)
        with (self.output/'pipeline.log').open('a') as handle:
            os.chmod(handle.name, 0o600); handle.write(line+'\n'); handle.flush()

    def event(self, event, **fields):
        value = dict(time=now(), pipeline_id=self.packet['pipeline_id'], event=event, stage=self.stage, **fields)
        with (self.output/'events.jsonl').open('a') as handle:
            os.chmod(handle.name, 0o600); handle.write(json.dumps(value,sort_keys=True)+'\n'); handle.flush(); os.fsync(handle.fileno())
        write(self.output/'status.json', value, replace=True)

    def progress(self, kind, s):
        target = 144 if kind=='timing' else 580
        self.log(kind.upper()+': '+ ' | '.join(
            f"{r['name']} saved={r['committed']}/{target} scored={r['scored']} calls={r['base_calls']+r['dispatched']} "
            f"cost=${Decimal(r['known'])/Decimal(10**9):.6f} held=${Decimal(r['held'])/Decimal(10**9):.6f}"
            for r in s['methods']))
        self.event('progress', kind=kind, snapshot=s)

    def command(self, kind, module, *arguments):
        root = Path(self.packet[kind]['root'])
        return [sys.executable, '-u', str(root/'source/experiments/frozen_launch.py'), '--output', str(root),
                '--module', module, '--', *map(str, arguments)]

    def interrupt(self, *_):
        if not self.stopped:
            self.log('Stopping pipeline. Waiting for an owned child to drain; an attached external run is left running.')
        self.stopped = True
        if self.child is not None and self.child.poll() is None and getattr(self,'signaled_pid',None)!=self.child.pid:
            self.child.send_signal(signal.SIGINT)
            self.signaled_pid = self.child.pid

    def execute(self, label, command, *, kind=None):
        if self.stopped:
            raise InterruptedError('Pipeline interrupted.')
        log = self.output/(label+'.log')
        self.log('START '+label+'; detailed command output: '+str(log))
        self.event('command_started', label=label, command=command, log=str(log))
        environment = dict(os.environ)
        environment.pop('OPENAI_API_KEY', None)
        for key in ('DMA_FROZEN_ROOT','DMA_LAUNCH_CONTEXT','DMA_TIMING_WORKER_START','DMA_OFFLINE_VERIFY'):
            environment.pop(key, None)
        with log.open('a') as handle:
            os.chmod(log, 0o600)
            self.child = subprocess.Popen(command, cwd=self.packet['project_root'], env=environment,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            while self.child.poll() is None:
                if self.stopped:
                    self.interrupt()
                if kind:
                    self.progress(kind, snapshot(self.packet[kind]['root']))
                else:
                    self.log(label+' is running; output bytes='+str(log.stat().st_size))
                time.sleep(self.poll_seconds)
            code = self.child.wait(); self.child = None
        self.event('command_finished', label=label, exit_code=code)
        if code or self.stopped:
            raise RuntimeError(label+' stopped (exit '+str(code)+'). Inspect '+str(log)+'; no automatic retry.')
        self.log('DONE '+label)

    def generation(self, kind):
        self.stage = kind; row = self.packet[kind]
        while True:
            status, s = state(row['root'], kind, row['plan_id'])
            self.progress(kind, s)
            if self.stopped:
                raise InterruptedError('Pipeline interrupted while attaching.')
            if status=='complete':
                self.log(kind.upper()+' complete and scored; existing paid work reused.')
                return
            if status=='running':
                self.log('Attaching to existing '+kind+' supervisor; no second launch or new receipt.')
                time.sleep(self.poll_seconds)
                continue
            if status!='ready':
                detail=failure_detail(row['root'],s) if status=='failed' else ''
                raise RuntimeError(kind+' is '+status+'. '+detail+'. Preserve evidence and review; no automatic retry or replacement.')
            root = row['root']
            if kind=='timing':
                decision = read(self.packet['funding_decision']['path'])
                if datetime.now(timezone.utc)>=datetime.fromisoformat(decision['expires_at']):
                    raise RuntimeError('Timing funding decision expired; no new authorization is inferred.')
                command = self.command(kind, 'experiments.runtime_timing', 'run', '--output', root,
                    '--funding-decision', self.packet['funding_decision']['path'], '--funding-confirmed', '--key-file', self.packet['key_file'])
            else:
                command = self.command(kind, 'experiments.parallel_sample_580', 'run', '--output', root,
                    '--funding-confirmed', '--key-file', self.packet['key_file'])
            self.execute(kind+'_generation', command, kind=kind)
            # Never issue the paid launch twice, including an empty/preflight failure.
            status, s = state(row['root'], kind, row['plan_id'])
            if status!='complete':
                raise RuntimeError(kind+' did not finish cleanly; no automatic retry.')
            self.progress(kind, s)
            return

    def report_stage(self, label, kind, arguments, outputs):
        self.stage = label; manifest = self.output/(label+'_verified.json')
        if manifest.exists():
            saved = read(manifest)
            if saved['pipeline_id']!=self.packet['pipeline_id'] or any(digest(name)!=h for name,h in saved['outputs'].items()):
                raise ValueError('Completed report stage changed.')
            self.log('Reusing verified '+label)
            return
        if any(Path(p).exists() for p in outputs):
            raise RuntimeError('Partial/unverified '+label+' output exists; preserve it and review instead of overwriting.')
        module = 'experiments.runtime_timing_offline' if kind=='timing' else 'experiments.parallel_sample_580_offline'
        self.execute(label, self.command(kind, module, *arguments))
        write(manifest, dict(pipeline_id=self.packet['pipeline_id'], outputs={str(p):digest(p) for p in outputs}))

    def run(self):
        self.generation('timing')
        estimates = self.output/'standalone_runtime_estimates.json'
        self.report_stage('standalone_estimates', 'timing', ['estimate', '--output', self.packet['timing']['root'],
            '--target', Path(self.packet['project_root'])/'configs/final_test_sample_580.yaml', '--bootstrap-draws', self.packet['bootstrap_draws'],
            '--bootstrap-seed', self.packet['bootstrap_seed'], '--report', estimates], [estimates,self.output/'validation_timing_report.json'])
        self.generation('accuracy')
        completion = self.output/'parallel_accuracy_completion.json'
        self.report_stage('completion_audit', 'accuracy', ['audit-completion', '--output', self.packet['accuracy']['root'],
            '--report', completion], [completion])
        if read(completion).get('complete') is not True:
            raise RuntimeError('Accuracy completion audit reports missing or unscored questions.')
        self.stage = 'complete'; self.event('complete', standalone_estimates=str(estimates), accuracy_completion=str(completion))
        self.log('COMPLETE: timing, standalone estimates and all six 580-question accuracy results are saved.')
        self.log('Standalone estimates: '+str(estimates))
        self.log('Actual parallel elapsed and accuracy: '+str(completion))


def run(output, *, funding, poll_seconds=30):
    if not funding:
        raise ValueError('run requires --funding-confirmed for the timing-then-accuracy sequence.')
    packet = load(output); output = Path(output).resolve()
    if not 1<=poll_seconds<=300:
        raise ValueError('Poll interval must be 1..300 seconds.')
    with exclusive(output):
        pipeline = Pipeline(output, packet, poll_seconds=poll_seconds)
        handlers = {s:signal.signal(s,pipeline.interrupt) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            pipeline.event('authorized_run', timing_call_caps=packet['timing_call_caps'],
                accuracy_call_caps=packet['accuracy_call_caps'], accuracy_budgets=packet['accuracy_budgets'], new_replacement_allowance=0)
            pipeline.log('Pipeline '+packet['pipeline_id']+'; key loaded privately by paid child launchers only.')
            pipeline.run()
            return 0
        except BaseException as exc:
            # Only coordinator exceptions occur here. Provider diagnostics stay
            # inside child logs and are never copied into the terminal summary.
            pipeline.event('stopped', error_type=type(exc).__name__, reason=str(exc))
            pipeline.log('STOPPED: '+type(exc).__name__+': '+str(exc)+'. Saved evidence retained; no automatic retry.')
            if isinstance(exc,(KeyboardInterrupt,InterruptedError)):
                return 130
            raise
        finally:
            if pipeline.child is not None and pipeline.child.poll() is None:
                pipeline.interrupt(); pipeline.child.wait()
            for sig, handler in handlers.items():
                signal.signal(sig,handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','check','status','run'])
    parser.add_argument('--pipeline', type=Path, default=DEFAULT)
    parser.add_argument('--timing', type=Path, default=ROOT/'results/runtime_timing_validation_20261213_recovery_v1')
    parser.add_argument('--accuracy', type=Path, default=ROOT/'results/parallel_sample_580_repaired_20261213_v1')
    parser.add_argument('--funding-decision', type=Path, default=ROOT/'results/runtime_timing_validation_20261213_recovery_v1/funding_decision.json')
    parser.add_argument('--key-file', type=Path, default=ROOT/'.env')
    parser.add_argument('--funding-confirmed', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    if args.command=='prepare':
        result = prepare(args.pipeline,args.timing,args.accuracy,args.funding_decision,args.key_file)
        print(json.dumps(dict(pipeline_id=result['pipeline_id'],provider_calls_made=0,funding_receipts_created=0)))
        return 0
    packet = load(args.pipeline)
    if args.command=='check':
        print(json.dumps(dict(pipeline_id=packet['pipeline_id'],checked=True,provider_calls_made=0)))
        return 0
    if args.command=='status':
        print(json.dumps({kind:state(packet[kind]['root'],kind,packet[kind]['plan_id']) for kind in ['timing','accuracy']},indent=2))
        return 0
    if not args.funding_confirmed:
        parser.error('run requires --funding-confirmed')
    frozen = args.pipeline.resolve()/'source/experiments/timing_then_accuracy.py'
    if Path(__file__).resolve()!=frozen:
        # Freeze orchestration too; do not require Codex or mutable workspace imports.
        os.execv(sys.executable,[sys.executable,'-u',str(frozen),'run','--pipeline',str(args.pipeline.resolve()),
            '--funding-confirmed','--poll-seconds',str(args.poll_seconds)])
    return run(args.pipeline,funding=True,poll_seconds=args.poll_seconds)


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,KeyError,TypeError) as exc:
        # Do not print arbitrary provider diagnostics or credentials.
        print('Pipeline stopped: '+type(exc).__name__+'. '+str(exc),file=sys.stderr)
        raise SystemExit(1)
