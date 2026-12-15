"""Fresh single-question-worker study. Old timing sources and evidence stay historical."""
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import ctypes
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid

from ..arithmetic_data import ROOT, digest, object_hash
from ..method_execution import writer
from ..parallel_eval.broker import Broker, MODEL, dumps, durable_file
from ..parallel_eval.adapters import Adapter
from ..parallel_eval.runner import Calls, evaluator_config
from ..parallel_eval.preparation import check_native
from ..parallel_eval.recovery import freeze_source
from ..parallel_eval.launch_support import load_key, execution_root
from .membership import load as load_membership, BENCHMARKS
from .plans import call_bound
from .traces import Recorder, current, instrument, instrument_broker

LOCK = 'configs/single_worker_timing_20261214_v1.json'
PURPOSE = 'single_worker_validation_timing'
PUBLIC = ('key', 'benchmark', 'question', 'answer_format', 'option_labels')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    durable_file(path, (dumps(value)+'\n').encode())


def validate_workers(packet):
    if (type(packet.get('workers_per_method')) is not int or packet['workers_per_method'] != 1 or
            packet.get('active_methods_at_once') != 1 or
            any(type(r.get('workers')) is not int or r['workers'] != 1 for r in packet['methods'])):
        raise ValueError('This study requires exactly ONE question worker and ONE active method.')


def baseline_bound(method, item):
    return 5 if method == 'self_consistency' else 1 if method in ('vanilla', 'cot') else (9 if item['answer_format'] == 'code' else 8)


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output directory; historical studies cannot be overwritten.')
    lock = read(ROOT/LOCK)
    membership = load_membership(ROOT/lock['membership_source'])
    parent = read(ROOT/lock['research_assets_source'])
    from ..baselines_final import configuration
    settings = configuration()
    rows = []
    for method in lock['baseline_methods']:
        rows.append(dict(method=method, workers=1, kind='baseline',
            native=dict(max_context_tokens=settings['context_token_limit']),
            cap=sum(baseline_bound(method, i) for i in membership['items']),
            selected_keys=[i['key'] for i in membership['items']]))
    for method in lock['research_methods']:
        old = next(r for r in parent['methods'] if r['method'] == method)
        native = check_native(method, old['native_path'])
        if native != old['native']:
            raise ValueError('Research method/checkpoint identity changed.')
        rows.append(dict(method=method, workers=1, kind='research', native=native,
            native_path=old['native_path'], asset_path=old['asset_path'],
            cap=sum(call_bound(old, i) for i in membership['items']),
            selected_keys=[i['key'] for i in membership['items']]))
    output.mkdir(parents=True)
    shutil.copyfile(ROOT/lock['membership_source'], output/'membership.json')
    stevo = next(r for r in rows if r['method'] == 'st_evo')
    shutil.copytree(stevo['asset_path'], output/'native_st_evo')
    stevo['asset_path'] = str(output/'native_st_evo')
    # Checkpoint/native files are already checked by check_native; these are the
    # separately copied validation query embeddings and checkpoints.
    assets = {str(p.relative_to(output)): digest(p) for p in (output/'native_st_evo').rglob('*') if p.is_file()}
    packet = dict(schema=1, purpose=PURPOSE, project_root=str(ROOT), output_root=str(output),
        workers_per_method=1, active_methods_at_once=1, lock=lock,
        membership_id=membership['membership_id'], membership_sha256=digest(output/'membership.json'),
        baseline_settings=settings, methods=rows, assets=assets,
        python=platform.python_version(), versions={p: importlib.metadata.version(p) for p in
            ('torch', 'numpy', 'openai', 'tiktoken', 'sentence-transformers', 'transformers')},
        source=freeze_source(output), provider_calls_made=0)
    packet['plan_id'] = object_hash(packet)
    save(output/'plan.json', packet)
    check(output)
    return packet


def check(output):
    output = Path(output).resolve()
    p = read(output/'plan.json')
    if (p['purpose'] != PURPOSE or p['output_root'] != str(output) or
            p['plan_id'] != object_hash({k: v for k, v in p.items() if k != 'plan_id'})):
        raise ValueError('Plan identity/root mismatch.')
    validate_workers(p)
    expected_methods = p['lock']['baseline_methods'] + p['lock']['research_methods']
    if [r['method'] for r in p['methods']] != expected_methods or len(set(expected_methods)) != 13:
        raise ValueError('Exactly the thirteen locked methods are required; MLP is excluded.')
    if p['lock'] != read(output/'source'/LOCK):
        raise ValueError('Measurement decision differs from the frozen lock.')
    if p['python'] != platform.python_version() or any(importlib.metadata.version(n) != v for n, v in p['versions'].items()):
        raise ValueError('Runtime dependencies changed.')
    for name, h in p['source'].items():
        if digest(output/'source'/name) != h or digest(execution_root(ROOT)/name) != h:
            raise ValueError('Source changed: prepare a fresh plan.')
    if digest(output/'membership.json') != p['membership_sha256']:
        raise ValueError('Membership bytes changed.')
    membership = load_membership(output/'membership.json')
    if membership['membership_id'] != p['membership_id']:
        raise ValueError('Membership mismatch.')
    for b in BENCHMARKS:
        for phase, count in [('warmup', 4), ('measured', 20)]:
            if sum(i['benchmark'] == b and i['phase'] == phase for i in membership['items']) != count:
                raise ValueError('Expected 4 warm-ups and 20 measured questions per benchmark.')
    for name, h in p['assets'].items():
        if digest(output/name) != h:
            raise ValueError('Validation assets changed.')
    for row in p['methods']:
        if row['selected_keys'] != [i['key'] for i in membership['items']]:
            raise ValueError('Method membership differs from the validation lock.')
        expected_cap = sum(baseline_bound(row['method'], i) if row['kind']=='baseline' else call_bound(row, i) for i in membership['items'])
        if row['cap'] != expected_cap:
            raise ValueError('Physical call cap differs from native algorithm.')
        if row['kind'] == 'research' and check_native(row['method'], row['native_path']) != row['native']:
            raise ValueError('Research assets changed.')
    return p


class SleepGuard:
    """macOS continuous time includes sleep; absolute time excludes system sleep."""
    def __init__(self, root, stopped, threshold=2., clocks=None):
        self.root, self.stopped, self.threshold = Path(root), stopped, threshold
        if clocks is None:
            if platform.system() != 'Darwin':
                raise RuntimeError('This launcher requires macOS sleep detection.')
            lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
            class Timebase(ctypes.Structure):
                _fields_ = [('numer', ctypes.c_uint32), ('denom', ctypes.c_uint32)]
            tb = Timebase()
            lib.mach_timebase_info(ctypes.byref(tb))
            for name in ('mach_absolute_time', 'mach_continuous_time'):
                getattr(lib, name).restype = ctypes.c_uint64
            scale = tb.numer/tb.denom/1e9
            clocks = lambda: (lib.mach_continuous_time()*scale, lib.mach_absolute_time()*scale)
        self.clocks = clocks
        c, a = clocks()
        self.initial_gap = c-a
        self.last_wall, self.last_monotonic = time.time(), time.perf_counter()
        self.failure = None

    def check(self):
        c, a = self.clocks()
        now_wall, now_mono = time.time(), time.perf_counter()
        suspend = c-a-self.initial_gap
        drift = (now_wall-self.last_wall)-(now_mono-self.last_monotonic)
        self.last_wall, self.last_monotonic = now_wall, now_mono
        if suspend > self.threshold or abs(drift) > self.threshold:
            self.failure = dict(reason='sleep_or_clock_discontinuity', suspend_seconds=suspend,
                wall_clock_drift_seconds=drift, time=now_wall)
            self.stopped.set()
            save(self.root/'measurement_interrupted.json', self.failure)
        if self.failure:
            raise RuntimeError('Sleep/clock discontinuity detected; preserve and censor this method trial.')


class SerialCalls(Calls):
    """Reuse durable reservations/responses; enforce a separate one-worker receipt."""
    def __init__(self, *args, sleep_guard=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sleep_guard = sleep_guard

    def guard(self):
        if self.sleep_guard:
            self.sleep_guard.check()
        if self.stopped.is_set() or (self.broker.root.parent/'STOP').exists():
            raise RuntimeError('Operator/interruption stop requested.')
        r = read(self.receipt)
        initial = next(x for x in self.broker.identity['initial_methods'] if x['method'] == self.method)
        expected = dict(purpose=PURPOSE, plan_id=self.broker.identity['plan_id'],
            output=str(self.broker.root.parent.resolve()), workers=1, active_methods_at_once=1,
            funding_confirmed=True, new_replacement_allowance=0, model=MODEL, rpm=500, reserved_tpm=200000)
        if (any(r.get(k) != v for k, v in expected.items()) or self.method not in r.get('methods', []) or
                r['budgets'].get(self.method) != initial['budget'] or r['call_caps'].get(self.method) != initial['cap'] or
                datetime.now(timezone.utc) >= datetime.fromisoformat(r['expires_at'])):
            raise RuntimeError('Single-worker receipt expired or scope mismatch.')
        if self.broker.identity.get('workers') != 1:
            raise RuntimeError('Controller must bind exactly one worker.')
        with self.broker.read() as db:
            halt = json.loads(db.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0])
            mh = db.execute('SELECT halt FROM methods WHERE name=?', (self.method,)).fetchone()[0]
        if halt or mh:
            raise RuntimeError('Controller halted; no automatic retry.')
        if datetime.now(timezone.utc).date().isoformat() >= '2027-01-14':
            raise RuntimeError('Frozen model retirement guard.')

    def create(self):
        if self.row['kind'] != 'baseline':
            return super().create()
        if os.environ.get('DMA_OFFLINE_VERIFY') == '1':
            raise RuntimeError('Provider disabled during offline checks.')
        from ..method_backend import OpenAIMethodLLM
        return OpenAIMethodLLM(api_key=load_key(os.environ['DMA_KEY_FILE']), model=MODEL,
            max_output_tokens=2048, temperature=1., timeout=60)


class BaselineAdapter:
    def __init__(self, method, settings):
        self.method, self.settings = method, settings

    def execute(self, item, call):
        from .. import baselines_final as b
        if self.method == 'self_consistency' and item['answer_format'] == 'code':
            from ..self_consistency_humaneval import parse_sample, select, request
            samples = [parse_sample(item['question'], call(f'{item["key"]}/sample/{i}', request(item))) for i in range(5)]
            selection = select(samples)
            return dict(prediction=selection['code'], invalid=selection['code'] is None,
                raw=dict(contract='self_consistency_humaneval_ast_v1', samples=samples, selection=selection))
        class Backend:
            simulated = False
            model = MODEL
            pending = list(b.slots(self.method, item, self.settings))
            def generate(_, prompt):
                from ..method_protocol import MethodRequest
                from ..llm_client import Completion
                result = call(_.pending.pop(0), MethodRequest((dict(role='user', content=prompt),), top_logprobs=5))
                return Completion(result.text, result.usage['input_tokens'], result.usage['output_tokens'], result.latency)
        backend = Backend()
        raw = b._single(item, self.method, backend) if self.method in b.SINGLE else b._graph(item, self.method, backend, self.settings)
        if backend.pending:
            raise RuntimeError('Baseline did not consume its frozen slots.')
        return dict(prediction=raw['prediction'], invalid=raw['prediction'] is None, raw=raw)


def measure_question(item, row, adapter, calls, broker, output, session, sleep_guard):
    """Synchronous direct call: no executor, queue, or question thread pool."""
    sleep_guard.check()
    rec = Recorder(item, row['method'], session)
    token = current.set(rec)
    success = False
    value = None
    try:
        value = adapter.execute({k: item[k] for k in PUBLIC}, calls)
        sleep_guard.check()
        broker.outcome(row['method'], item['key'], value)
        success = True
    finally:
        try:
            trace = rec.finish(complete=success, invalid=bool(value and value['invalid']))
            trace.update(workers=1, purpose=PURPOSE, outcome_sha256=object_hash(value) if success else None,
                sleep_detected=sleep_guard.failure is not None)
            save(Path(output)/row['method']/'traces'/(object_hash(item['key'])+'.json'), trace)
        finally:
            current.reset(token)
    return trace


def worker(output, method, receipt):
    output = Path(output).resolve()
    p = check(output)
    row = next(r for r in p['methods'] if r['method'] == method)
    method_root = output/method
    stopped = threading.Event()
    session = uuid.uuid4().hex
    with writer(output/'active_method'):
        # No replay of interrupted/cached work may become a fresh timing trial.
        if (method_root/'started.json').exists():
            raise RuntimeError('Method trial already started. Preserve partial evidence; no automatic replay.')
        save(method_root/'started.json', dict(session=session, workers=1, started=time.time()))
        broker = instrument_broker(Broker.create(method_root,
            dict(plan_id=p['plan_id'], purpose=PURPOSE, workers=1),
            [dict(method=method, cap=row['cap'], budget=read(receipt)['budgets'][method])],
            pool_rpm=500, pool_tpm=200000))
        guard = SleepGuard(method_root, stopped)
        previous = {s: signal.signal(s, lambda *args: stopped.set()) for s in (signal.SIGINT, signal.SIGTERM)}
        calls = SerialCalls(broker, row, receipt, stopped, sleep_guard=guard)
        try:
            calls.guard()
            start = time.perf_counter()
            if row['kind'] == 'research':
                from ..code_evaluator import preflight
                preflight(evaluator_config(method, row['native']))
                adapter = instrument(Adapter(method, row['asset_path'], row['native'], broker, method_root/'work'))
            else:
                adapter = BaselineAdapter(method, p['baseline_settings'])
            save(method_root/'startup.json', dict(seconds=time.perf_counter()-start, workers=1,
                note='Interpreter/import time excluded; startup excluded from question latency.'))
            # Client construction is excluded consistently from all question timers.
            client_start = time.perf_counter()
            calls.client = calls.create()
            save(method_root/'client_setup.json', dict(seconds=time.perf_counter()-client_start))
            membership = load_membership(output/'membership.json')
            for item in membership['items']:
                calls.guard()
                trace = measure_question(item, row, adapter, calls, broker, output, session, guard)
                print(f'{method} {item["benchmark"]} {item["phase"]} {item["order"]+1}: {trace["seconds"]:.3f}s', flush=True)
            guard.check()
            broker.verify()
            save(method_root/'complete.json', dict(session=session, questions=144, workers=1, finished=time.time()))
        except BaseException as exc:
            stopped.set()
            broker.halt(method, type(exc).__name__)
            save(method_root/'interrupted.json', dict(session=session, error_type=type(exc).__name__,
                primary_eligible=False, completed_outputs_preserved=True, automatic_retry=False))
            raise
        finally:
            calls.close()
            for s, h in previous.items():
                signal.signal(s, h)


def summarize(output):
    output = Path(output).resolve()
    p = check(output)
    report = dict(plan_id=p['plan_id'], purpose=PURPOSE, workers=1, methods={},
        latency_scope='Observed per-question generation; includes admission waits and persistence; excludes startup and final functional scoring.',
        final_functional_scoring_performed=False)
    for row in p['methods']:
        root = output/row['method']
        traces = [read(f) for f in (root/'traces').glob('*.json')]
        eligible = (root/'complete.json').exists() and not (root/'interrupted.json').exists()
        if eligible:
            broker = Broker(root)
            broker.verify()
            expected_items = {i['key']: i for i in read(output/'membership.json')['items']}
            session = read(root/'complete.json')['session']
            with broker.read() as db:
                outcomes = {r['key']: r['sha256'] for r in db.execute('SELECT key,sha256 FROM outcomes')}
            if {d['key'] for d in traces} != set(expected_items) or set(outcomes) != set(expected_items):
                raise ValueError('Complete trial membership is missing or foreign.')
            for d in traces:
                item = expected_items[d['key']]
                if (d['outcome_sha256'] != outcomes[d['key']] or d['session'] != session or
                        any(d[k] != item[k] for k in ('benchmark', 'phase')) or
                        d['method'] != row['method'] or d['purpose'] != PURPOSE or
                        not math.isfinite(d['seconds']) or d['seconds'] <= 0):
                    raise ValueError('Timing trace/outcome/session binding mismatch.')
        groups = {}
        for phase in ('warmup', 'measured'):
            for b in (*BENCHMARKS, 'all'):
                ds = [d for d in traces if d['phase'] == phase and (b == 'all' or d['benchmark'] == b)]
                if not ds:
                    continue
                good = [d for d in ds if d['complete'] and not d['cached'] and not d.get('sleep_detected')]
                values = [d['seconds'] for d in good]
                groups[f'{phase}/{b}'] = dict(count=len(ds), valid_traces=len(good),
                    mean_seconds=statistics.mean(values) if values else None,
                    median_seconds=statistics.median(values) if values else None,
                    invalid_outcomes=sum(d['invalid'] for d in good),
                    mean_api_seconds=statistics.mean(sum(s['seconds'] for s in d['steps'] if s['kind']=='api') for d in good) if good else None,
                    mean_admission_wait_seconds=statistics.mean(sum(s['seconds'] for s in d['exclusive_observed_waits'] if s['kind']=='admission') for d in good) if good else None)
        eligible = eligible and len(traces) == 144 and all(d['complete'] and not d['cached'] and not d.get('sleep_detected') and d.get('workers') == 1 for d in traces)
        report['methods'][row['method']] = dict(primary_eligible=eligible, groups=groups)
    report['complete'] = all(m['primary_eligible'] for m in report['methods'].values())
    # Version each snapshot; partial diagnostics are never overwritten or primary.
    destination = output/f'report_{time.time_ns()}.json'
    save(destination, report)
    return destination, report


def launch(output, *, funding=False, budget_usd=None, key_file=None):
    if not funding or budget_usd is None or budget_usd <= 0:
        raise ValueError('Launch requires --funding-confirmed and explicit --budget-usd-per-method.')
    output = Path(output).resolve()
    p = check(output)
    with writer(output/'supervisor'):
        started_methods = [r for r in p['methods'] if (output/r['method']/'started.json').exists()]
        if started_methods:
            raise RuntimeError('Study has started. Report saved results; no automatic interrupted-trial restart.')
        load_key(key_file or ROOT/'.env')
        budgets = {r['method']: budget_usd for r in p['methods']}
        # Decimal parsing avoids floating-point ledger budgets.
        from decimal import Decimal
        budgets = {m: int(Decimal(str(v))*1_000_000_000) for m, v in budgets.items()}
        if any(v <= 0 for v in budgets.values()):
            raise ValueError('Positive budgets required.')
        receipt = output/'funding_receipt.json'
        save(receipt, dict(purpose=PURPOSE, plan_id=p['plan_id'], output=str(output),
            workers=1, active_methods_at_once=1, funding_confirmed=True,
            new_replacement_allowance=0, model=MODEL, rpm=500, reserved_tpm=200000,
            methods=[r['method'] for r in p['methods']], budgets=budgets,
            call_caps={r['method']: r['cap'] for r in p['methods']},
            expires_at=(datetime.now(timezone.utc)+timedelta(hours=72)).isoformat()))
        child = None
        interrupted = threading.Event()
        def stop(*args):
            interrupted.set()
            if child and child.poll() is None:
                child.send_signal(signal.SIGINT)
        old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        status = 0
        try:
            for row in p['methods']:
                if interrupted.is_set() or (output/'STOP').exists():
                    status = 1
                    break
                # Let this study's previous method reservations leave the window.
                if child:
                    time.sleep(60)
                log = output/row['method']/'run.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                    TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
                command = [sys.executable, '-u', str(output/'source/experiments/single_worker_timing.py'),
                    'worker', '--output', str(output), '--method', row['method'], '--receipt', str(receipt)]
                with log.open('a') as handle:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                    print(f'Started {row["method"]}: ONE question worker. Log: {log}', flush=True)
                    status = child.wait()
                summarize(output)
                if status:
                    break
        finally:
            if child and child.poll() is None:
                child.send_signal(signal.SIGINT)
                child.wait()
            for s, h in old.items():
                signal.signal(s, h)
            report_path, report = summarize(output)
            print(f'Report: {report_path}; complete={report["complete"]}', flush=True)
        return int(bool(status or interrupted.is_set() or not report['complete']))
