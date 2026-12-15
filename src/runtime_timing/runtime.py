"""One active method process, four question workers, separately funded timing."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timedelta,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

from ..arithmetic_data import ROOT,digest,object_hash
from ..method_execution import writer
from ..method_cohort import load_frozen_cohort
from ..parallel_eval.broker import Broker,METHODS,MODEL,dumps,durable_file
from ..parallel_eval.adapters import Adapter
from ..parallel_eval.preparation import write
from ..parallel_eval.runner import Calls,score_all,evaluator_config
from ..parallel_eval.telemetry import context
from ..parallel_eval.launch_support import load_key
from .plans import check,call_bound
from .membership import load as load_membership,BENCHMARKS
from .traces import Recorder,current,instrument,instrument_broker


def authorize(output,packet,decision):
    """Called only by an explicitly funded launch, never by preparation/check."""
    decision_path=Path(decision);d=json.loads(decision_path.read_text())
    if d.get('plan_id')!=packet['plan_id'] or d.get('purpose')!='validation_timing' or d.get('funding_confirmed') is not True or d.get('new_replacement_allowance')!=0:
        raise ValueError('Explicit plan-bound timing funding decision required.')
    if set(d.get('budgets_nano_usd',{}))!=set(METHODS) or any(type(x) is not int or x<=0 for x in d['budgets_nano_usd'].values()):
        raise ValueError('Timing decision needs positive explicit per-method budgets.')
    now=datetime.now(timezone.utc)
    if now>=datetime.fromisoformat(d['expires_at']):raise ValueError('Timing funding decision expired.')
    if d.get('call_caps')!={r['method']:r['cap'] for r in packet['methods']}:
        raise ValueError('Timing physical-call caps differ from the frozen plan.')
    receipt=dict(plan_id=packet['plan_id'],purpose='validation_timing',output=str(Path(output).resolve()),
        methods=list(METHODS),workers=4,model=MODEL,rpm=500,reserved_tpm=200000,
        funding_confirmed=True,new_replacement_allowance=0,issued_at=now.isoformat(),
        expires_at=min(now+timedelta(hours=72),datetime.fromisoformat(d['expires_at'])).isoformat(),
        budgets=d['budgets_nano_usd'],call_caps=d['call_caps'],funding_decision_sha256=digest(decision_path),
        measurement_conditions={k:d.get('measurement_conditions',{}).get(k,'unknown') for k in
            ('cache_state','known_unrelated_account_activity','known_unrelated_host_activity')},
        source_sha256=object_hash(packet['source']))
    path=Path(output)/(now.strftime('%Y%m%dT%H%M%S%f')+'_approval.json')
    write(path,receipt);path.chmod(0o600)
    return path,receipt


def run_worker(output,method,receipt,*,adapter_factory=Adapter,call_factory=Calls):
    entry=time.perf_counter();output=Path(output).resolve();packet=check(output)
    row=next(r for r in packet['methods'] if r['method']==method)
    from ..parallel_eval.observability import instrument_errors
    membership=load_membership(output/'membership.json');broker=instrument_broker(instrument_errors(Broker(output)))
    items=membership['items'];session=uuid.uuid4().hex;stop=threading.Event()
    # References are resolved by the coordinator only, not passed to adapters.
    _,_,refs=load_frozen_cohort(ROOT/'results/gpt4o_mini_poc_v1/plan')
    with writer(output/'active_method'):
        broker.verify(method=method)
        if broker.status()[method]['committed']==144:
            score_all(broker,row,items,refs)
            return broker.status()[method]
        previous={s:signal.signal(s,lambda *a:stop.set()) for s in (signal.SIGINT,signal.SIGTERM)}
        start=time.perf_counter();from ..code_evaluator import preflight
        evaluator_environment=preflight(evaluator_config(method,row['native']))
        adapter=instrument(adapter_factory(method,row['asset_path'],row['native'],broker,output/method/'work'))
        assets_seconds=time.perf_counter()-start
        from .environment import measurement_environment
        conditions=json.loads(Path(receipt).read_text()).get('measurement_conditions')
        environment=measurement_environment(evaluator_environment,conditions)
        try:worker_start=json.loads(os.environ.get('DMA_TIMING_WORKER_START','{}'))
        except ValueError:worker_start={}
        spawned=(worker_start.get('output')==str(output) and worker_start.get('method')==method and worker_start.get('parent_pid')==os.getppid())
        startup=time.time()-worker_start['started'] if spawned else time.perf_counter()-entry
        write(output/method/f'startup_{session}.json',dict(method=method,session=session,startup_seconds=startup,
            asset_loading_and_evaluator_preflight_seconds=assets_seconds,environment=environment,
            measurement='process_spawn_through_ready' if spawned else 'worker_entry_through_ready_without_interpreter_import',provider_calls_made=0))
        with broker.read() as db:completed={r['key'] for r in db.execute('SELECT key FROM outcomes WHERE method=?',(method,))}
        def worker(item):
            if stop.is_set() or item['key'] in completed:return
            rec=Recorder(item,method,session);token=current.set(rec)
            ct=context.set(dict(method=method,question_hash=object_hash(item['key']),session=session))
            calls=call_factory(broker,row,receipt,stop);success=False;value=None
            try:
                public={k:item[k] for k in ('key','benchmark','question','answer_format','option_labels')}
                value=adapter.execute(public,calls)
                broker.outcome(method,item['key'],value);success=True
            finally:
                try:
                    calls.close()
                    trace=rec.finish(complete=success,invalid=bool(value and value['invalid']),cached=getattr(rec,'cached',False))
                    trace['outcome_sha256']=object_hash(value) if success else None
                    trace['maximum_calls']=call_bound(row,item)
                    destination=output/method/'traces'/(object_hash(item['key'])+'.json')
                    durable_file(destination,(dumps(trace)+'\n').encode())
                except BaseException as exc:
                    stop.set();broker.log('trace_preservation_error',error_type=type(exc).__name__)
                    raise
                finally:
                    context.reset(ct);current.reset(token)
        try:
            for benchmark in BENCHMARKS:
                for phase in ('warmup','measured'):
                    selected=[i for i in items if i['benchmark']==benchmark and i['phase']==phase]
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        futures=[pool.submit(worker,i) for i in selected]
                        for f in as_completed(futures):
                            try:f.result()
                            except BaseException:
                                stop.set();raise
                    if stop.is_set():raise RuntimeError('Timing stopped; preserve partial/session timing evidence.')
                    score_all(broker,row,selected,refs)
            broker.verify(method=method)
        except BaseException as exc:
            stop.set();broker.halt(method,type(exc).__name__)
            raise
        finally:
            for s,h in previous.items():signal.signal(s,h)
    return broker.status()[method]


def launch(output,decision,*,funding=False,key_file=None):
    if not funding:raise ValueError('Timing run requires separate explicit funding confirmation.')
    output=Path(output).resolve();packet=check(output)
    load_key(key_file or ROOT/'.env')
    with writer(output/'supervisor'):
        if (output/'controller.sqlite3').exists():
            broker=Broker(output);broker.verify()
            if any(r['halt'] for r in broker.status().values()):raise RuntimeError('Prior timing stop needs a reviewed fresh continuation; no automatic retry.')
        receipt_path,receipt=authorize(output,packet,decision)
        if not (output/'controller.sqlite3').exists():
            rows=[dict(method=r['method'],cap=r['cap'],budget=receipt['budgets'][r['method']]) for r in packet['methods']]
            broker=Broker.create(output,dict(plan_id=packet['plan_id'],purpose='validation_timing'),rows,pool_rpm=500,pool_tpm=200000)
        else:
            for m,r in broker.status().items():
                if r['budget']!=receipt['budgets'][m] or r['cap']!=receipt['call_caps'][m]:raise ValueError('Cannot reset or change funded timing caps on resume.')
        stop=threading.Event();child=[None]
        def interrupted(*a):
            if stop.is_set():return
            stop.set()
            if child[0] and child[0].poll() is None:child[0].send_signal(signal.SIGINT)
        handlers={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM)}
        from ..parallel_eval.launch_support import command_started
        started=command_started(output,'experiments.runtime_timing');statuses={}
        try:
            for method in METHODS:
                if stop.is_set():break
                if broker.status()[method]['committed']==broker.status()[method]['scored']==144:continue
                log=output/method/'run.log';log.parent.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,'-u',str(output/'source/experiments/frozen_launch.py'),'--output',str(output),'--module','experiments.runtime_timing','--','worker','--output',str(output),
                    '--method',method,'--receipt',str(receipt_path),'--key-file',str(key_file or ROOT/'.env')]
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                env['DMA_TIMING_WORKER_START']=dumps(dict(output=str(output),method=method,parent_pid=os.getpid(),started=time.time()))
                with log.open('a') as handle:
                    child[0]=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                    statuses[method]=child[0].wait()
                if statuses[method] or stop.is_set():break
                # Preserve the previous method's full quota window and holds.
                with broker.read() as db:last=db.execute('SELECT max(started) FROM calls').fetchone()[0]
                while last and time.time()-last<60 and not stop.is_set():time.sleep(.5)
            write(output/f'launch_{receipt_path.stem}_timing.json',dict(started=started,finished=time.time(),
                elapsed_seconds=time.time()-started,methods=statuses,interrupted=stop.is_set()))
            return int(stop.is_set() or any(statuses.values()) or any(r['committed']!=144 for r in broker.status().values()))
        finally:
            if child[0] and child[0].poll() is None:child[0].send_signal(signal.SIGINT);child[0].wait()
            for s,h in handlers.items():signal.signal(s,h)


def score_saved(output):
    """Scoring-only recovery; no client, funding receipt or generation is created."""
    output=Path(output).resolve();packet=check(output)
    if not (output/'controller.sqlite3').exists():raise ValueError('No committed timing run to score.')
    from ..parallel_eval.observability import instrument_errors
    from ..parallel_eval.scoring import recover_dead_scorers
    broker=instrument_errors(Broker(output));broker.verify()
    membership=load_membership(output/'membership.json')
    _,_,refs=load_frozen_cohort(ROOT/'results/gpt4o_mini_poc_v1/plan')
    with writer(output/'active_method'):
        recover_dead_scorers(broker)
        for row in packet['methods']:score_all(broker,row,membership['items'],refs)
    return dict(purpose='validation_timing_scoring_only',methods=broker.status(),provider_calls_made=0)
