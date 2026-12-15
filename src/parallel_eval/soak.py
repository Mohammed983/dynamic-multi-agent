"""Sustained, credential-free six-process controller stress on realistic history."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import resource
import signal
import shutil
import uuid
import sqlite3
import threading
import time

from ..arithmetic_data import ROOT,digest,object_hash
from ..method_protocol import MethodCompletion
from .broker import Broker,METHODS,MODEL,dumps,request_hash
from .preparation import write
from .recovery import load_audit,import_snapshot

TESTED = ('src/parallel_eval/broker.py','src/parallel_eval/telemetry.py','src/parallel_eval/soak.py')


def offline():
    from experiments.parallel_sample_580_offline import disable_network
    disable_network()


def peak_rss_bytes():
    import platform
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if platform.system()=='Darwin' else value*1024


def file_size(path):
    try:return Path(path).stat().st_size
    except FileNotFoundError:return 0


def query_plans(broker):
    with broker.read() as db:
        return {name:[r['detail'] for r in db.execute('EXPLAIN QUERY PLAN '+sql,(time.time()-60,))] for name,sql in {
            'recent':'SELECT method,tokens,started FROM calls WHERE started>?',
            'old_unresolved':'SELECT method,tokens,started FROM calls WHERE started<=? AND state!="response"'}.items()}


def completion(index, size=0):
    return MethodCompletion('6',dict(input_tokens=10,output_tokens=1,total_tokens=11,cached_input_tokens=0),
        MODEL,'offline-fixture-'+str(index),'stop',False,
        [{'token':'x','logprob':-1.,'top_logprobs':[{'token':'x','logprob':-1.}],
          'fixture_padding':'x'*size}] if size else None,.01)


def seed_history(broker,n):
    request=dict(messages=[dict(role='user',content='Synthetic public arithmetic fixture: 3+3')])
    pointer=broker.encode(request); batch=[]
    for i in range(n):
        method=METHODS[i%6];slot=f'seed/{i}';value=asdict(completion(i,32768));ref=broker.encode(value)
        batch.append((method,slot,request_hash(method,request),ref,object_hash(value)))
        if len(batch)==256 or i==n-1:
            with broker.tx('seed_history') as db:
                for m,s,h,r,c in batch:
                    db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',(m,s,h,pointer,'response',r,0,0,0,None,None))
                    broker.event(db,'import_response',method=m,slot=s,request_hash=h,completion_sha256=c)
            batch=[]
        if (i+1)%10000==0: print(dumps(dict(seed_history_calls=i+1)),flush=True)


def generation(root,method,workers,deadline,stop,results,epoch):
    offline();broker=Broker(root);errors=[];count=[0];lock=threading.Lock()
    def worker(w):
        n=0
        while time.monotonic()<deadline and not stop.is_set():
            key=f'fixture/{epoch}/{method}/{w}/{n}';lease=None
            request=dict(messages=[dict(role='user',content=f'Public toy 3+3; worker {w}; question {n}')])
            try:
                while lease is None and not stop.is_set() and time.monotonic()<deadline:
                    lease=broker.try_admit(method,key,request,64)
                    if lease is None: time.sleep(getattr(broker.local,'delay',.05))
                if lease is None: break
                while not broker.dispatch(method,key,lease): time.sleep(.02)
                time.sleep(.01+(n%9)*.003)
                broker.finish(method,key,lease,completion(f'{method}-{w}-{n}',2048 if n%7==0 else 0))
                if n%3==0: broker.memo(method,key+'/local',dict(fixture=True),lambda:dict(value=6))
                broker.outcome(method,key,dict(prediction='6',invalid=False,fixture=True))
                with lock:count[0]+=1
                n+=1
            except BaseException as exc:
                error=dict(type=type(exc).__name__,sqlite_code=getattr(exc,'sqlite_errorcode',None),sqlite_name=getattr(exc,'sqlite_errorname',None))
                errors.append(error);broker.log('soak_worker_error',method=method,worker=w,**error)
                stop.set();break
    with ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(worker,range(workers)))
    report=dict(method=method,new_responses=count[0],errors=errors,workers=workers,peak_rss_bytes=peak_rss_bytes())
    write(Path(root).parent/('child_'+method+'.json'),report);results.put(report)


def scoring(root,deadline,stop,results):
    offline();broker=Broker(root);count=0;errors=[]
    try:
        while time.monotonic()<deadline+10 and not stop.is_set():
            with broker.read() as db:
                rows=list(db.execute("SELECT method,key,sha256 FROM outcomes WHERE score IS NULL AND key LIKE 'fixture/%' LIMIT 64"))
            for r in rows:
                broker.score(r['method'],r['key'],dict(correct=True,outcome_sha256=r['sha256'],fixture=True));count+=1
            broker.status();broker.pool()
            if not rows:time.sleep(.1)
    except BaseException as exc:
        errors.append(type(exc).__name__);broker.log('soak_scorer_error',error_type=type(exc).__name__,sqlite_code=getattr(exc,'sqlite_errorcode',None));stop.set()
    report=dict(scorer=True,scores=count,errors=errors,peak_rss_bytes=peak_rss_bytes())
    write(Path(root).parent/'child_scorer.json',report);results.put(report)


def metrics(root):
    import numpy as np
    values={};errors=0;intervals={}
    for f in (Path(root)/'telemetry').glob('*.jsonl'):
        for line in f.open():
            r=json.loads(line)
            if r['operation']=='db_error':errors+=1
            if r['operation']=='db_transaction' and r.get('sql_operation')!='seed_history':
                interval=int(r['utc']//300)*300
                bucket=intervals.setdefault(interval,{'lock':[],'hold':[]})
                for key,field in [('lock','lock_seconds'),('hold','seconds')]:
                    values.setdefault(key,[]).append(r[field]);bucket[key].append(r[field])
    def distribution(v):return dict(n=len(v),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99)),maximum=max(v))
    return dict(sql_errors=errors,**{k:distribution(v) for k,v in values.items()},
        fixed_300_second_intervals={str(t):{k:distribution(v) for k,v in bucket.items()} for t,bucket in sorted(intervals.items())})


def run(parent_audit,output,*,processes=6,workers=4,seconds=7200,seed_history_calls=110000,
        minimum_new_responses=20000,concurrent_scoring=True,fault_matrix='full',fixture_parent=None):
    offline()
    if processes!=6 or workers!=4: raise ValueError('Stress contract requires six processes and four workers each.')
    output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh soak output.')
    audit=load_audit(parent_audit);output.mkdir(parents=True)
    tested={name:digest(ROOT/name) for name in TESTED}
    rows=[dict(method=m,budget=10**15,cap=10**7) for m in METHODS]
    fixture_origin=None
    if fixture_parent:
        fixture_parent=Path(fixture_parent).resolve();prior=Broker(fixture_parent)
        if prior.identity.get('fixture') is not True or prior.identity.get('parent_audit_id')!=audit['audit_id']:
            raise ValueError('Only the same audited offline fixture can be cloned.')
        previous=fixture_parent.parent/'verification.json'
        if not previous.is_file():raise ValueError('Fixture writer must have stopped and saved verification.')
        prior.verify();destination=output/'controller';destination.mkdir()
        original=sqlite3.connect(f'file:{prior.path}?mode=ro',uri=True);target=sqlite3.connect(destination/'controller.sqlite3')
        try:original.backup(target)
        finally:target.close();original.close()
        shutil.copyfile(fixture_parent/'controller.identity.json',destination/'controller.identity.json')
        shutil.copytree(fixture_parent/'evidence',destination/'evidence',copy_function=os.link)
        fixture_origin=dict(path=str(fixture_parent),verification_sha256=digest(previous),database_sha256=digest(destination/'controller.sqlite3'))
        broker=Broker(destination)
        with broker.read() as db:
            if db.execute("SELECT count(*) FROM calls WHERE slot LIKE 'seed/%'").fetchone()[0]<seed_history_calls:
                raise ValueError('Fixture history is smaller than the requested seed.')
    else:
        broker=Broker.create(output/'controller',dict(plan_id='offline_soak',fixture=True,parent_audit_id=audit['audit_id']),rows,pool_rpm=3000,pool_tpm=1200000)
        import_snapshot(audit['snapshot'],broker)
        seed_history(broker,seed_history_calls)
    broker.verify()
    fault_exit=None
    if fault_matrix=='full':
        import pytest
        fault_exit=pytest.main(['-q','tests/test_parallel_repair.py',
            '--basetemp='+str(output/'fault_fixtures'),'--tb=short'])
        if fault_exit:raise RuntimeError('Controller fault matrix failed.')
    plans_before=query_plans(broker)
    started=time.monotonic();started_utc=time.time();deadline=started+seconds;ctx=mp.get_context('spawn')
    stop=ctx.Event();results=ctx.Queue();children=[];epoch=uuid.uuid4().hex
    for m in METHODS:
        p=ctx.Process(target=generation,args=(broker.root,m,workers,deadline,stop,results,epoch));p.start();children.append(p)
    scorer=None
    if concurrent_scoring:
        scorer=ctx.Process(target=scoring,args=(broker.root,deadline,stop,results));scorer.start()
    previous={s:signal.signal(s,lambda *a:stop.set()) for s in (signal.SIGINT,signal.SIGTERM)}
    try:
        last=0
        while any(p.is_alive() for p in children):
            if time.monotonic()-last>=30:
                status=broker.status();progress=dict(elapsed_seconds=time.monotonic()-started,
                    committed=sum(r['committed'] for r in status.values()),status=status,
                    utc=time.time(),database_bytes=broker.path.stat().st_size,
                    wal_bytes=file_size(str(broker.path)+'-wal'),
                    free_disk_bytes=shutil.disk_usage(output).free,coordinator_peak_rss_bytes=peak_rss_bytes())
                temporary=output/'progress.tmp';temporary.write_text(dumps(progress)+'\n');os.replace(temporary,output/'progress.json')
                with (output/'progress.jsonl').open('a') as history:
                    history.write(dumps(progress)+'\n');history.flush();os.fsync(history.fileno())
                print(dumps({k:v for k,v in progress.items() if k!='status'}),flush=True);last=time.monotonic()
                with broker.tx('checkpoint_tick') as db: broker.event(db,'soak_checkpoint',time=time.time())
                checkpoint=sqlite3.connect(broker.path,timeout=.25)
                try:checkpoint.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchone()
                finally:checkpoint.close()
            time.sleep(.5)
        for p in children:p.join(30)
        if scorer:scorer.join(20)
        reports=[]
        for _ in range(6+bool(scorer)):
            try:reports.append(results.get(timeout=10))
            except queue.Empty:reports.append(dict(errors=['missing_child_report']))
    finally:
        stop.set()
        for p in children+([scorer] if scorer else []):
            p.join(30)
            if p.is_alive():p.terminate();p.join()
        for s,h in previous.items():signal.signal(s,h)
    elapsed=time.monotonic()-started;verification_error=None
    try:broker.verify()
    except (ValueError,RuntimeError,OSError,sqlite3.Error) as exc:
        verification_error=dict(error_type=type(exc).__name__,sqlite_code=getattr(exc,'sqlite_errorcode',None))
    stats=metrics(broker.root)
    generated=sum(r.get('new_responses',0) for r in reports)
    bulk_bytes=sum(f.stat().st_size for f in (broker.root/'evidence').rglob('*.json'))
    fairness={}
    with broker.read() as db:
        for row in db.execute('SELECT method,started FROM calls WHERE started>=? AND state="response"',(started_utc,)):
            bucket=fairness.setdefault(int((row['started']-started_utc)//300),dict.fromkeys(METHODS,0));bucket[row['method']]+=1
    no_errors=all(not r['errors'] for r in reports) and stats['sql_errors']==0 and all(p.exitcode==0 for p in children)
    passed=(verification_error is None and no_errors and elapsed>=seconds and generated>=minimum_new_responses and seed_history_calls>=100000
        and bulk_bytes>=2*Path(audit['snapshot'],'controller.sqlite3').stat().st_size
        and stats.get('lock',{}).get('p99',1)<.1 and stats.get('hold',{}).get('p99',1)<.05)
    report=dict(schema=1,passed=passed,seconds=elapsed,requested_seconds=seconds,processes=6,workers=4,
        seed_history_calls=seed_history_calls,new_responses=generated,bulk_bytes=bulk_bytes,
        parent_audit_id=audit['audit_id'],parent_audit_path=str(Path(parent_audit).resolve()),
        audited_parent_plan_id=audit['parent_plan_id'],tested_sources=tested,metrics=stats,children=reports,
        concurrent_scoring=bool(scorer),provider_calls_made=0,funding_receipts_created=0,
        fault_matrix=fault_matrix,fault_test_exit=fault_exit,fixture_origin=fixture_origin,verification_error=verification_error,
        query_plans_before=plans_before,query_plans_after=query_plans(broker),
        response_counts_by_300_second_interval=fairness,started_utc=started_utc,finished_utc=time.time())
    write(output/'verification.json',report)
    return report
