"""Offline signal draining, scoring roles and recovery-report semantics."""
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import signal
import threading
import time

import pytest

from src.parallel_eval.broker import Broker,METHODS,MODEL,dumps
from src.method_protocol import MethodRequest,MethodCompletion


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    def denied(*a,**k):raise AssertionError('Provider network forbidden')
    monkeypatch.setattr(socket.socket,'connect',denied);monkeypatch.setattr(socket,'getaddrinfo',denied)


def _interrupt_worker(root,started,release,report):
    from experiments.parallel_sample_580_offline import disable_network
    disable_network()
    from src.parallel_eval import runner
    import src.code_evaluator
    root=Path(root)
    items=[dict(key=f'gsm8k/{i}',question='3+3',benchmark='gsm8k',answer_format='numeric',option_labels='ABCDE') for i in range(8)]
    row=dict(method='dytopo',native=dict(evaluator={}),native_path='fixture',workers=4,selected_keys=[r['key'] for r in items])
    runner.load=lambda *a,**kw:dict(schema=2,methods=[row])
    runner.selected_items=lambda *a:(items,{r['key']:'6' for r in items})
    src.code_evaluator.preflight=lambda *a:None
    broker=Broker(root);ticks=itertools.count(1000,61);broker.clock=lambda:next(ticks)
    runner.Broker=lambda *a:broker
    class Backend:
        def generate_request(self,request):
            started.put(os.getpid())
            if not release.wait(20):raise RuntimeError('Fixture drain release timed out')
            return MethodCompletion('6',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'fixture','stop',False,None,.1)
        def close(self):pass
    class Adapter:
        def __init__(self,*a):pass
        def execute(self,item,calls):
            calls(item['key']+'/round/0/worker/Solver',MethodRequest((dict(role='user',content=item['question']),)))
            return dict(prediction='6',invalid=False)
    try:
        runner.run_method(root,'dytopo',root/'fixture_receipt.json',adapter_factory=Adapter,
            call_factory=lambda *a:runner.Calls(*a,factory=Backend),score=False)
    except KeyboardInterrupt:pass
    with broker.read() as db:
        report.put(dict(responses=db.execute('SELECT count(*) FROM calls WHERE state="response"').fetchone()[0],status=broker.status()['dytopo']))


def test_sigint_stops_admission_and_drains_real_worker_responses(tmp_path):
    Broker.create(tmp_path,dict(plan_id='fixture'),[dict(method=m,cap=100,budget=10**10) for m in METHODS])
    receipt=dict(plan_id='fixture',output=str(tmp_path),funding_confirmed=True,exact_replacements_confirmed=True,
        expires_at=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())
    (tmp_path/'fixture_receipt.json').write_text(dumps(receipt))
    ctx=multiprocessing.get_context('spawn');started=ctx.Queue();release=ctx.Event();report=ctx.Queue()
    child=ctx.Process(target=_interrupt_worker,args=(tmp_path,started,release,report));child.start()
    try:
        assert [started.get(timeout=20) for _ in range(4)]==[child.pid]*4
        os.kill(child.pid,signal.SIGINT)
        # The responders remain blocked until the parent explicitly releases them.
        child.join(.2);assert child.is_alive()
        release.set();child.join(20)
        assert child.exitcode==0
        value=report.get(timeout=5)
        assert value['responses']==value['status']['committed']==4
        assert value['status']['held']==0 and value['status']['halt']=='operator_interruption'
        assert value['status']['scored']==0
        Broker(tmp_path).verify()
    finally:
        release.set()
        if child.is_alive():child.terminate();child.join()


@pytest.mark.parametrize('split,purpose',[('validation','validation_timing'),('test',None)])
def test_scoring_binds_split_only_after_outcome_commit(tmp_path,monkeypatch,split,purpose):
    from src.parallel_eval.runner import score_all
    import src.humaneval_data
    import src.code_evaluator
    broker=Broker.create(tmp_path,dict(plan_id='fixture'),[dict(method=m,cap=100,budget=10**10) for m in METHODS])
    item=dict(key='humaneval/fixture',benchmark='humaneval',question='def add(a,b):\n',answer_format='code')
    broker.outcome('dytopo',item['key'],dict(prediction='    return a+b\n',invalid=False))
    task=dict(task_id='Fixture/0',prompt=item['question']);requested=[]
    def tasks(path,requested_split):
        requested.append(requested_split);assert requested_split==split
        return {'Fixture/0':task}
    monkeypatch.setattr(src.humaneval_data,'evaluator_tasks',tasks)
    monkeypatch.setattr(src.humaneval_data,'read_lock',lambda:dict(split_membership={split:['Fixture/0']}))
    monkeypatch.setattr(src.code_evaluator,'evaluator_source_hash',lambda:'fixture')
    class Evaluator:
        def __init__(self,*a):pass
        def evaluate(self,*a):return dict(passed=True,execution_seconds=.01)
    monkeypatch.setattr(src.code_evaluator,'ContainerEvaluator',Evaluator)
    row=dict(method='dytopo',purpose=purpose,scoring_split=split,native=dict(evaluator={},evaluator_source_sha256='fixture'))
    score_all(broker,row,[item],{item['key']:'Fixture/0'})
    assert requested==[split] and broker.status()['dytopo']['scored']==1
    score_all(broker,row,[item],{item['key']:'Fixture/0'})
    assert requested==[split];broker.verify()


def test_timing_scoring_only_recovery_has_no_generation_or_funding(tmp_path,monkeypatch):
    from src.runtime_timing import runtime
    item=dict(key='gsm8k/fixture',benchmark='gsm8k',question='3+3',answer_format='numeric')
    broker=Broker.create(tmp_path,dict(plan_id='fixture',purpose='validation_timing'),[dict(method=m,cap=100,budget=10**10) for m in METHODS])
    broker.outcome('dytopo',item['key'],dict(prediction='6',invalid=False))
    row=dict(method='dytopo',purpose='validation_timing',scoring_split='validation',native={})
    monkeypatch.setattr(runtime,'check',lambda *a:dict(methods=[row]))
    monkeypatch.setattr(runtime,'load_membership',lambda *a:dict(items=[item]))
    monkeypatch.setattr(runtime,'load_frozen_cohort',lambda *a:({},[],{item['key']:'6'}))
    result=runtime.score_saved(tmp_path)
    assert result['methods']['dytopo']['scored']==1 and result['provider_calls_made']==0
    assert result['methods']['dytopo']['known']==result['methods']['dytopo']['held']==0
    assert not list(tmp_path.glob('*_approval.json'))


def test_completion_report_has_explicit_missing_benchmarks_and_unknown_elapsed(tmp_path,monkeypatch):
    from src.parallel_eval import recovery,preparation
    broker=Broker.create(tmp_path,dict(plan_id='fixture'),[dict(method=m,cap=100,budget=10**10) for m in METHODS])
    broker.outcome('dytopo','gsm8k/fixture',dict(prediction='6',invalid=False));broker.score('dytopo','gsm8k/fixture',dict(correct=True))
    packet=dict(plan_id='fixture',methods=[dict(method=m,native_path='fixture') for m in METHODS])
    monkeypatch.setattr(preparation,'load',lambda *a:packet)
    monkeypatch.setattr(recovery,'selected_items',lambda *a:([dict(key=f'{b}/fixture',benchmark=b) for b in ('gsm8k','humaneval')],{}))
    value=recovery.audit_completion(tmp_path,tmp_path/'completion.json')
    assert value['actual_parallel_active_elapsed_seconds'] is None
    assert value['observed_calendar_span_seconds'] is None
    assert value['benchmarks']['dytopo']['humaneval']['remaining']==1
    assert value['benchmarks']['dytopo']['humaneval']['accuracy_on_complete_benchmark'] is None
    assert value['benchmarks']['dytopo']['gsm8k']['accuracy_on_complete_benchmark']==1.
    assert not value['complete'] and value['standalone_runtime_estimate'] is None


def test_slow_response_inbox_fsync_keeps_the_sql_writer_available(tmp_path,monkeypatch):
    import src.parallel_eval.broker as module
    broker=Broker.create(tmp_path,dict(plan_id='fixture'),[dict(method=m,cap=100,budget=10**10) for m in METHODS])
    broker.clock=lambda:1000.
    request=asdict(MethodRequest((dict(role='user',content='3+3'),)))
    lease=broker.try_admit('dytopo','fixture',request,1000)
    entered=threading.Event();release=threading.Event();errors=[];original=module.durable_file
    def slow(path,raw):
        if Path(path).parent.name=='inbox':
            entered.set()
            if not release.wait(10):raise RuntimeError('Fixture release timed out')
        original(path,raw)
    monkeypatch.setattr(module,'durable_file',slow)
    result=MethodCompletion('6',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'fixture','stop',False,None,.01)
    def finish():
        try:broker.finish('dytopo','fixture',lease,result)
        except BaseException as exc:errors.append(type(exc).__name__)
    thread=threading.Thread(target=finish);thread.start()
    try:
        assert entered.wait(5)
        start=time.perf_counter()
        broker.outcome('st_evo','independent',dict(prediction='6',invalid=False))
        assert time.perf_counter()-start<.5
        assert broker.status()['dytopo']['held']>0
    finally:release.set();thread.join(10)
    assert not errors and not thread.is_alive()
    assert broker.cached('dytopo','fixture',request)==result
    broker.verify()


@pytest.mark.parametrize('defect',['duration','calls','source','latency','sql_error','parent','missing_method'])
def test_repair_evidence_gate_rejects_incomplete_or_foreign_proof(tmp_path,monkeypatch,defect):
    from src.parallel_eval import recovery
    from src.arithmetic_data import ROOT,digest
    snapshot=tmp_path/'snapshot';snapshot.mkdir();(snapshot/'controller.sqlite3').write_bytes(b'unit-fixture')
    audit=dict(audit_id='fixture-audit',parent_plan_id='fixture-parent',snapshot=str(snapshot))
    monkeypatch.setattr(recovery,'load_audit',lambda *a:audit)
    proof=dict(passed=True,seconds=7200,new_responses=20000,processes=6,workers=4,concurrent_scoring=True,
        fault_matrix='full',fault_test_exit=0,bulk_bytes=3_000_000_000,provider_calls_made=0,funding_receipts_created=0,
        parent_audit_id='fixture-audit',parent_audit_path='unit-fixture',audited_parent_plan_id='fixture-parent',
        tested_sources={name:digest(ROOT/name) for name in ('src/parallel_eval/broker.py','src/parallel_eval/telemetry.py','src/parallel_eval/soak.py')},
        metrics=dict(sql_errors=0,lock=dict(p99=.01),hold=dict(p99=.001)),
        children=[dict(method=m,new_responses=3000,errors=[]) for m in METHODS]+[dict(scorer=True,scores=18000,errors=[])])
    if defect=='duration':proof['seconds']=7199
    elif defect=='calls':proof['new_responses']=19999
    elif defect=='source':proof['tested_sources']={}
    elif defect=='latency':proof['metrics']['lock']['p99']=.1
    elif defect=='sql_error':proof['metrics']['sql_errors']=1
    elif defect=='parent':proof['parent_audit_id']='foreign'
    else:proof['children'].pop(0)
    (tmp_path/'verification.json').write_text(dumps(proof))
    with pytest.raises(ValueError):recovery.validate_repair_proof(tmp_path)


def test_local_reconciliation_is_idempotent_and_never_clears_halts(tmp_path,monkeypatch):
    from src.parallel_eval import maintenance
    from contextlib import contextmanager
    import sqlite3
    broker=Broker.create(tmp_path,dict(plan_id='fixture',purpose='final_accuracy_continuation'),[dict(method=m,cap=100,budget=10**10) for m in METHODS])
    request=asdict(MethodRequest((dict(role='user',content='3+3'),)));lease=broker.try_admit('dytopo','fixture',request,1000)
    original=broker.tx
    @contextmanager
    def interrupted(operation='write'):
        if operation=='finish':raise sqlite3.OperationalError('fixture commit interrupted')
        with original(operation) as db:yield db
    broker.tx=interrupted
    response=MethodCompletion('6',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'fixture','stop',False,None,.01)
    with pytest.raises(sqlite3.OperationalError):broker.finish('dytopo','fixture',lease,response)
    broker.tx=original;broker.halt('dytopo','fixture_stop');broker.close()
    monkeypatch.setattr(maintenance,'load',lambda *a:dict(schema=2,purpose='final_accuracy_continuation',plan_id='fixture'))
    report=maintenance.reconcile_saved(tmp_path)
    assert report['new_accounting_events']==1 and report['methods']['dytopo']['held']==0
    assert report['methods']['dytopo']['halt']=='fixture_stop' and report['provider_calls_made']==0
    assert maintenance.reconcile_saved(tmp_path)['new_accounting_events']==0
    (tmp_path/'writer.lock').write_text('123')
    with pytest.raises(RuntimeError,match='writer lock'):maintenance.reconcile_saved(tmp_path)
