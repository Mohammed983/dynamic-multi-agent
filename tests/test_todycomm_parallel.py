"""Keyless concurrency, accounting, deterministic optimizer and recovery checks."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import socket
import threading
import time

import pytest
import torch

from src.method_execution import Ledger, writer
from src.method_protocol import MethodCompletion
from src.methods.todycomm import all_six, pools_v2
from src.methods.todycomm.cached_ledger import CachedAccountingLedger
from src.methods.todycomm.contracts import request
from src.methods.todycomm.fixtures import VectorEncoder
from src.methods.todycomm.parallel_execution import ConcurrentLedger, LockedEncoder, WorkerBackends, ordered_collect
from src.methods.todycomm.recovery import Caller
from src.methods.todycomm.schemas import Settings, Task, fingerprint
from src.methods.todycomm.training import train, _load_tensor


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*a, **k):
        pytest.fail('Concurrent offline check attempted networking')
    monkeypatch.setattr(socket.socket, 'connect', reject)
    monkeypatch.setattr(socket, 'create_connection', reject)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)


def config():
    return dict(model='fixture', max_output_tokens=2048, minimum_request_interval_seconds=0,
        context_token_limit=131072, budget_nano_usd=100000000,
        pricing=dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75,
                     output_nano_usd_per_token=600))


def scheduling(**kw):
    return dict(requests_per_minute=500, reserved_tokens_per_minute=1000000,
                minimum_start_gap_seconds=0., **kw)


def result(text='x\n#### 6', *, usage=True, model='fixture'):
    measured=dict(input_tokens=20, output_tokens=3, total_tokens=23, cached_input_tokens=4) if usage else None
    return MethodCompletion(text, measured, model, hashlib.sha256(text.encode()).hexdigest(),
                            'stop', False, None, .003)


def ledger(root, **kw):
    return ConcurrentLedger(root, 'fixture', kw.pop('config', config()), max_calls=kw.pop('max_calls', 500),
        workers=kw.pop('workers', 3), scheduling=kw.pop('scheduling', scheduling()), epoch_identity='epoch', **kw)


def test_three_distinct_worker_clients_overlap_and_full_replay_matches(tmp_path):
    barrier=threading.Barrier(3)
    clients=[]
    class Backend:
        simulated=True
        last_response=None
        def __init__(self): clients.append(self)
        def generate_request(self, req):
            barrier.wait(timeout=5)
            return result()
    backends=WorkerBackends(Backend, simulated=True)
    book=ledger(tmp_path)
    def call(i):
        backends.current()
        return book.call(str(i), request('public '+str(i)), backends)
    with ThreadPoolExecutor(max_workers=3) as executor:
        values=list(executor.map(call, range(3)))
    assert len(values)==len(clients)==3
    assert book.inspect()==Ledger.inspect(book)==Ledger(tmp_path, 'fixture', config()).inspect()
    assert book.inspect()['physical_calls']==3 and not book.inflight
    before=book.path.read_bytes()
    assert book.call('0', request('public 0'), None)==values[0]
    assert book.path.read_bytes()==before


@pytest.mark.parametrize('failure', ['unknown_failure', 'known_failure', 'unknown_response', 'wrong_model', 'bound'])
def test_first_failure_stops_admission_drains_other_responses_and_retains_usage(tmp_path, failure):
    barrier=threading.Barrier(3)
    book=ledger(tmp_path)
    physical=[]
    class Backend:
        last_response=None
        def generate_request(self, req):
            slot=req.messages[0]['content']
            physical.append(slot)
            barrier.wait(timeout=5)
            if slot=='0':
                if failure.endswith('failure'):
                    if failure=='known_failure': self.last_response={'usage': result().usage}
                    raise RuntimeError('synthetic transport failure')
                if failure=='unknown_response': return result(usage=False)
                if failure=='wrong_model': return result(model='wrong')
                measured=dict(input_tokens=99999, output_tokens=3, total_tokens=100002, cached_input_tokens=0)
                return MethodCompletion('x', measured, 'fixture', 'id', 'stop', False, None, .01)
            time.sleep(.02)
            return result()
    def call(i): return book.call(str(i), request(str(i)), Backend())
    with pytest.raises(RuntimeError):
        ordered_collect(list(range(20)), call, workers=3, stop=book.stop_new_calls)
    state=book.inspect()
    assert len(physical)==state['physical_calls']==3
    assert not book.inflight and len(state['responses'])>=2
    assert state==Ledger.inspect(book)
    assert state['unknown_usage_attempts']==(1 if failure in ('unknown_failure','unknown_response') else 0)
    assert bool(state['reserved_exposure_nano_usd'])==(failure in ('unknown_failure','unknown_response'))
    assert state['known_cost_nano_usd']>0
    before=book.path.read_bytes()
    with pytest.raises(RuntimeError): book.call('new',request('new'),Backend())
    assert book.path.read_bytes()==before


def test_budget_reservation_is_atomic_across_workers(tmp_path):
    req=request('public')
    cfg=config()
    bound=sum(len(m['content'].encode())+len(m['role'].encode()) for m in req.messages)+1024
    reservation=bound*150+2048*600
    cfg['budget_nano_usd']=reservation*2-1
    book=ledger(tmp_path,config=cfg)
    class Backend:
        last_response=None
        def generate_request(self, req):
            time.sleep(.05)
            return result()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures=[executor.submit(book.call,str(i),req,Backend()) for i in range(3)]
        outcomes=[]
        for f in futures:
            try: outcomes.append(f.result())
            except RuntimeError: pass
    assert len(outcomes)==book.inspect()['physical_calls']==1
    assert book.inspect()['known_cost_nano_usd']+book.inspect()['reserved_exposure_nano_usd']<=cfg['budget_nano_usd']
    assert book.inspect()==Ledger.inspect(book)


def test_duplicate_concurrent_slot_cannot_regenerate_a_paid_output(tmp_path):
    book=ledger(tmp_path)
    calls=[]
    class Backend:
        last_response=None
        def generate_request(self, req):
            calls.append(1); time.sleep(.03); return result()
    with ThreadPoolExecutor(max_workers=2) as executor:
        values=list(executor.map(lambda _:book.call('same',request('public'),Backend()),range(2)))
    assert values[0]==values[1] and len(calls)==1 and book.inspect()['physical_calls']==1
    before=book.path.read_bytes()
    with pytest.raises(ValueError,match='Replay prompt'): book.call('same',request('different'),None)
    assert book.path.read_bytes()==before


def test_pending_token_reservation_survives_the_rate_window_and_releases_on_commit(tmp_path):
    now=[0.]
    req=request('public')
    tokens=sum(len(m['content'].encode())+len(m['role'].encode()) for m in req.messages)+1024+2048
    sched=scheduling();sched['reserved_tokens_per_minute']=tokens
    book=ledger(tmp_path,scheduling=sched,clock=lambda:now[0])
    first=threading.Event();release=threading.Event();second=threading.Event()
    class Backend:
        last_response=None
        def generate_request(self, req):
            if req.messages[0]['content']=='public':
                first.set(); assert release.wait(5)
            else: second.set()
            return result()
    with ThreadPoolExecutor(max_workers=2) as executor:
        a=executor.submit(book.call,'first',req,Backend());assert first.wait(5)
        now[0]=61.
        # Same byte length, so both requests fit individually in the allocation.
        b=executor.submit(book.call,'second',request('second'),Backend())
        time.sleep(.05);assert not second.is_set()
        release.set();a.result(timeout=5);b.result(timeout=5)
    assert second.is_set() and book.inspect()['physical_calls']==2


def test_prior_unresolved_dispatch_is_rejected_before_a_backend_can_be_used(tmp_path):
    book=CachedAccountingLedger(tmp_path,'fixture',config())
    book.append('reserved',slot='a',attempt='a',parent=None,input_bound=2000,reservation=2000000)
    book.append('dispatched',slot='a',attempt='a',time=time.time())
    with pytest.raises(ValueError,match='Unresolved'):ledger(tmp_path)


def test_old_unknown_charge_stays_held_and_only_named_replacement_is_allowed(tmp_path):
    old=CachedAccountingLedger(tmp_path,'fixture',config());req=request('public')
    from src.arithmetic_data import object_hash
    old.append('reserved',slot='a',attempt='a',parent=None,input_bound=2000,reservation=2000000,request_sha256=object_hash(asdict(req)))
    old.append('dispatched',slot='a',attempt='a',time=time.time()-100)
    event=old.append('failed',slot='a',attempt='a',usage=None,category='synthetic')
    disposition=dict(attempt='a',slot='a',failed_event_sha256=event['sha256'],request_sha256=object_hash(asdict(req)),retained_reservation_nano_usd=2000000)
    book=ledger(tmp_path,acknowledged_failures=[disposition])
    class Backend:
        last_response=None
        def generate_request(self, req): return result()
    before=book.path.read_bytes()
    with pytest.raises(RuntimeError,match='replacement'):book.call('a',req,Backend())
    assert book.path.read_bytes()==before
    book=ledger(tmp_path,acknowledged_failures=[disposition],replacement=disposition)
    book.call('a',req,Backend())
    assert book.inspect()['reserved_exposure_nano_usd']==2000000
    assert book.inspect()['known_cost_nano_usd']>0 and book.inspect()['physical_calls']==2
    assert book.inspect()['blocking_unknown_usage_attempts']==0
    assert Ledger.inspect(book)['blocking_unknown_usage_attempts']==1


def test_rate_and_receipt_wait_does_not_create_a_pre_dispatch_reservation(tmp_path):
    now=[0.];expired=[False]
    def guard():
        if expired[0]:raise RuntimeError('fixture authorization expired')
    sched=scheduling();sched['requests_per_minute']=1
    book=ledger(tmp_path,scheduling=sched,clock=lambda:now[0],guard=guard)
    class Backend:
        last_response=None
        def generate_request(self, req):return result()
    book.call('first',request('first'),Backend())
    before=book.path.read_bytes()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future=executor.submit(book.call,'second',request('second'),Backend())
        time.sleep(.04);assert not future.done()
        expired[0]=True
        with book.condition:book.condition.notify_all()
        with pytest.raises(RuntimeError,match='expired'):future.result(timeout=5)
    assert book.path.read_bytes()==before and book.inspect()['physical_calls']==1


def test_rate_delay_checks_request_token_windows_and_clock_direction(tmp_path):
    now=[0.];sched=scheduling();sched['requests_per_minute']=1
    book=ledger(tmp_path,scheduling=sched,clock=lambda:now[0])
    class Backend:
        last_response=None
        def generate_request(self,req):return result()
    book.call('first',request('public'),Backend())
    now[0]=10.
    with book.condition:assert book._delay(1)>=50
    now[0]=61.
    with book.condition:assert book._delay(1)==0
    now[0]=-1.
    with book.condition:
        with pytest.raises(RuntimeError,match='Clock'):book._delay(1)
    now[0]=61.
    with book.condition:
        with pytest.raises(RuntimeError,match='exceeds'):book._delay(1000001)


def pools():
    records={}
    for benchmark in pools_v2.BENCHMARKS:
        for i in range(5):
            fmt='code' if benchmark=='humaneval' else 'option' if benchmark in ('mmlu','aqua_rat') else 'numeric'
            question=f'def increment_{i}(x):\n    """Add one ({i})."""\n' if fmt=='code' else f'Unique {benchmark} question {i}?'
            key=benchmark+'/'+str(i)
            public=Task(key,benchmark,question,fmt,'ABCD' if benchmark=='mmlu' else 'ABCDE')
            records[key]=dict(question_id=key,role='train',task=asdict(public),reference=key if fmt=='code' else 'B' if fmt=='option' else '6')
    return pools_v2.build(records,{'fixture':'explicitly synthetic'},set(),dict(historical_question_count=282),train_per_benchmark=2,development_per_benchmark=1,seed=888)


def assert_equal_tensors(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,atol=0,rtol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:assert_equal_tensors(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_equal_tensors(x,y)
    else:assert a==b


@pytest.mark.parametrize('head',['numeric','option_abcde','python'])
def test_serial_and_parallel_batches_have_identical_episodes_gradients_selection_and_weights(tmp_path,head,monkeypatch):
    path=tmp_path/'pools.json';path.write_text(json.dumps(pools()))
    body='    return x + 1\n'
    text=body if head=='python' else 'x\n#### B' if head=='option_abcde' else 'x\n#### 6'
    encoder=LockedEncoder(VectorEncoder({body:[1,0],'Python continuation:\n'+body:[0,1]} if head=='python' else {'x':[1,0],'Solution: 6':[0,1]}))
    class Backend:
        simulated=True;model='fixture';last_response=None
        def generate_request(self,req):
            assert 'fixture-hidden-test-canary' not in json.dumps(asdict(req))
            time.sleep(.002)
            return result(text)
    def score(root,key,ref,cfg):
        episode=all_six._episode(root,key)
        return dict(correct=episode['final']['prediction']==body,sha256=fingerprint(dict(key=key,result=episode)))
    if head=='python':
        from src.code_evaluator import evaluator_source_hash, settings as evaluator_settings
        from src.methods.todycomm import code_scoring
        def isolated(prepared,task_id,public,**_extra):
            return dict(task_id=task_id,prompt=public.question,test='fixture-hidden-test-canary',entry_point='increment'),dict(prepared_manifest_sha256='fixture',source_lock_sha256='fixture')
        class Evaluator:
            def __init__(self,cfg):
                self.environment=dict(settings=evaluator_settings(cfg),evaluator_source_sha256=evaluator_source_hash())
            def evaluate(self,public,continuation):
                return dict(task_id=public['task_id'],environment=self.environment,status='passed',passed=True,
                    program_sha256=hashlib.sha256((public['prompt']+continuation).encode()).hexdigest())
        monkeypatch.setattr(code_scoring,'evaluator_task',isolated)
        monkeypatch.setattr(code_scoring,'ContainerEvaluator',Evaluator)
    saved=[];histories=[]
    for workers in (1,3):
        root=tmp_path/str(workers)
        with writer(root):
            caller=Caller(root,'fixture',config(),max_calls=500,simulated=True)
            backends=WorkerBackends(Backend,simulated=True)
            if workers>1:
                caller.concurrent_rollouts_authorized=True
                schedule=scheduling();schedule['reserved_tokens_per_minute']=10000000
                caller.ledger=ledger(root,scheduling=schedule)
            output=train(root/'fit',path,head=head,encoder=encoder,backend=backends,caller=caller,
                settings=Settings(agents=2,rounds=2),steps=2,batch_size=32 if head=='numeric' else 3,evaluate_every=1,
                evaluator_config=dict(context='fixture',image='sha256:'+'1'*64),code_scorer=None if head=='python' else score,
                rollout_workers=workers)
            saved.append(_load_tensor(root/'fit/optimizer_000002.pt'))
            histories.append(output['selection']['history'])
            assert json.loads(Path(output['checkpoint']).read_text())['provenance']['kind']=='fixture'
            assert caller.ledger.inspect()['physical_calls']==len(caller.ledger.inspect()['responses'])
            backends.close()
    assert histories[0]==histories[1]
    assert_equal_tensors(saved[0]['model'],saved[1]['model'])
    assert_equal_tensors(saved[0]['optimizer'],saved[1]['optimizer'])
    assert (saved[0]['best'],saved[0]['best_step'])==(saved[1]['best'],saved[1]['best_step'])


def test_concurrent_post_response_interruption_resumes_without_paid_regeneration_or_cost_reset(tmp_path):
    path=tmp_path/'pools.json';path.write_text(json.dumps(pools()))
    encoder=LockedEncoder(VectorEncoder({'x':[1,0],'Solution: 6':[0,1]}))
    class PowerLoss(BaseException):happened=False
    class Backend:
        simulated=True;last_response=None
        def generate_request(self,req):time.sleep(.003);return result()
    class InterruptedCaller(Caller):
        count=0
        def call(self,*a,**kw):
            output=super().call(*a,**kw)
            with self.ledger.condition:
                self.count+=1
                if self.count==3:
                    PowerLoss.happened=True
                    self.ledger.stop_new_calls()
                    raise PowerLoss()
            return output
    def execute(root,interrupt=False):
        with writer(root):
            caller=(InterruptedCaller if interrupt else Caller)(root,'fixture',config(),max_calls=500,simulated=True)
            caller.ledger=ledger(root);caller.concurrent_rollouts_authorized=True
            backends=WorkerBackends(Backend,simulated=True)
            with ThreadPoolExecutor(max_workers=3) as executor:
                caller.episode_executor=executor
                return train(root/'fit',path,head='numeric',encoder=encoder,backend=backends,caller=caller,
                    settings=Settings(agents=2,rounds=2),steps=2,batch_size=3,evaluate_every=1,rollout_workers=3)
    baseline=tmp_path/'baseline';execute(baseline)
    resumed=tmp_path/'resumed'
    with pytest.raises((PowerLoss,RuntimeError)):execute(resumed,True)
    assert PowerLoss.happened
    before=(resumed/'calls.jsonl').read_bytes()
    snapshot_hashes={str(p.relative_to(resumed)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (resumed/'episodes').rglob('state_*.json')}
    initial=Ledger(resumed,'fixture',config()).inspect()
    assert initial['physical_calls']>=3 and not initial['unknown_usage_attempts']
    execute(resumed)
    assert (resumed/'calls.jsonl').read_bytes().startswith(before)
    assert all(hashlib.sha256((resumed/name).read_bytes()).hexdigest()==sha for name,sha in snapshot_hashes.items())
    expected=Ledger(baseline,'fixture',config()).inspect();actual=Ledger(resumed,'fixture',config()).inspect()
    assert actual['physical_calls']==expected['physical_calls']==len(actual['responses'])
    assert actual['known_cost_nano_usd']==expected['known_cost_nano_usd']>initial['known_cost_nano_usd']
    a=_load_tensor(baseline/'fit/optimizer_000002.pt');b=_load_tensor(resumed/'fit/optimizer_000002.pt')
    assert a['history']==b['history']
    assert_equal_tensors(a['model'],b['model']);assert_equal_tensors(a['optimizer'],b['optimizer'])
    complete_bytes=(resumed/'calls.jsonl').read_bytes()
    execute(resumed)
    assert (resumed/'calls.jsonl').read_bytes()==complete_bytes


def test_parallel_receipt_required_before_encoder_or_provider_construction(tmp_path,monkeypatch):
    from src.methods.todycomm import parallel_epoch as p
    monkeypatch.setattr(p,'check',lambda _:dict(plan_id='fixture',schema_version=2))
    monkeypatch.setattr(p,'MiniLMEncoder',lambda *_:pytest.fail('Encoder before receipt validation'))
    from src.methods.todycomm import backend
    monkeypatch.setattr(backend,'OpenAIBackend',lambda **_:pytest.fail('Provider before receipt validation'))
    receipt=tmp_path/'receipt.json';receipt.write_text('{}')
    with pytest.raises(ValueError,match='receipt'):p.run('unused',receipt)


def test_serial_runner_cannot_mislabel_a_parallel_plan(monkeypatch):
    from src.methods.todycomm import continuation
    monkeypatch.setattr(continuation,'check',lambda _:dict(execution_concurrency={'workers':3}))
    with pytest.raises(ValueError,match='parallel scheduling runner'):continuation.run('unused','unused')


def test_three_mocked_sdk_transports_keep_exact_settings_and_usage_per_slot(tmp_path,monkeypatch):
    import httpx
    import openai
    from src.methods.todycomm.backend import OpenAIBackend
    from src.openai_client import MODEL
    sdk_class=openai.OpenAI
    barrier=threading.Barrier(3);constructors=[];payloads=[]
    def transport(req):
        body=json.loads(req.content);payloads.append(body)
        slot=int(body['messages'][0]['content'].split('-')[-1])
        barrier.wait(timeout=5)
        return httpx.Response(200,headers={'x-request-id':'mock-slot-'+str(slot)},json=dict(id='mock-slot-'+str(slot),object='chat.completion',created=1,
            model=MODEL,choices=[dict(index=0,finish_reason='stop',message=dict(role='assistant',content='#### '+str(slot),refusal=None))],
            usage=dict(prompt_tokens=10+slot,completion_tokens=5+slot,total_tokens=15+2*slot,
                       prompt_tokens_details=dict(cached_tokens=slot))))
    def factory(**kwargs):
        constructors.append(kwargs.copy())
        return sdk_class(**kwargs,http_client=httpx.Client(transport=httpx.MockTransport(transport)))
    monkeypatch.setattr(openai,'OpenAI',factory)
    cfg=config();cfg['model']=MODEL
    book=ledger(tmp_path,config=cfg)
    backends=WorkerBackends(lambda:OpenAIBackend(api_key='fake-no-real-credential'),simulated=False)
    def call(i):
        backends.current()
        return book.call(str(i),request('slot-'+str(i)),backends)
    try:
        with ThreadPoolExecutor(max_workers=3) as executor:values=list(executor.map(call,range(3)))
    finally:backends.close()
    assert len(constructors)==len(payloads)==3
    assert all(c['max_retries']==0 for c in constructors)
    for i,value in enumerate(values):
        assert value.request_id=='mock-slot-'+str(i)
        assert value.usage==dict(input_tokens=10+i,output_tokens=5+i,total_tokens=15+2*i,cached_input_tokens=i)
    assert all(p['model']==MODEL and p['temperature']==1.0 and p['max_completion_tokens']==2048 for p in payloads)
    assert book.inspect()==Ledger(tmp_path,'fixture',cfg).inspect()
