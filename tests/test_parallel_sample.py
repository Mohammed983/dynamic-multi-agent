"""Offline safety, multiprocessing admission, native graph parity and recovery."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import json
import multiprocessing
import socket
import threading
import time

import pytest
import torch

from src.arithmetic_data import object_hash
from src.method_protocol import MethodCompletion,MethodRequest
from src.parallel_eval.broker import Broker,METHODS,MODEL,cost,dumps,request_hash
from src.parallel_eval.runner import Calls
from src.parallel_eval.adapters import LocalRNG


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    def forbidden(*a,**k):raise AssertionError('Network forbidden in offline test')
    monkeypatch.setattr(socket.socket,'connect',forbidden)
    monkeypatch.setattr(socket,'getaddrinfo',forbidden)
    monkeypatch.setattr(socket,'create_connection',forbidden)


def response(text='#### 6',**kwargs):
    return MethodCompletion(text,dict(input_tokens=10,output_tokens=2,total_tokens=12,cached_input_tokens=0),
                            MODEL,'fixture','stop',False,None,.001).__class__(
        **(asdict(MethodCompletion(text,dict(input_tokens=10,output_tokens=2,total_tokens=12,cached_input_tokens=0),
               MODEL,'fixture','stop',False,None,.001))|kwargs))


def create(tmp_path,**kwargs):
    rows=[dict(method=m,budget=10**10,cap=10000) for m in METHODS]
    return Broker.create(tmp_path,dict(plan_id='fixture'),rows,**kwargs)


def request():return MethodRequest((dict(role='user',content='3+3'),),top_logprobs=0)


def test_six_method_pool_is_atomic_and_reserves_full_inflight_beyond_window(tmp_path):
    b=create(tmp_path,pool_rpm=6,pool_tpm=6*3048);clock=[1000.];b.clock=lambda:clock[0]
    leases=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        leases=list(pool.map(lambda m:b.try_admit(m,m+'/1',asdict(request()),1000),METHODS))
    assert all(leases)
    clock[0]+=61
    assert b.try_admit('dytopo','next',asdict(request()),1000) is None
    b.finish('st_evo','st_evo/1',leases[1],response())
    lease=b.try_admit('dytopo','next',asdict(request()),1000)
    assert lease
    with b.tx() as db:
        active=list(db.execute('SELECT * FROM calls WHERE state!="response" OR started>?',(clock[0]-60,)))
    assert len(active)==6 and sum(r['tokens'] for r in active)==6*3048


def test_completion_does_not_release_rolling_window_early(tmp_path):
    b=create(tmp_path,pool_rpm=1,pool_tpm=10000);clock=[1000.];b.clock=lambda:clock[0]
    lease=b.try_admit('dytopo','one',asdict(request()),1000);b.finish('dytopo','one',lease,response())
    clock[0]+=1
    assert b.try_admit('st_evo','two',asdict(request()),1000) is None
    clock[0]+=60
    assert b.try_admit('st_evo','two',asdict(request()),1000)


def test_local_tpm_and_gap_hold_even_when_global_has_room(tmp_path):
    b=create(tmp_path);clock=[1000.];b.clock=lambda:clock[0]
    assert b.try_admit('dytopo','a',asdict(request()),99000)
    clock[0]+=.1
    assert b.try_admit('dytopo','b',asdict(request()),1000) is None
    clock[0]+=1
    assert b.try_admit('dytopo','c',asdict(request()),99000) is None
    assert b.try_admit('st_evo','d',asdict(request()),99000)
    with pytest.raises(ValueError,match='allowance'):b.try_admit('dysco','big',asdict(request()),200000)


def test_budget_atomic_reservations_and_model_violation_stop_all_dispatch(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000.
    with b.tx() as db:db.execute('UPDATE methods SET budget=1500000 WHERE name="dytopo"')
    with pytest.raises(RuntimeError,match='budget'):b.try_admit('dytopo','large',asdict(request()),10000)
    lease=b.try_admit('dytopo','valid',asdict(request()),1000)
    with pytest.raises(RuntimeError,match='violation'):b.finish('dytopo','valid',lease,response(model='wrong'))
    with pytest.raises(RuntimeError,match='halted'):b.try_admit('dysco','no',asdict(request()),1000)
    assert b.status()['dytopo']['held']>0


def test_unknown_new_dispatch_cannot_be_retried_and_other_method_can_drain(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000.
    lease=b.try_admit('dytopo','a',asdict(request()),1000)
    with pytest.raises(RuntimeError,match='Unresolved'):Broker(tmp_path).verify()
    with pytest.raises(RuntimeError,match='Unresolved'):b.cached('dytopo','a',asdict(request()))
    b.verify(method='st_evo')
    b.halt('dytopo','failure')
    b.finish('dytopo','a',lease,response())
    assert b.cached('dytopo','a',asdict(request())).text=='#### 6'


def test_imported_failure_has_exact_one_replacement_and_preserves_original_charge(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000.;payload=asdict(request())
    with b.tx() as db:
        db.execute('UPDATE methods SET base_calls=1,held=999 WHERE name="dytopo"')
        db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                   ('dytopo','failed',request_hash('dytopo',payload),None,'imported_failure',None,0,0,0,None,None))
    with pytest.raises(ValueError,match='changed'):b.cached('dytopo','failed',asdict(MethodRequest((dict(role='user',content='changed'),))))
    lease=b.try_admit('dytopo','failed',payload,1000)
    assert lease
    with pytest.raises(RuntimeError,match='unresolved'):b.try_admit('dytopo','failed',payload,1000)
    b.finish('dytopo','failed',lease,response())
    assert b.status()['dytopo']['held']==999
    assert b.cached('dytopo','failed',payload)==response()


def test_missing_or_corrupt_state_does_not_silently_restart(tmp_path):
    with pytest.raises(RuntimeError,match='Missing'):Broker(tmp_path)
    b=create(tmp_path);b.outcome('dytopo','a',dict(prediction='6'))
    with b.tx() as db:db.execute('UPDATE outcomes SET value=?',(dumps(dict(prediction='7')),))
    with pytest.raises(RuntimeError,match='corrupt'):b.verify()


def test_local_tool_intent_is_not_reexecuted_after_interruption(tmp_path):
    b=create(tmp_path);called=[]
    def broken():called.append(1);raise RuntimeError('interrupted tool')
    with pytest.raises(RuntimeError):b.memo('g_designer','tool',dict(code='public only'),broken)
    with pytest.raises(RuntimeError,match='unresolved'):b.memo('g_designer','tool',dict(code='public only'),broken)
    assert called==[1]
    with pytest.raises(RuntimeError,match='local/tool'):b.verify()


def _multiprocess_admit(root,method,barrier,queue):
    # Spawn children explicitly disable networking too.
    socket.socket.connect=lambda *a,**k:(_ for _ in ()).throw(AssertionError('network'))
    b=Broker(root,clock=lambda:1000.);barrier.wait(10)
    lease=b.try_admit(method,method+'/slot',asdict(request()),1000)
    queue.put((method,lease))


def test_six_real_processes_share_one_controller(tmp_path):
    create(tmp_path,pool_rpm=3,pool_tpm=3*3048)
    ctx=multiprocessing.get_context('spawn');barrier=ctx.Barrier(6);queue=ctx.Queue()
    processes=[ctx.Process(target=_multiprocess_admit,args=(tmp_path,m,barrier,queue)) for m in METHODS]
    for p in processes:p.start()
    rows=[queue.get(timeout=30) for _ in processes]
    for p in processes:p.join(30);assert p.exitcode==0
    assert sum(lease is not None for _,lease in rows)==3
    b=Broker(tmp_path)
    with b.tx() as db:
        calls=list(db.execute('SELECT * FROM calls'))
    assert len(calls)==3 and sum(r['tokens'] for r in calls)==3*3048


def test_st_evo_thread_local_rng_matches_native_seeded_execution():
    from src.methods.st_evo.runtime import execute
    class Scheduler:
        def __call__(self,features,adj_mx,**kw):return None,torch.randn((4,8))
    class Memory:
        def retrieve(self,query):return None
    item=dict(key='gsm8k/toy',benchmark='gsm8k',question='3+3',answer_format='numeric',option_labels='ABCDE')
    features=torch.ones((4,8));query=torch.ones(8)
    def call(slot,req):
        time.sleep(.001)
        return response(logprobs=[dict(token='6',top_logprobs=[dict(token='6',logprob=-.1)])])
    def native(seed):
        with torch.random.fork_rng(),torch.no_grad():
            torch.manual_seed(seed)
            return execute(item,Scheduler(),features,query,Memory(),call).trace
    expected={seed:native(seed) for seed in range(4)}
    def parallel(seed):
        rng=LocalRNG(seed)
        with torch.no_grad():return execute(item,Scheduler(),features,query,Memory(),call,rng_context=rng.context).trace
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual=list(pool.map(parallel,range(4)))
    assert actual==list(expected.values())


def test_calls_replay_is_keyless_and_no_provider_after_completed_response(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000.
    row=dict(method='dytopo',selected_keys=['gsm8k/toy'],native={})
    receipt=tmp_path/'receipt.json'
    receipt.write_text(dumps(dict(plan_id='fixture',output=str(tmp_path.resolve()),funding_confirmed=True,
        exact_replacements_confirmed=True,expires_at=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())))
    counter=[]
    class Backend:
        def generate_request(self,req):counter.append(1);return response()
        def close(self):pass
    calls=Calls(b,row,receipt,threading.Event(),factory=Backend)
    slot='gsm8k/toy/round/0/worker/Solver'
    assert calls(slot,request())==response()
    receipt.unlink()
    def forbidden():raise AssertionError('Replay constructed provider')
    replay=Calls(b,row,receipt,threading.Event(),factory=forbidden)
    assert replay(slot,request())==response() and counter==[1]
    with pytest.raises(ValueError,match='Unselected'):replay('gsm8k/foreign/round/0/worker/Solver',request())


def test_expired_receipt_blocks_before_backend_or_reservation(tmp_path):
    b=create(tmp_path);receipt=tmp_path/'receipt.json'
    receipt.write_text(dumps(dict(plan_id='fixture',output=str(tmp_path.resolve()),funding_confirmed=True,
        exact_replacements_confirmed=True,expires_at=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat())))
    def forbidden():raise AssertionError('Unfunded provider constructed')
    calls=Calls(b,dict(method='dytopo',selected_keys=['gsm8k/toy'],native={}),receipt,threading.Event(),factory=forbidden)
    with pytest.raises(RuntimeError,match='Expired'):calls('gsm8k/toy/round/0/worker/Solver',request())
    assert b.status()['dytopo']['held']==0

@pytest.mark.parametrize('method',METHODS)
@pytest.mark.parametrize('instrumented',[False,True])
def test_native_adapters_serial_parallel_prompt_graph_and_output_parity(tmp_path,monkeypatch,method,instrumented):
    """Real frozen checkpoints and encoders; scripted responses, no hidden tests."""
    import copy
    from src.parallel_eval.adapters import Adapter
    from src.parallel_eval.preparation import native_plan,check_native,selected_items
    from src.methods.g_designer import tools
    monkeypatch.setenv('HF_HUB_OFFLINE','1');monkeypatch.setenv('TRANSFORMERS_OFFLINE','1')
    class PublicTools:
        def __init__(self,*a):pass
        def __call__(self,*a):return dict(answer='6',passed=False,feedback='Offline public-tool fixture')
    monkeypatch.setattr(tools,'PublicTools',PublicTools)
    path=native_plan(method);native=check_native(method,path)
    items,_=selected_items(path)
    items=[{k:next(i for i in items if i['benchmark']==benchmark)[k] for k in ['key','benchmark','question','answer_format','option_labels']} for benchmark in ['gsm8k','aqua_rat','mmlu','humaneval']]
    one=create(tmp_path/'serial');two=create(tmp_path/'parallel')
    adapter=Adapter(method,path,native,one,tmp_path/'serial/work')
    parallel=copy.copy(adapter);parallel.broker=two;parallel.work=tmp_path/'parallel/work'
    class Scripted:
        guard=staticmethod(lambda:None)
        def __init__(self):self.requests=[]
        def __call__(self,slot,req):
            self.requests.append((slot,object_hash(asdict(req))))
            time.sleep(.001)
            if method=='dytopo':
                system=req.messages[0]['content'];role=system.split('You are ')[1].split('.')[0].split(',')[0]
                payload=dict(public_content='Fixture public',private_content={'Solver':'Fixture private'},q_vector='need',k_vector='offer')
                if role=='Manager':payload.update(private_content={},is_complete=True,next_goal='')
                if role in ['Solver','Developer']:payload['answer']=('    return None\n' if role=='Developer' else 'A' if 'uppercase choice' in system else '6')
                return response(text=json.dumps(payload))
            code='function' in str(req.messages).lower() and '/HumanEval/' in slot
            if method=='dysco' and code:
                if '/solve/' in slot or '/revise/' in slot:
                    row=dict(answer='    return None\n',reasoning='Fixture.',confidence=.8)
                    if '/revise/' in slot:row.update(decision='keep',adopted_feedback=[])
                    text=json.dumps(row)
                elif '/critique/' in slot:text='Agreement: agree\nKey Reason: Fixture.\nPossible Issue: None\nSuggested Revision: None'
                else:text='Score: 1\nRationale: Fixture.'
                return response(text=text)
            if method=='dysco':
                from src.methods.dysco.study import ConsensusFixture
                return ConsensusFixture().generate_request(req)
            text='    return None\n' if code else (('Final answer: A' if method=='st_evo' else 'ANSWER: A') if 'option' in str(req.messages).lower() or 'ANSWER: X' in str(req.messages) else '#### 6')
            return response(text=text,logprobs=[dict(token='6',top_logprobs=[dict(token='6',logprob=-.1)])])
    def run(a,item):
        script=Scripted()
        from src.runtime_timing.traces import Recorder,current
        token=current.set(Recorder(item,method,'fixture')) if getattr(a,'timing_instrumented',False) else None
        try:value=a.execute(item,script)
        finally:
            if token is not None:current.reset(token)
        expected='return None' if item['answer_format']=='code' else 'A' if item['answer_format']=='option' else '6'
        assert value['prediction'] is not None and value['prediction'].strip()==expected, (method,item['answer_format'],value['raw'].get('parsed',{}))
        return script.requests,object_hash(value)
    expected=[run(adapter,item) for item in items]
    if instrumented:
        from src.runtime_timing.traces import instrument
        parallel=instrument(parallel);parallel.timing_instrumented=True
    with ThreadPoolExecutor(max_workers=3) as pool:actual=list(pool.map(lambda i:run(parallel,i),items))
    assert actual==expected


@pytest.mark.parametrize('workers',[4,16])
def test_complete_method_and_keyless_resume_preserve_all_paid_calls(tmp_path,monkeypatch,workers):
    from src.parallel_eval import runner
    b=create(tmp_path);items=[dict(key=f'gsm8k/toy{i}',benchmark='gsm8k',question='3+3',answer_format='numeric',option_labels='ABCDE') for i in range(16)]
    row=dict(method='dytopo',workers=workers,budget=10**10,native=dict(evaluator={}),native_path='fixture',selected_keys=[i['key'] for i in items])
    monkeypatch.setattr(runner,'load',lambda *a,**k:dict(methods=[row]))
    monkeypatch.setattr(runner,'selected_items',lambda *a:(items,{i['key']:'6' for i in items}))
    monkeypatch.setattr('src.code_evaluator.preflight',lambda *a:None)
    receipt=tmp_path/'receipt.json';receipt.write_text(dumps(dict(plan_id='fixture',output=str(tmp_path.resolve()),funding_confirmed=True,
        exact_replacements_confirmed=True,expires_at=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())))
    clients=[];barrier=threading.Barrier(workers)
    class Backend:
        def __init__(self):clients.append(self)
        def generate_request(self,req):barrier.wait(30);return response()
        def close(self):pass
    def call_factory(*a):return Calls(*a,factory=Backend)
    class Adapter:
        def __init__(self,*a):pass
        def execute(self,item,calls):
            value=calls(item['key']+'/round/0/worker/Solver',request())
            return dict(prediction='6',invalid=False,raw=dict(text=value.text))
    result=runner.run_method(tmp_path,'dytopo',receipt,adapter_factory=Adapter,call_factory=call_factory)
    assert result['committed']==result['scored']==len(clients)==16
    before=b.status();receipt.unlink()
    def forbidden(*a):raise AssertionError('Completed resume constructed runtime/provider')
    result=runner.run_method(tmp_path,'dytopo',receipt,adapter_factory=forbidden,call_factory=forbidden)
    assert result['committed']==16 and b.status()==before


def test_supervisor_starts_all_six_before_waiting_and_binds_fresh_receipt(tmp_path,monkeypatch):
    from src.parallel_eval import runner
    rows=[dict(method=m,budget=10**10,cap=10000) for m in METHODS]
    b=Broker.create(tmp_path,dict(plan_id='fixture',purpose='final_accuracy_continuation'),rows)
    monkeypatch.setenv('OPENAI_API_KEY','offline-fixture-key')
    packet=dict(schema=2,purpose='final_accuracy_continuation',active_methods=list(METHODS),source={},plan_id='fixture',methods=rows,failures=[])
    monkeypatch.setattr('src.parallel_eval.launch_support.load_key',lambda *a:'offline-fixture-key')
    monkeypatch.setattr(runner,'load',lambda *a,**k:packet)
    monkeypatch.setattr(runner,'release_static_capacity',lambda *a:False)
    started=[]
    class Process:
        def __init__(self,command,**kwargs):
            assert kwargs['start_new_session'] is True
            self.pid=len(started)+1;self.returncode=0;started.append(command)
        def poll(self):return 0 if len(started)==6 else None
        def wait(self):assert len(started)==6;return 0
        def send_signal(self,s):pass
    monkeypatch.setattr(runner.subprocess,'Popen',Process)
    assert runner.launch(tmp_path,funding=True,replacements=True)==0
    assert [c[c.index('--method')+1] for c in started]==list(METHODS)
    receipt=json.loads(next(tmp_path.glob('*_approval.json')).read_text())
    assert receipt['exact_slots']==packet['failures'] and receipt['budgets']=={m:10**10 for m in METHODS}
    assert b.pool()==[2500,1000000]


def test_offline_reprepare_preserves_parent_and_refuses_any_paid_dispatch(tmp_path,monkeypatch):
    from src.parallel_eval import preparation as prep
    parent=tmp_path/'parent';rows=[dict(method=m,budget=10**10,cap=10000,base_calls=0,known=0,held=0,
        native={},native_path='fixture',selected_keys=[],remaining=580) for m in METHODS]
    packet=dict(methods=rows,source={},historical_files={},failures=[],provider_calls_made=0)
    packet['plan_id']=object_hash(packet)
    parent.mkdir();(parent/'plan.json').write_text(dumps(packet));(parent/'prepared.json').write_text(dumps(dict(plan_id=packet['plan_id'],provider_calls_made=0)));raw=(parent/'plan.json').read_bytes()
    b=Broker.create(parent,dict(plan_id=packet['plan_id']),rows)
    old=tmp_path/'old';(old/'todycomm/run').mkdir(parents=True);(old/'todycomm/run/calls.jsonl').write_text('')
    monkeypatch.setattr(prep,'OLD',old);monkeypatch.setattr(prep,'source_files',lambda:[])
    monkeypatch.setattr(prep,'check_native',lambda *a,**k:{})
    new=prep.refresh_offline_preparation(parent,tmp_path/'new')
    assert new['parent_preparation']['plan_id']==packet['plan_id']
    assert (parent/'plan.json').read_bytes()==raw
    fresh=Broker(tmp_path/'new');fresh.verify()
    with fresh.tx() as db:assert len(list(db.execute('PRAGMA table_info(waiting)')))==5
    b.clock=lambda:1000.
    lease=b.try_admit('dytopo','one',asdict(request()),1000);b.finish('dytopo','one',lease,response())
    with pytest.raises(ValueError,match='after dispatch'):
        prep.refresh_offline_preparation(parent,tmp_path/'forbidden')


def test_queued_questions_are_admitted_in_order_within_a_method(tmp_path):
    b=create(tmp_path,pool_rpm=10,pool_tpm=5000);clock=[1000.];b.clock=lambda:clock[0]
    first=b.try_admit('dytopo','first',asdict(request()),1000)
    clock[0]+=.2
    assert b.try_admit('dytopo','older',asdict(request()),1000) is None
    clock[0]+=.2
    assert b.try_admit('dytopo','younger',asdict(request()),1000) is None
    b.finish('dytopo','first',first,response());clock[0]+=61
    # Refresh the older waiter's liveness before testing fairness.
    assert b.try_admit('dytopo','older',asdict(request()),1000)
    assert b.try_admit('dytopo','younger',asdict(request()),1000) is None


def test_incomplete_import_cannot_launch_or_be_treated_as_fresh_work(tmp_path):
    from src.parallel_eval.preparation import load
    (tmp_path/'plan.json').write_text(dumps(dict(plan_id='incomplete')))
    with pytest.raises(ValueError,match='did not finish'):load(tmp_path)
    (tmp_path/'prepared.json').write_text(dumps(dict(plan_id='other',provider_calls_made=0)))
    with pytest.raises(ValueError,match='marker mismatch'):load(tmp_path)


def test_continuation_cannot_be_copied_to_reset_the_output_budget(tmp_path):
    from src.parallel_eval.preparation import load
    packet=dict(output_root=str(tmp_path/'original'))
    packet['plan_id']=object_hash(packet)
    (tmp_path/'plan.json').write_text(dumps(packet))
    (tmp_path/'prepared.json').write_text(dumps(dict(plan_id=packet['plan_id'],provider_calls_made=0)))
    with pytest.raises(ValueError,match='exact output root'):load(tmp_path)


def paid_parent(tmp_path,monkeypatch,*,complete=True):
    import platform
    from src.parallel_eval import preparation as prep
    parent=tmp_path/'paid';parent.mkdir()
    rows=[dict(method=m,budget=10**10,cap=10000,base_calls=0,known=0,held=0,
        native={},native_path='fixture',selected_keys=['gsm8k/toy'],remaining=580,workers=16) for m in METHODS]
    p=dict(output_root=str(parent.resolve()),methods=rows,source={},historical_files={},failures=[],
           python=platform.python_version(),versions={},provider_calls_made=0)
    p['plan_id']=object_hash(p)
    (parent/'plan.json').write_text(dumps(p));(parent/'prepared.json').write_text(dumps(dict(plan_id=p['plan_id'],provider_calls_made=0)))
    b=Broker.create(parent,dict(plan_id=p['plan_id']),rows);b.clock=lambda:time.time()-120
    slot='gsm8k/toy/round/0/worker/Solver';lease=b.try_admit('dytopo',slot,asdict(request()),1000)
    if complete:
        b.finish('dytopo',slot,lease,response());b.halt('dytopo','operator_interruption')
        b.outcome('dytopo','gsm8k/toy',dict(prediction='6',invalid=False))
        b.score('dytopo','gsm8k/toy',dict(correct=True))
    monkeypatch.setattr(prep,'source_files',lambda:[])
    monkeypatch.setattr(prep,'check_native',lambda *a,**k:{})
    monkeypatch.setattr(prep,'selected_items',lambda *a:([dict(key='gsm8k/toy')],{}))
    return parent,b,slot


def test_four_worker_paid_continuation_reuses_responses_outcomes_costs_and_caps(tmp_path,monkeypatch):
    from src.parallel_eval.preparation import continue_paid_run
    parent,b,slot=paid_parent(tmp_path,monkeypatch)
    old_plan=(parent/'plan.json').read_bytes();old_status=b.status()
    p=continue_paid_run(parent,tmp_path/'four',workers=4)
    assert p['workers_per_method']==4 and all(r['workers']==4 for r in p['methods'])
    assert p['parent_continuation']['committed_new_responses']==1 and p['failures']==[]
    assert (parent/'plan.json').read_bytes()==old_plan and b.status()==old_status
    from src.parallel_eval.preparation import load
    assert load(tmp_path/'four')['workers_per_method']==4
    fresh=Broker(tmp_path/'four');fresh.verify()
    assert fresh.cached('dytopo',slot,asdict(request()))==response()
    state=fresh.status()['dytopo']
    assert state['base_calls']==1 and state['known']==old_status['dytopo']['known']
    assert state['held']==old_status['dytopo']['held'] and state['cap']==old_status['dytopo']['cap']
    assert state['budget']==old_status['dytopo']['budget'] and state['halt'] is None
    assert state['committed']==state['scored']==1
    with fresh.tx() as db:assert db.execute('SELECT count(*) FROM calls WHERE started IS NOT NULL').fetchone()[0]==0


def test_four_worker_continuation_refuses_ambiguous_calls_without_replacement(tmp_path,monkeypatch):
    from src.parallel_eval.preparation import continue_paid_run
    parent,b,slot=paid_parent(tmp_path,monkeypatch,complete=False)
    with pytest.raises(RuntimeError,match='Unresolved dispatch'):
        continue_paid_run(parent,tmp_path/'blocked',workers=4)
    assert not (tmp_path/'blocked/prepared.json').exists()
    assert b.status()['dytopo']['held']>0


def test_four_worker_continuation_refuses_a_parent_writer(tmp_path,monkeypatch):
    from src.parallel_eval.preparation import continue_paid_run
    parent,b,slot=paid_parent(tmp_path,monkeypatch)
    (parent/'dytopo').mkdir();(parent/'dytopo/writer.lock').write_text('1')
    with pytest.raises(ValueError,match='writer lock'):continue_paid_run(parent,tmp_path/'blocked')
