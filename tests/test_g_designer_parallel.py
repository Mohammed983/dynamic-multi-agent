"""Offline parallel dispatch, atomic accounting, fail-stop and exact recovery."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from src.arithmetic_data import object_hash
from src.methods.g_designer import final, study
from src.methods.g_designer import final_execution as execution
from src.methods.g_designer.journal import Journal, InvalidGeneration
from src.methods.g_designer.policy import Policy
from src.openai_client import MODEL
from src.paired_execution import publish

PRICE=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*a,**kw):pytest.fail('Offline test attempted network access')
    monkeypatch.setattr(socket.socket,'connect',forbidden)
    monkeypatch.setattr(socket,'getaddrinfo',forbidden)
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)


def plan(n=16):
    policy=Policy()
    keys=[f'gsm8k/fixture-{i}' for i in range(n)]
    return dict(run_output='/tmp/g_designer_fixture_run',schema=4,method='g_designer_official_code_gpt4o_mini_v1',plan_id='synthetic-final',selected_keys=keys,policy=policy.identity(),
        evaluator_source_sha256='fixture-evaluator',support=policy.support(),blockers=[],maximum_calls_per_question=policy.calls_per_question(),nominal_calls=n*policy.calls_per_question(),
        budget_nano_usd=1000000000,host_source_sha256='synthetic-source',
        generation=dict(model=MODEL,temperature=1,max_output_tokens=2048,timeout=60,
                        minimum_request_interval_seconds=.12,pricing=PRICE),
        scheduling=dict(workers=16,requests_per_minute=100000,reserved_tokens_per_minute=1000000000,
                        minimum_start_gap_seconds=0),
        adaptations=[],paper_reproduction_blockers=[],checkpoints={})


def messages(text='Public question'):
    return [dict(role='user',content=text)]


class Backend:
    model=MODEL
    def __init__(self,text='6',usage=None,model=MODEL,finish='stop',latency=0):
        self.text,self.usage,self.returned_model,self.finish,self.latency=text,usage,model,finish,latency
        self.calls=0;self.last_response=None;self.closed=False
    def generate_messages(self,request):
        self.calls+=1
        if self.latency:time.sleep(self.latency)
        usage=self.usage if self.usage is not None else dict(input_tokens=5,output_tokens=1,total_tokens=6,cached_input_tokens=0)
        self.last_response=dict(usage=usage,returned_model=self.returned_model,finish_reason=self.finish,refusal=None)
        return SimpleNamespace(text=self.text)
    def close(self):self.closed=True


def receipt(p,path):
    value=dict(schema_version=1,method='g_designer',phase='final_test',stage='final_test',plan_id=p['plan_id'],
        model=MODEL,budget_nano_usd=p['budget_nano_usd'],maximum_calls=p['nominal_calls'],run_output=p['run_output'],
        scheduling_sha256=object_hash(p['scheduling']),funding_confirmed=True,
        expires=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())
    publish(path,value);return path


def test_16_simultaneous_calls_have_separate_metadata_and_cached_accounting(tmp_path):
    p=plan();j=execution.ParallelJournal(tmp_path,p,create=True)
    barrier=threading.Barrier(16)
    class Concurrent(Backend):
        def generate_messages(self,request):barrier.wait(timeout=10);return super().generate_messages(request)
    clients=[Concurrent(text=str(i),usage=dict(input_tokens=i+1,output_tokens=1,total_tokens=i+2,cached_input_tokens=0)) for i in range(16)]
    with ThreadPoolExecutor(16) as pool:
        futures=[pool.submit(j.call,k+'/decision',messages(str(i)),clients[i]) for i,k in enumerate(p['selected_keys'])]
        assert [f.result() for f in futures]==[str(i) for i in range(16)]
    assert len(j.ends)==16 and not j.halted
    assert j.accounting()==Journal.accounting(j)
    before=j.path.read_bytes();loaded=execution.ParallelJournal(tmp_path,p);loaded.assert_recoverable()
    assert loaded.accounting()==j.accounting()
    for i,key in enumerate(p['selected_keys']):
        assert loaded.call(key+'/decision',messages(str(i)),Backend())==str(i)
    assert loaded.path.read_bytes()==before


def test_atomic_budget_reservations_prevent_parallel_overspend(tmp_path):
    p=plan(2);p['budget_nano_usd']=1500000
    j=execution.ParallelJournal(tmp_path,p,create=True)
    first=Backend(latency=.1)
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(j.call,p['selected_keys'][0]+'/decision',messages(),first)
        while not j.starts:time.sleep(.001)
        b=pool.submit(j.call,p['selected_keys'][1]+'/decision',messages(),Backend())
        with pytest.raises(RuntimeError,match='ceiling'):b.result()
        assert a.result()=='6'  # Already dispatched response drains after halt.
    assert len(j.starts)==len(j.ends)==1 and j.accounting()['evaluation']['unresolved_reservation_nano_usd']==0
    assert j.accounting()==Journal.accounting(j)


@pytest.mark.parametrize('bad',['unknown','malformed','model','overrun','failed'])
def test_unsafe_response_stops_future_dispatch_and_resume(tmp_path,bad):
    p=plan(2);j=execution.ParallelJournal(tmp_path,p,create=True)
    client=Backend(model='wrong' if bad=='model' else MODEL)
    if bad=='overrun':client.usage=dict(input_tokens=9999,output_tokens=1,total_tokens=10000,cached_input_tokens=0)
    if bad=='malformed':client.usage=dict(input_tokens='bad')
    if bad in {'unknown','failed'}:
        def generate(request):
            client.calls+=1;client.last_response={}
            if bad=='failed':raise RuntimeError('raw provider error must not be stored')
            return SimpleNamespace(text='6')
        client.generate_messages=generate
    with pytest.raises(RuntimeError):j.call(p['selected_keys'][0]+'/decision',messages(),client)
    other=Backend()
    with pytest.raises(RuntimeError):j.call(p['selected_keys'][1]+'/decision',messages(),other)
    assert other.calls==0 and len(j.ends)==1
    loaded=execution.ParallelJournal(tmp_path,p)
    with pytest.raises(RuntimeError,match='unsafe'):loaded.assert_recoverable()
    assert j.accounting()==Journal.accounting(j)
    assert b'raw provider error' not in j.path.read_bytes()


def test_known_invalid_finish_does_not_halt_other_questions(tmp_path):
    p=plan(2);j=execution.ParallelJournal(tmp_path,p,create=True)
    with pytest.raises(InvalidGeneration):j.call(p['selected_keys'][0]+'/decision',messages(),Backend(finish='length'))
    assert not j.halted
    assert j.call(p['selected_keys'][1]+'/decision',messages(),Backend())=='6'
    execution.ParallelJournal(tmp_path,p).assert_recoverable()


def test_rate_limits_hold_old_inflight_and_enforce_request_token_and_gap(tmp_path):
    p=plan(3);p['scheduling']=dict(workers=16,requests_per_minute=2,reserved_tokens_per_minute=7000,minimum_start_gap_seconds=.12)
    j=execution.ParallelJournal(tmp_path,p,create=True)
    j.last_start=100;j.recent.append((100,3500,'pending'))
    assert j.rate_delay(100,3500)==pytest.approx(.12)
    assert j.rate_delay(100.2,3500)==0
    assert j.rate_delay(100.2,3501)>0
    j.recent.append((100.1,1,'pending2'));j.last_start=100.1
    assert j.rate_delay(100.3,1)>0  # request count, despite spare tokens
    assert j.rate_delay(161,1)>0  # still in flight after sixty seconds
    assert j.older_inflight==dict(pending=3500,pending2=1)
    j.ends['pending']={};j.ends['pending2']={}
    assert j.rate_delay(162,3500)==0
    with pytest.raises(RuntimeError,match='Single request'):j.rate_delay(162,7001)
    with pytest.raises(RuntimeError,match='backwards'):j.rate_delay(99,1)


@pytest.mark.parametrize('damage',['missing','empty','truncated','head'])
def test_missing_or_truncated_journal_never_recreated(tmp_path,damage):
    p=plan(1);j=execution.ParallelJournal(tmp_path,p,create=True)
    j.call(p['selected_keys'][0]+'/decision',messages(),Backend())
    if damage=='missing':j.path.unlink()
    elif damage=='empty':j.path.write_text('')
    elif damage=='truncated':j.path.write_text(j.path.read_text().splitlines()[0]+'\n')
    else:j.head.write_text('{}')
    with pytest.raises(RuntimeError,match='journal|head'):execution.ParallelJournal(tmp_path,p)


def test_unresolved_tool_blocks_resume_and_committed_tool_replays(tmp_path):
    p=plan(1);j=execution.ParallelJournal(tmp_path,p,create=True)
    key=p['selected_keys'][0]+'/tool/1';calls=[]
    assert j.memo(key,{},lambda:calls.append(1) or {'answer':'6'},operation='tool')=={'answer':'6'}
    loaded=execution.ParallelJournal(tmp_path,p)
    assert loaded.memo(key,{},lambda:pytest.fail('tool reexecuted'),operation='tool')=={'answer':'6'}
    assert calls==[1] and loaded.accounting()==Journal.accounting(loaded)
    key=p['selected_keys'][0]+'/tool/2'
    with pytest.raises(RuntimeError):loaded.memo(key,{},lambda:(_ for _ in ()).throw(RuntimeError('tool interruption')),operation='tool')
    with pytest.raises(RuntimeError,match='unsafe'):execution.ParallelJournal(tmp_path,p).assert_recoverable()


def test_pending_dispatch_and_context_bounds_never_retry(tmp_path):
    p=plan(1);j=execution.ParallelJournal(tmp_path,p,create=True)
    key=p['selected_keys'][0]+'/decision';request=messages();bound,reserve=j.bounds(request)
    j.append('started','evaluation',key,messages=request,request_hash=object_hash(request),input_bound=bound,reservation=reserve,rate_tokens=j.rate_tokens(request))
    with pytest.raises(RuntimeError,match='unsafe'):execution.ParallelJournal(tmp_path,p).assert_recoverable()
    with pytest.raises(RuntimeError):j.call(key,request,Backend())
    with pytest.raises(ValueError,match='context'):j.bounds(messages('x'*128000))


def test_receipts_bind_final_phase_budget_model_scheduler_and_expiry(tmp_path):
    p=plan();path=receipt(p,tmp_path/'final_approval.json')
    good=json.loads(path.read_text());assert final.validate_receipt(p,path)==good
    for field,value in [('phase','training'),('stage','smoke'),('model','wrong'),('maximum_calls',1),
                        ('budget_nano_usd',1),('scheduling_sha256','other'),('funding_confirmed',1),
                        ('expires',(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat())]:
        path.write_text(json.dumps(good|{field:value}))
        with pytest.raises(ValueError,match='receipt'):final.validate_receipt(p,path)
    with pytest.raises(ValueError,match='authorization'):final.validate_receipt(p,None)


def setup_run(tmp_path,monkeypatch,n=16):
    p=plan(n);p['run_output']=str((tmp_path/'run').resolve());source=tmp_path/'source';source.mkdir();publish(source/'manifest.json',p)
    items=[dict(key=k,benchmark='gsm8k',question=f'Public problem {i}',answer_format='numeric',option_labels='ABCDE') for i,k in enumerate(p['selected_keys'])]
    monkeypatch.setattr(final,'check',lambda *a,**kw:(p,items,{i['key']:'6' for i in items}))
    monkeypatch.setattr(final,'preflight',lambda *a:dict(provider_calls_made=0))
    monkeypatch.setattr(execution,'load_assets',lambda p:({'gsm8k':('model',dict(temporal_logits=None),'encoder')},'source',None))
    monkeypatch.setattr(study.checkpoint,'training_accounting',lambda *a:{})
    # report still uses production journal verification and accounting.
    monkeypatch.setattr(study,'checkpoint_bindings',lambda p:{})
    path=receipt(p,tmp_path/'final_approval.json')
    return p,source,items,path


def test_parallel_run_16_clients_commits_invalid_and_completed_resume_call_free(tmp_path,monkeypatch):
    p,source,items,path=setup_run(tmp_path,monkeypatch)
    clients=[];barrier=threading.Barrier(16);routes=[]
    class Concurrent(Backend):
        def __init__(self):super().__init__();clients.append(self)
        def generate_messages(self,request):barrier.wait(timeout=10);return super().generate_messages(request)
    def task(item,policy,source,model,encoder,journal,backend,**kw):
        assert set(item)=={'key','question','benchmark'} and model=='model'
        routes.append(item['key'])
        text=journal.call(item['key']+'/decision',messages(item['question']),backend)
        return dict(text=text,invalid=item['key']==p['selected_keys'][0])
    monkeypatch.setattr(execution,'execute',task)
    root=tmp_path/'run';report=execution.run(source,root,authorization_file=path,backend_factory=Concurrent)
    assert len(clients)==16 and all(c.closed and c.calls==1 for c in clients) and len(routes)==16
    assert report['benchmarks']['gsm8k']['completed']==16
    before=(root/'events.jsonl').read_bytes()
    monkeypatch.setattr(execution,'load_assets',lambda *a:pytest.fail('assets loaded on completed resume'))
    execution.run(source,root,authorization_file=path,resume=True,backend_factory=lambda:pytest.fail('client constructed'))
    assert (root/'events.jsonl').read_bytes()==before
    study.score(root);after=(root/'events.jsonl').read_bytes();study.score(root)
    assert (root/'events.jsonl').read_bytes()==after
    assert study.report(root)['benchmarks']['gsm8k']['invalid']==1
    execution.run(source,root,authorization_file=path,resume=True,backend_factory=lambda:pytest.fail('client constructed after score'))


def test_partial_clean_replay_reuses_committed_calls_and_commits_exact_request(tmp_path,monkeypatch):
    p,source,items,path=setup_run(tmp_path,monkeypatch,n=1)
    broken=[True];clients=[]
    def factory():client=Backend();clients.append(client);return client
    def task(item,policy,source,model,encoder,journal,backend,**kw):
        first=journal.call(item['key']+'/round/1/agent/0',messages('first'),backend)
        if broken[0]:raise RuntimeError('clean interruption between accepted calls')
        second=journal.call(item['key']+'/decision',messages(first),backend)
        return dict(text=second,invalid=False)
    monkeypatch.setattr(execution,'execute',task)
    root=tmp_path/'run'
    with pytest.raises(RuntimeError,match='stopped'):execution.run(source,root,authorization_file=path,backend_factory=factory)
    assert sum(c.calls for c in clients)==1
    first=execution.ParallelJournal(root,p).ends[items[0]['key']+'/round/1/agent/0']
    broken[0]=False;execution.run(source,root,authorization_file=path,resume=True,backend_factory=factory)
    assert sum(c.calls for c in clients)==2
    assert execution.ParallelJournal(root,p).ends[first['key']]==first


def test_unsafe_resume_rejected_before_client_and_expired_receipt_before_output(tmp_path,monkeypatch):
    p,source,items,path=setup_run(tmp_path,monkeypatch,n=1)
    monkeypatch.setattr(execution,'execute',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('before dispatch')))
    root=tmp_path/'run'
    with pytest.raises(RuntimeError):execution.run(source,root,authorization_file=path,backend_factory=lambda:pytest.fail('client'))
    (root/'events.jsonl').unlink()
    with pytest.raises(RuntimeError,match='Missing journal'):execution.run(source,root,authorization_file=path,resume=True,backend_factory=lambda:pytest.fail('client'))
    value=json.loads(path.read_text());value['phase']='evaluation';path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='receipt'):execution.run(source,tmp_path/'uncreated',authorization_file=path,backend_factory=lambda:pytest.fail('client'))
    assert not (tmp_path/'uncreated').exists()


def test_failure_halts_dispatch_but_other_inflight_response_is_durably_drained(tmp_path):
    p=plan(3);j=execution.ParallelJournal(tmp_path,p,create=True);barrier=threading.Barrier(2)
    class Failure(Backend):
        def generate_messages(self,request):barrier.wait(timeout=10);raise TimeoutError('not logged')
    class Drained(Backend):
        def generate_messages(self,request):
            barrier.wait(timeout=10)
            deadline=time.time()+10
            while not j.halted and time.time()<deadline:time.sleep(.001)
            assert j.halted
            return super().generate_messages(request)
    with ThreadPoolExecutor(2) as pool:
        failed=pool.submit(j.call,p['selected_keys'][0]+'/decision',messages(),Failure())
        drained=pool.submit(j.call,p['selected_keys'][1]+'/decision',messages(),Drained())
        with pytest.raises(RuntimeError):failed.result()
        assert drained.result()=='6'
    assert len(j.ends)==2 and {r['event'] for r in j.ends.values()}=={'returned','failed'}
    with pytest.raises(RuntimeError):j.call(p['selected_keys'][2]+'/decision',messages(),Backend())
    assert len(j.starts)==2


def test_production_executor_parallel_matches_sequential_graphs_prompts_tools_and_routing(tmp_path):
    import torch
    from test_g_designer import Assets, Encoder
    from src.methods.g_designer.executor import execute
    from src.methods.g_designer.official_graph import build_model
    torch.manual_seed(42);model=build_model().eval()
    p=plan(16);policy=Policy();assets=Assets();encoder=execution.LockedEncoder(Encoder())
    public=[dict(key=k,benchmark='gsm8k',question=f'Synthetic arithmetic problem {i}') for i,k in enumerate(p['selected_keys'])]
    parallel=execution.ParallelJournal(tmp_path/'parallel',p,create=True)
    reference=execution.ParallelJournal(tmp_path/'reference',p,create=True)
    def tools(kind,code,examples):return dict(answer='6',status='success')
    def run(item,journal):return execute(item,policy,assets,model,encoder,journal,Backend(latency=.001),tools=tools)
    with ThreadPoolExecutor(16) as pool:actual=list(pool.map(lambda i:run(i,parallel),public))
    expected=[run(i,reference) for i in public]
    assert actual==expected and len(parallel.starts)==len(reference.starts)==16*policy.calls_per_question()
    assert all(parallel.starts[k]['messages']==reference.starts[k]['messages'] and
               parallel.starts[k]['request_hash']==reference.starts[k]['request_hash'] for k in parallel.starts)
    assert any(t['temporal_sources'] for r in actual for t in r['trace'])
    assert any(t['spatial_sources'] for r in actual for t in r['trace'])
    assert parallel.accounting()==Journal.accounting(parallel)
    before=parallel.path.read_bytes()
    replay=execution.ParallelJournal(tmp_path/'parallel',p)
    class NoBackend:
        model=MODEL
        def generate_messages(self,request):pytest.fail('replay generated again')
    def no_tools(*args):pytest.fail('replay executed a tool again')
    assert [execute(i,policy,assets,model,encoder,replay,NoBackend(),tools=no_tools) for i in public]==expected
    assert replay.path.read_bytes()==before


def test_rate_token_underestimate_is_unsafe_on_reload(tmp_path,monkeypatch):
    p=plan(1)
    monkeypatch.setattr(execution.ParallelJournal,'rate_tokens',lambda self,m:self.max_output_tokens+10)
    j=execution.ParallelJournal(tmp_path,p,create=True)
    with pytest.raises(RuntimeError):j.call(p['selected_keys'][0]+'/decision',messages(),Backend(usage=dict(input_tokens=11,output_tokens=1,total_tokens=12,cached_input_tokens=0)))
    loaded=execution.ParallelJournal(tmp_path,p)
    with pytest.raises(RuntimeError,match='unsafe'):loaded.assert_recoverable()


def test_minimum_dispatch_gap_is_shared_across_threads(tmp_path):
    p=plan(4);p['scheduling']['minimum_start_gap_seconds']=.01
    j=execution.ParallelJournal(tmp_path,p,create=True)
    with ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(j.call,k+'/decision',messages(),Backend()) for k in p['selected_keys']]
        assert all(f.result()=='6' for f in futures)
    starts=sorted(r['metadata']['dispatch_started'] for r in j.ends.values())
    assert all(b-a>=.0099 for a,b in zip(starts,starts[1:]))


@pytest.mark.parametrize('stop',['operator','deadline'])
def test_operator_stop_or_expiry_prevents_new_call(tmp_path,stop):
    p=plan(1);j=execution.ParallelJournal(tmp_path,p,create=True);client=Backend()
    if stop=='operator':(tmp_path/'STOP_REQUESTED.json').write_text('{}')
    else:j.deadline=datetime.now(timezone.utc)-timedelta(seconds=1)
    with pytest.raises(RuntimeError):j.call(p['selected_keys'][0]+'/decision',messages(),client)
    assert client.calls==0 and not j.starts


def test_one_approved_output_root_cannot_launch_duplicate_run(tmp_path,monkeypatch):
    p,source,items,path=setup_run(tmp_path,monkeypatch,n=1)
    with pytest.raises(ValueError,match='one output root'):
        execution.run(source,tmp_path/'other-output',authorization_file=path,backend_factory=lambda:pytest.fail('client'))
    assert not (tmp_path/'other-output').exists()
