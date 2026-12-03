"""Sixteen-worker verification with scripted responses and no network access."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import threading

import pytest

from src.arithmetic_data import ROOT, digest, object_hash
from src.method_execution import Ledger
from src.method_protocol import MethodRequest, MethodCompletion
from src.methods.dysco import final, final_execution, study
from src.paired_execution import read_json


@pytest.fixture(scope='module')
def fast_plan(tmp_path_factory):
    path=tmp_path_factory.mktemp('dysco-16-offline')/'plan'
    final.prepare(ROOT/'configs/dysco_final_fast.yaml',path)
    return path


@pytest.fixture
def manifest(fast_plan):
    return final.check(fast_plan)[0]


def request(tag='public'):
    return MethodRequest((dict(role='user',content=tag),),0)


def test_shared_allocation_is_per_study_not_per_worker(manifest):
    shared=read_json(ROOT/'configs/openai_rate_limits.json')['per_instance_planning_budget']
    assert manifest['scheduling']==dict(name='independent_questions_16_shared_v1',workers=16,
        requests_per_minute=shared['requests_per_minute'],reserved_tokens_per_minute=shared['reserved_tokens_per_minute'],
        minimum_start_gap_seconds=shared['request_only_minimum_start_gap_seconds'])
    assert not read_json(ROOT/'configs/dysco_throughput_profile.json')['live_timing_authorized']


def test_sixteen_distinct_clients_keep_response_and_usage_identity(manifest,tmp_path):
    c=final_execution.Coordinator(tmp_path,manifest,simulated=True)
    barrier=threading.Barrier(16)
    clients=[]
    class Backend(study.ConsensusFixture):
        def __init__(self):super().__init__();clients.append(self)
        def generate_request(self,r):
            tag=r.messages[0]['content'];n=int(tag)
            barrier.wait(10)
            return MethodCompletion(tag,dict(input_tokens=n+1,output_tokens=1,total_tokens=n+2,cached_input_tokens=0),
                manifest['generation']['model'],'request-'+tag,'stop',False,None,0.)
    def call(pair):
        n,key=pair
        result=c.call(key+'/round/0/solve/0',request(str(n)),Backend,[])
        assert result.text==str(n) and result.request_id=='request-'+str(n) and result.usage['input_tokens']==n+1
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(call,enumerate(manifest['supported_keys'][:16])))
    assert len({id(client) for client in clients})==16
    assert [e['event'] for e in c.ledger.events[:32]]==['reserved','dispatched']*16
    assert c.state==Ledger.inspect(c.ledger) and c.state['physical_calls']==16
    assert object_hash(final_execution.Coordinator(tmp_path,manifest,simulated=True).state)==object_hash(c.state)


def test_sixteen_question_workflow_preserves_stage_order_and_keyless_resume(fast_plan,manifest,tmp_path,monkeypatch):
    barrier=threading.Barrier(16)
    clients=[]
    class Backend(study.ConsensusFixture):
        def __init__(self):super().__init__();self.first=True;self.closed=False;clients.append(self)
        def generate_request(self,r):
            if self.first:self.first=False;barrier.wait(10)
            return super().generate_request(r)
        def close(self):self.closed=True
    root=tmp_path/'fixture';keys=manifest['supported_keys'][:16]
    value=final.run(fast_plan,root,fixture_factory=Backend,fixture_keys=keys)
    assert value['physical_api_calls']==0 and value['simulated_dispatches']==480
    assert len(clients)==16 and all(client.closed for client in clients)
    assert sum(b['scored'] for b in value['benchmarks'].values())==16
    ledger=Ledger(root,manifest['plan_id'],final_execution.config(manifest))
    for key in keys:
        stages=[e['slot'].split('/round/')[1].split('/')[1] for e in ledger.events
                if e['event']=='reserved' and e['slot'].startswith(key+'/round/')]
        assert stages==['solve']*6+['critique']*12+['revise']*6+['verify']*6
    before=digest(root/'calls.jsonl')
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    monkeypatch.setattr(final,'_backend',lambda _:pytest.fail('Completed fixture resume constructed API backend'))
    final.verify_resume(root,fixture=True)
    assert digest(root/'calls.jsonl')==before and len(clients)==16


def test_sixteen_worker_partial_resume_never_repeats_committed_requests(fast_plan,manifest,tmp_path,monkeypatch):
    original=final.artifact;interrupted=[False]
    def interrupt(root,namespace,key,identity,value=None):
        if namespace=='rounds' and value is not None and key[1]==0 and not interrupted[0]:
            interrupted[0]=True
            raise RuntimeError('Synthetic interruption after committed initialization')
        return original(root,namespace,key,identity,value)
    root=tmp_path/'fixture';keys=manifest['supported_keys'][:16]
    with monkeypatch.context() as patch:
        patch.setattr(final,'artifact',interrupt)
        with pytest.raises(RuntimeError,match='infrastructure'):
            final.run(fast_plan,root,fixture_factory=study.ConsensusFixture,fixture_keys=keys)
    before=Ledger(root,manifest['plan_id'],final_execution.config(manifest)).inspect()['responses']
    assert before
    value=final.run(fast_plan,root,resume=True,fixture_factory=study.ConsensusFixture,fixture_keys=keys)
    after=Ledger(root,manifest['plan_id'],final_execution.config(manifest)).inspect()
    assert value['simulated_dispatches']==480 and len(after['attempts'])==len(after['responses'])==480
    assert all(after['responses'][slot]==row for slot,row in before.items())


def test_budget_reservations_remain_atomic_under_sixteen_contenders(manifest,tmp_path):
    m=deepcopy(manifest);r=request();bound=sum(len(v.encode()) for msg in r.messages for v in msg.values())+1024
    p=m['generation']['pricing'];reservation=bound*p['input_nano_usd_per_token']+2048*p['output_nano_usd_per_token']
    m['budget_nano_usd']=reservation*5
    c=final_execution.Coordinator(tmp_path,m,simulated=True)
    lock=threading.Lock();entered=[0];five=threading.Event();release=threading.Event()
    class Backend(study.ConsensusFixture):
        def generate_request(self,r):
            with lock:
                entered[0]+=1
                if entered[0]==5:five.set()
            assert release.wait(10)
            return super().generate_request(r)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures=[pool.submit(c.call,key+'/round/0/solve/0',r,Backend,[]) for key in m['supported_keys'][:16]]
        assert five.wait(10)
        with c.lock:assert c.state['reserved_exposure_nano_usd']==m['budget_nano_usd']
        release.set();failures=0
        for future in futures:
            try:future.result()
            except RuntimeError:failures+=1
    assert failures==11 and c.state['physical_calls']==5 and c.state['reserved_exposure_nano_usd']==0
    assert c.state==Ledger.inspect(c.ledger)


def test_inflight_tokens_remain_reserved_past_sixty_seconds(manifest,tmp_path,monkeypatch):
    m=deepcopy(manifest);r=request()
    tokens=sum(len(v.encode()) for msg in r.messages for v in msg.values())+1024+2048
    m['scheduling']['reserved_tokens_per_minute']=tokens
    now=[1000.];waiting=threading.Event();wake=threading.Event()
    def sleep(seconds):waiting.set();assert wake.wait(10);now[0]+=max(seconds,.000001)
    monkeypatch.setattr(final_execution,'time',SimpleNamespace(time=lambda:now[0],sleep=sleep))
    c=final_execution.Coordinator(tmp_path,m)
    entered=threading.Event();release=threading.Event();second_called=[]
    class Slow(study.ConsensusFixture):
        def generate_request(self,r):entered.set();assert release.wait(10);return super().generate_request(r)
    def second_factory():second_called.append(True);return study.ConsensusFixture()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first=pool.submit(c.call,m['supported_keys'][0]+'/round/0/solve/0',r,Slow,[])
        assert entered.wait(10);now[0]=1061.
        second=pool.submit(c.call,m['supported_keys'][1]+'/round/0/solve/0',r,second_factory,[])
        assert waiting.wait(10)
        assert not second_called and sum(c.older_inflight.values())==tokens and c.state['physical_calls']==1
        release.set();first.result();wake.set();second.result()
    assert c.state['physical_calls']==2 and c.state==Ledger.inspect(c.ledger)


def test_actual_shared_rolling_limits_with_virtual_clock(manifest,tmp_path,monkeypatch):
    now=[1000.]
    def sleep(seconds):now[0]+=max(seconds,.000001)
    monkeypatch.setattr(final_execution,'time',SimpleNamespace(time=lambda:now[0],sleep=sleep))
    c=final_execution.Coordinator(tmp_path,manifest)
    for key in manifest['supported_keys'][:70]:c.call(key+'/round/0/solve/0',request(),study.ConsensusFixture,[])
    starts=[e for e in c.ledger.events if e['event']=='dispatched']
    assert starts[-1]['time']-starts[0]['time']>=60
    for e in starts:
        window=[x for x in starts if e['time']-60<x['time']<=e['time']]
        assert len(window)<=500
        assert sum(c.state['attempts'][x['attempt']]['start']['input_bound']+2048 for x in window)<=200000
    assert all(b['time']-a['time']>=.12-.000001 for a,b in zip(starts,starts[1:]))
    assert c.state==Ledger.inspect(c.ledger)


def test_one_failure_drains_fifteen_other_responses(manifest,tmp_path,monkeypatch):
    c=final_execution.Coordinator(tmp_path,manifest,simulated=True)
    barrier=threading.Barrier(16);halted=threading.Event();lock=threading.Lock();count=[0]
    stop=c.stop
    def signal(reason):stop(reason);halted.set()
    monkeypatch.setattr(c,'stop',signal)
    class Backend(study.ConsensusFixture):
        def generate_request(self,r):
            with lock:n=count[0];count[0]+=1
            result=super().generate_request(r);barrier.wait(10)
            if n==0:self.last_response=dict(usage=result.usage);raise RuntimeError('Known usage failure')
            assert halted.wait(10)
            return result
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures=[pool.submit(c.call,k+'/round/0/solve/0',request(),Backend,[]) for k in manifest['supported_keys'][:16]]
        failures=0
        for f in futures:
            try:f.result()
            except RuntimeError:failures+=1
    assert failures==1 and c.state['physical_calls']==16 and len(c.state['responses'])==15
    assert c.state['unknown_usage_attempts']==0 and c.state['reserved_exposure_nano_usd']==0
    assert c.state==Ledger.inspect(c.ledger)


def test_unknown_usage_at_sixteen_workers_blocks_resume(fast_plan,manifest,tmp_path):
    barrier=threading.Barrier(16)
    class Unknown(study.ConsensusFixture):
        def generate_request(self,r):barrier.wait(10);return replace(super().generate_request(r),usage=None)
    root=tmp_path/'fixture';keys=manifest['supported_keys'][:16]
    with pytest.raises(RuntimeError,match='infrastructure'):
        final.run(fast_plan,root,fixture_factory=Unknown,fixture_keys=keys)
    value=final.report(root)
    assert value['simulated_dispatches']==16 and value['unknown_usage_attempts']==16
    assert value['held_reservation_nano_usd']>0 and value['timing']['unclosed_sessions']==0
    before=digest(root/'calls.jsonl')
    def forbidden():pytest.fail('Unknown response was regenerated')
    with pytest.raises(RuntimeError,match='Unresolved'):
        final.run(fast_plan,root,resume=True,fixture_factory=forbidden,fixture_keys=keys)
    assert digest(root/'calls.jsonl')==before


@pytest.mark.parametrize('corruption',['missing','empty'])
def test_missing_or_emptied_journal_is_not_recreated_on_resume(fast_plan,manifest,tmp_path,corruption):
    root=tmp_path/'fixture';keys=manifest['supported_keys'][:1]
    final.run(fast_plan,root,fixture_factory=study.ConsensusFixture,fixture_keys=keys)
    journal=root/'calls.jsonl'
    if corruption=='missing':journal.unlink()
    else:journal.write_bytes(b'')
    def forbidden():pytest.fail('Corrupted journal reached provider')
    with pytest.raises(ValueError,match='journal is missing|call evidence'):
        final.run(fast_plan,root,resume=True,fixture_factory=forbidden,fixture_keys=keys)
    assert not journal.exists() if corruption=='missing' else journal.read_bytes()==b''


def test_new_profile_has_cost_evidence_but_no_measured_runtime(fast_plan):
    from src.methods.dysco.final_reporting import forecast
    value=forecast(fast_plan)
    assert value['estimated_token_cost_usd']==pytest.approx(10.0567809)
    assert value['expected_elapsed_hours_at_observed_throughput'] is None
    assert value['runtime_measurement_required'] and value['historical_reference_scheduling']['workers']==4
