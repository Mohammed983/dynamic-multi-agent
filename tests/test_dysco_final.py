"""Offline final membership, public-only execution, concurrency and recovery."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import threading

import pytest
import yaml

from src import final_cohort
from src.arithmetic_data import ROOT, digest, object_hash
from src.method_execution import Ledger
from src.method_protocol import MethodRequest
from src.methods.dysco import final, final_plan, final_execution, study
from src.methods.dysco.execution import artifact
from src.paired_execution import publish, read_json


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    output = tmp_path_factory.mktemp('dysco-final')/'plan'
    final.prepare(ROOT/'configs/dysco_final.yaml',output)
    return output


@pytest.fixture
def selected(prepared):
    m,items,_ = final.check(prepared)
    return m,[next(i['key'] for i in items if i['benchmark']==name) for name in (*final.SUPPORTED,'humaneval')]


def request():
    return MethodRequest((dict(role='user',content='Public synthetic prompt.'),),0)


def test_exact_shared_membership_and_support(prepared):
    m,items,refs = final.check(prepared)
    assert len(items)==len(refs)==2286 and m['supported_count']==2206 and m['unsupported_count']==80
    assert m['maximum_calls']==172068 and m['minimum_complete_calls']==66180
    assert m['budget_nano_usd']==30_000_000_000
    assert all(i['split']=='test' and 'reference' not in i for i in items)
    mm = yaml.safe_load((ROOT/'configs/mmlu_test_153.yaml').read_text())
    he = yaml.safe_load((ROOT/'configs/humaneval_sources_v2.yaml').read_text())
    assert [i['item_id'] for i in items if i['benchmark']=='mmlu']==mm['question_ids']
    assert [i['item_id'] for i in items if i['benchmark']=='humaneval']==he['split_membership']['test']
    assert final_cohort.check(prepared/'cohort')[0]['historical_development_overlap']==[]
    other = ROOT/'results/dytopo_final_test_v1/plan/cohort'
    if other.exists():
        cohort,_,_ = final_cohort.check(other)
        assert cohort['cohort_id']==m['cohort_id']


def test_all_public_initial_prompts_and_unsupported_no_dispatch(prepared,monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    monkeypatch.setattr(final,'Backend',lambda **_:pytest.fail('Offline preflight initialized provider'))
    value = final.local_preflight(prepared)
    assert value['questions_checked']==2286 and value['supported_initial_prompts_checked']==2206
    assert value['unsupported_no_generation_checked']==80 and value['provider_calls_made']==0
    assert value['maximum_initial_input_bound']+2048<=128000


def test_final_authorization_precedes_artifacts_and_provider(prepared,tmp_path,monkeypatch):
    monkeypatch.setattr(final,'_backend',lambda _:pytest.fail('Unapproved provider'))
    with pytest.raises(ValueError,match='authorization'):
        final.run(prepared,tmp_path/'live')
    assert not (tmp_path/'live').exists()
    with pytest.raises(ValueError,match='funding'):
        final.authorize(prepared,tmp_path/'final_approval.json')
    with pytest.raises(ValueError,match='offline fixtures'):
        final.run(prepared,tmp_path/'live',fixture_keys=['foreign'])


@pytest.mark.parametrize('bad_field,bad_value',[('stage','smoke'),('study','development'),('budget_nano_usd',4_000_000_000),('plan_id','other')])
def test_development_or_mismatched_receipts_rejected(prepared,tmp_path,monkeypatch,bad_field,bad_value):
    path = tmp_path/'final_approval.json'
    receipt = final.authorize(prepared,path,funding_confirmed=True)
    bad = tmp_path/'bad_approval.json'
    publish(bad,{**receipt,bad_field:bad_value})
    monkeypatch.setattr(final,'_backend',lambda _:pytest.fail('Mismatched receipt constructed provider'))
    with pytest.raises(ValueError,match='receipt mismatch'):
        final.run(prepared,tmp_path/'live',authorization_file=bad)
    assert not (tmp_path/'live').exists()


def test_expired_receipt_is_rejected(prepared,tmp_path):
    path = tmp_path/'final_approval.json'
    row = final.authorize(prepared,path,funding_confirmed=True)
    publish(tmp_path/'expired_approval.json',{**row,'created_at':'2020-01-01T00:00:00+00:00','expires_at':'2020-01-01T01:00:00+00:00'})
    with pytest.raises(ValueError,match='Expired'):
        final.run(prepared,tmp_path/'live',authorization_file=tmp_path/'expired_approval.json')


def test_fixture_scoring_and_keyless_completed_resume(prepared,selected,tmp_path,monkeypatch):
    m,keys = selected
    root = tmp_path/'fixture'
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    value = final.run(prepared,root,fixture_factory=study.ConsensusFixture,fixture_keys=keys)
    assert value['simulated_dispatches']==150 and value['physical_api_calls']==0
    assert sum(r['scored'] for r in value['benchmarks'].values())==5
    assert value['benchmarks']['humaneval']['statuses']=={'unsupported_method':1}
    assert value['benchmarks']['humaneval']['accuracy'] is None
    assert value['accounting_reconciled'] and not value['complete'] and not value['final_test_acceptance']
    before = digest(root/'calls.jsonl')
    monkeypatch.setattr(final,'_backend',lambda _:pytest.fail('Completed resume constructed provider'))
    proof = final.verify_resume(root,fixture=True)
    assert proof['journal_sha256']==before==digest(root/'calls.jsonl')
    assert final.score(root)['no_new_generation_resume']
    with pytest.raises(ValueError,match='binding mismatch'):
        final.run(prepared,root,resume=True)
    ledger = final_execution.CachedLedger(root,m['plan_id'],final_execution.config(m))
    assert ledger.inspect()==Ledger.inspect(ledger)


def test_invalid_protocol_continues_and_is_not_repaired(prepared,selected,tmp_path):
    m,keys = selected
    counter,lock = [0],threading.Lock()
    class InvalidOnce(study.ConsensusFixture):
        def generate_request(self,r):
            with lock:
                counter[0]+=1
                first = counter[0]==1
            result = super().generate_request(r)
            return replace(result,text='malformed protocol') if first else result
    root = tmp_path/'fixture'
    value = final.run(prepared,root,fixture_factory=InvalidOnce,fixture_keys=keys)
    assert value['simulated_dispatches']==121
    statuses = sum((Counter(r['statuses']) for r in value['benchmarks'].values()),Counter())
    assert statuses==dict(completed=4,invalid=1,unsupported_method=1)
    for key in keys:
        result = artifact(root,'results',key,m['plan_id'])
        if result['status']=='invalid':
            assert result['prediction'] is None and artifact(root,'scores',key,m['plan_id'])['correct'] is False
    before = digest(root/'calls.jsonl')
    def forbidden():pytest.fail('Invalid answer was regenerated')
    final.run(prepared,root,resume=True,fixture_factory=forbidden,fixture_keys=keys)
    assert digest(root/'calls.jsonl')==before and counter[0]==121


def test_unknown_usage_halts_and_cannot_resume(prepared,selected,tmp_path):
    _,keys = selected
    class Unknown(study.ConsensusFixture):
        def generate_request(self,r):return replace(super().generate_request(r),usage=None)
    root = tmp_path/'fixture'
    with pytest.raises(RuntimeError,match='infrastructure'):
        final.run(prepared,root,fixture_factory=Unknown,fixture_keys=keys)
    value = final.report(root)
    assert 1<=value['simulated_dispatches']<=4
    assert value['held_reservation_nano_usd']>0 and value['unknown_usage_attempts']>0
    assert not value['accounting_reconciled'] and value['timing']['unclosed_sessions']==0
    before = digest(root/'calls.jsonl')
    def forbidden():pytest.fail('Unknown usage resumed provider')
    with pytest.raises(RuntimeError,match='Unresolved'):
        final.run(prepared,root,resume=True,fixture_factory=forbidden,fixture_keys=keys)
    assert digest(root/'calls.jsonl')==before


def test_committed_mid_question_resume_does_not_repeat_calls(prepared,selected,tmp_path,monkeypatch):
    m,keys = selected
    original,once = final.artifact,[False]
    def interrupt(root,namespace,key,identity,value=None):
        if namespace=='rounds' and value is not None and key[1]==0 and not once[0]:
            once[0]=True
            raise RuntimeError('Scripted interruption after committed initialization')
        return original(root,namespace,key,identity,value)
    root = tmp_path/'fixture'
    with monkeypatch.context() as patch:
        patch.setattr(final,'artifact',interrupt)
        with pytest.raises(RuntimeError,match='infrastructure'):
            final.run(prepared,root,fixture_factory=study.ConsensusFixture,fixture_keys=keys)
    before = Ledger(root,m['plan_id'],final_execution.config(m)).inspect()
    assert before['responses'] and not before['reserved_exposure_nano_usd']
    value = final.run(prepared,root,resume=True,fixture_factory=study.ConsensusFixture,fixture_keys=keys)
    assert value['simulated_dispatches']==150
    state = Ledger(root,m['plan_id'],final_execution.config(m)).inspect()
    assert len(state['attempts'])==len(state['responses'])==150
    assert all(state['responses'][slot]==event for slot,event in before['responses'].items())


def test_four_overlapping_requests_and_cached_state_parity(selected,tmp_path):
    m,keys = selected
    coordinator = final_execution.Coordinator(tmp_path,m,simulated=True)
    barrier = threading.Barrier(4)
    class Parallel(study.ConsensusFixture):
        def generate_request(self,r):
            barrier.wait(5)
            return super().generate_request(r)
    def call(key):return coordinator.call(key+'/round/0/solve/0',request(),Parallel,[])
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(call,keys[:4])))==4
    assert [e['event'] for e in coordinator.ledger.events[:8]]==['reserved','dispatched']*4
    assert coordinator.state==Ledger.inspect(coordinator.ledger)
    assert coordinator.state['physical_calls']==4 and coordinator.state['reserved_exposure_nano_usd']==0
    # JSON journals store message tuples as arrays; canonical request/state
    # identities are unchanged across the serialization boundary.
    assert object_hash(final_execution.Coordinator(tmp_path,m,simulated=True).state)==object_hash(coordinator.state)


@pytest.mark.parametrize('mutation',['unknown','model','bound','known_failure','unknown_failure'])
def test_halt_preserves_bad_responses_and_cache_matches_full_inspection(selected,tmp_path,mutation):
    m,keys = selected
    coordinator = final_execution.Coordinator(tmp_path,m,simulated=True)
    class Bad(study.ConsensusFixture):
        def generate_request(self,r):
            result = super().generate_request(r)
            if mutation.endswith('failure'):
                if mutation=='known_failure':self.last_response=dict(usage=result.usage)
                raise RuntimeError('Synthetic provider failure')
            if mutation=='unknown':return replace(result,usage=None)
            if mutation=='model':return replace(result,model='other-model')
            usage=dict(input_tokens=10,output_tokens=2049,total_tokens=2059,cached_input_tokens=0)
            return replace(result,usage=usage)
    with pytest.raises(RuntimeError):coordinator.call(keys[0]+'/round/0/solve/0',request(),Bad,[])
    assert coordinator.state==Ledger.inspect(coordinator.ledger)
    assert coordinator.halted and coordinator.state['physical_calls']==1
    with pytest.raises(RuntimeError,match='Unresolved'):
        final_execution.Coordinator(tmp_path,m,simulated=True)


def test_atomic_budget_reservation_drains_inflight(selected,tmp_path):
    m,keys = selected
    m = deepcopy(m);m['budget_nano_usd']=1_500_000
    coordinator = final_execution.Coordinator(tmp_path,m,simulated=True)
    entered,release = threading.Event(),threading.Event()
    class Slow(study.ConsensusFixture):
        def generate_request(self,r):
            entered.set();assert release.wait(5)
            return super().generate_request(r)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(coordinator.call,keys[0]+'/round/0/solve/0',request(),Slow,[])
        assert entered.wait(5)
        with pytest.raises(RuntimeError,match='ceiling'):
            coordinator.call(keys[1]+'/round/0/solve/0',request(),Slow,[])
        release.set();first.result()
    assert coordinator.state['physical_calls']==1 and coordinator.state['reserved_exposure_nano_usd']==0
    assert coordinator.state==Ledger.inspect(coordinator.ledger)


@pytest.mark.parametrize('token_limited',[False,True])
def test_rolling_rate_limits_with_fake_clock(selected,tmp_path,monkeypatch,token_limited):
    m,keys = selected
    m = deepcopy(m)
    now = [1000.]
    def sleep(seconds):now[0]+=max(seconds,.000001)
    monkeypatch.setattr(final_execution,'time',SimpleNamespace(time=lambda:now[0],sleep=sleep))
    m['scheduling']['requests_per_minute']=2 if not token_limited else 300
    if token_limited:
        bound=sum(len(v.encode()) for msg in request().messages for v in msg.values())+1024+2048
        m['scheduling']['reserved_tokens_per_minute']=2*bound-1
    coordinator = final_execution.Coordinator(tmp_path,m)
    for agent in range(3):coordinator.call(keys[0]+f'/round/0/solve/{agent}',request(),study.ConsensusFixture,[])
    times=[e['time'] for e in coordinator.ledger.events if e['event']=='dispatched']
    assert times[2]-times[0]>=60
    if token_limited:assert times[1]-times[0]>=60
    assert coordinator.state==Ledger.inspect(coordinator.ledger)


def test_changed_replay_prompt_and_foreign_task_block_before_provider(selected,tmp_path):
    m,keys = selected
    c=final_execution.Coordinator(tmp_path,m,simulated=True)
    slot=keys[0]+'/round/0/solve/0'
    c.call(slot,request(),study.ConsensusFixture,[])
    changed=MethodRequest((dict(role='user',content='changed'),),0)
    def forbidden():pytest.fail('Rejected call constructed provider')
    with pytest.raises(ValueError,match='replay prompt'):c.call(slot,changed,forbidden,[])
    with pytest.raises(ValueError,match='Invalid/unselected'):c.call(keys[-1]+'/round/0/solve/0',request(),forbidden,[])
    with pytest.raises(ValueError,match='Self-critique'):c.call(keys[0]+'/round/1/critique/0/to/0',request(),forbidden,[])
    assert c.state['physical_calls']==1


def test_corrupted_journal_and_plan_are_rejected(prepared,selected,tmp_path,monkeypatch):
    m,keys=selected
    root=tmp_path/'journal';c=final_execution.Coordinator(root,m,simulated=True)
    c.call(keys[0]+'/round/0/solve/0',request(),study.ConsensusFixture,[])
    rows=c.ledger.events;rows[0]['reservation']+=1
    (root/'calls.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in rows))
    with pytest.raises(ValueError,match='hash chain'):final_execution.Coordinator(root,m,simulated=True)
    copied=tmp_path/'copied-plan';shutil.copytree(prepared,copied)
    with (copied/'cohort/questions.jsonl').open('a') as handle:handle.write('{}\n')
    with pytest.raises(ValueError,match='cohort files'):final.check(copied)
    monkeypatch.setattr(final_plan,'source_identity',lambda:{'changed':'hash'})
    with pytest.raises(ValueError,match='Final executable'):final.check(prepared)
    assert final.check(prepared,current=False)[0]['plan_id']==m['plan_id']


def test_forecast_uses_development_usage_only(prepared):
    from src.methods.dysco.final_reporting import forecast
    value=forecast(prepared)
    assert value['supported_test_questions']==2206 and value['unsupported_humaneval_test_questions']==80
    assert value['estimated_token_cost_usd']==pytest.approx(10.0567809)
    assert value['all_three_rounds_at_observed_stage_mean_cost_usd']==pytest.approx(19.296618080357142)
    assert value['expected_elapsed_hours_at_observed_throughput']==pytest.approx(12.035645157804506)
    assert value['proposed_hard_cap_usd']==30 and not value['final_test_authorized']


def test_cached_dispatch_does_not_rescan_history(selected,tmp_path,monkeypatch):
    m,keys=selected
    coordinator=final_execution.Coordinator(tmp_path,m,simulated=True)
    inspect=Ledger.inspect
    with monkeypatch.context() as patch:
        patch.setattr(Ledger,'inspect',lambda _:pytest.fail('Dispatch rescanned the journal'))
        for key in keys[:4]:
            for agent in range(6):
                coordinator.call(key+f'/round/0/solve/{agent}',request(),study.ConsensusFixture,[])
    assert coordinator.state==inspect(coordinator.ledger)
    assert coordinator.state['physical_calls']==24


def test_provider_failure_drains_other_inflight_responses(selected,tmp_path,monkeypatch):
    m,keys=selected
    coordinator=final_execution.Coordinator(tmp_path,m,simulated=True)
    barrier,halted=threading.Barrier(4),threading.Event()
    lock,count=threading.Lock(),[0]
    stop=coordinator.stop
    def signal(reason):stop(reason);halted.set()
    monkeypatch.setattr(coordinator,'stop',signal)
    class Backend(study.ConsensusFixture):
        def generate_request(self,r):
            with lock: index=count[0];count[0]+=1
            result=super().generate_request(r)
            barrier.wait(5)
            if index==0:
                self.last_response=dict(usage=result.usage)
                raise RuntimeError('Known-cost synthetic failure')
            assert halted.wait(5)
            return result
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(coordinator.call,k+'/round/0/solve/0',request(),Backend,[]) for k in keys[:4]]
        failures=0
        for future in futures:
            try:future.result()
            except RuntimeError:failures+=1
    assert failures==1 and coordinator.state['physical_calls']==4
    assert len(coordinator.state['responses'])==3 and coordinator.state['reserved_exposure_nano_usd']==0
    assert coordinator.state['unknown_usage_attempts']==0 and coordinator.state==Ledger.inspect(coordinator.ledger)
