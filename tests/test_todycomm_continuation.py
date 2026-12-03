"""New pacing and explicit unknown-charge recovery; no credentials or network."""
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import socket
import time

import pytest

from src import method_execution
from src.method_execution import Ledger
from src.method_protocol import MethodCompletion
from src.methods.todycomm import continuation as c
from src.methods.todycomm.contracts import request
from src.methods.todycomm.pacing import load_policy, RollingBudget
from src.methods.todycomm.schemas import fingerprint


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail('Offline continuation check attempted network access')
    monkeypatch.setattr(socket.socket, 'connect', reject)
    monkeypatch.setattr(socket, 'create_connection', reject)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)


class Backend:
    simulated = False
    last_response = None
    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail
    def generate_request(self, req):
        self.calls += 1
        if self.fail:
            raise RuntimeError('transport interrupted before usage is available')
        return MethodCompletion('#### 6', dict(input_tokens=20, output_tokens=3,
            total_tokens=23, cached_input_tokens=0), 'gpt-4o-mini-2024-07-18',
            'fixture-request', 'stop', False, None, .01)


def stopped(tmp_path, monkeypatch):
    clock = [time.time()]
    slept = []
    monkeypatch.setattr(method_execution.time, 'time', lambda: clock[0])
    def sleep(delay):
        slept.append(delay)
        clock[0] += delay
    monkeypatch.setattr(method_execution.time, 'sleep', sleep)
    root = tmp_path/'run'
    cfg = dict(model='gpt-4o-mini-2024-07-18', max_output_tokens=2048,
        minimum_request_interval_seconds=5., context_token_limit=128000,
        budget_nano_usd=100000000, pricing=dict(input_nano_usd_per_token=150,
        cached_input_nano_usd_per_token=75, output_nano_usd_per_token=600))
    ledger = Ledger(root, 'origin', cfg)
    req = request('Public question only')
    ledger.call('committed', req, Backend())
    with pytest.raises(RuntimeError, match='failed'):
        ledger.call('failed', req, Backend(fail=True))
    state = ledger.inspect()
    failure = c._validate_failure(state)
    epoch = dict(schema_version=1, kind='todycomm_training_execution_continuation_v1',
        simulated=False, origin_root=str(root.resolve()), origin_plan_id='origin',
        budget_nano_usd=cfg['budget_nano_usd'], max_calls=6,
        failure=failure, scheduling=load_policy())
    epoch['plan_id'] = fingerprint(epoch)
    now = datetime.now(timezone.utc)
    receipt = dict(schema_version=1, plan_id=epoch['plan_id'], origin_root=epoch['origin_root'],
        budget_nano_usd=epoch['budget_nano_usd'], max_calls=epoch['max_calls'], failure=failure,
        retain_unknown_reservation=True, replace_exact_failed_slot=True, funding_confirmed=True,
        issued_at=(now-timedelta(seconds=1)).isoformat(), expires_at=(now+timedelta(days=1)).isoformat())
    receipt['sha256'] = fingerprint(receipt)
    origin = dict(plan_id='origin', budget_nano_usd=cfg['budget_nano_usd'], max_calls=5, source_files={})
    execution = dict(config=cfg)
    return root, origin, execution, epoch, receipt, req, slept


def test_shared_policy_stays_below_both_limits_with_seven_instances():
    p = load_policy()
    assert p['requests_per_minute'] == 500
    assert p['reserved_tokens_per_minute'] == 200000
    assert p['minimum_start_gap_seconds'] == .12
    assert 7*p['requests_per_minute'] == 3500 < 5000
    assert 7*p['reserved_tokens_per_minute'] == 1400000 < 2000000


def test_rolling_budget_counts_all_workers_including_failed_or_inflight_reservations():
    clock = [100.]
    slept = []
    def sleep(delay):
        slept.append(delay)
        clock[0] += delay
    budget = RollingBudget(load_policy(), 'epoch', clock=lambda:clock[0], sleep=sleep)
    events = []
    for index in range(200):
        budget.wait(events, 2500)
        attempt = str(index)
        events.extend([dict(event='reserved', attempt=attempt, input_bound=452),
                       dict(event='dispatched', attempt=attempt, time=clock[0], reserved_rate_tokens=2500)])
        window = [e for e in events if e['event']=='dispatched' and e['time']>clock[0]-60]
        assert len(window) <= 500
        assert sum(e['reserved_rate_tokens'] for e in window) <= 200000
    assert clock[0] >= 220
    assert any(delay>30 for delay in slept)


def test_legacy_dispatches_count_against_new_token_window():
    clock = [1.]
    events = [dict(event='reserved', attempt='old', input_bound=197952),
              dict(event='dispatched', attempt='old', time=0.)]
    p = RollingBudget(load_policy(), 'epoch', clock=lambda:clock[0], sleep=lambda delay:clock.__setitem__(0,clock[0]+delay))
    p.wait(events, 1000)
    assert clock[0] >= 60
    with pytest.raises(RuntimeError, match='exceeds'):
        p.wait([], 200001)
    clock[0] = -1
    with pytest.raises(RuntimeError, match='Clock'):
        p.wait(events, 1000)


def test_request_window_limits_low_token_calls_independently():
    clock=[0.]
    config=dict(load_policy(),requests_per_minute=3)
    budget=RollingBudget(config,'epoch',clock=lambda:clock[0],sleep=lambda d:clock.__setitem__(0,clock[0]+d))
    events=[]
    for i in range(8):
        budget.wait(events,10)
        events.extend([dict(event='reserved',attempt=str(i),input_bound=1),
                       dict(event='dispatched',attempt=str(i),time=clock[0],reserved_rate_tokens=10)])
        assert sum(e['event']=='dispatched' and e['time']>clock[0]-60 for e in events)<=3
    assert clock[0]>=120


def test_failure_diagnostics_omit_sensitive_exception_text(tmp_path):
    class Limited(RuntimeError):
        status_code=429
    class Failed(Backend):
        def generate_request(self,req):
            raise Limited('fake-sensitive-message')
    config=dict(model='gpt-4o-mini-2024-07-18',max_output_tokens=2048,
        minimum_request_interval_seconds=0,context_token_limit=128000,budget_nano_usd=100000000,
        pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))
    ledger=Ledger(tmp_path,'fixture',config)
    with pytest.raises(RuntimeError,match='failed'):
        ledger.call('slot',request('public'),Failed())
    assert ledger.events[-1]['error_type']=='Limited'
    assert ledger.events[-1]['http_status']==429
    assert 'fake-sensitive-message' not in (tmp_path/'calls.jsonl').read_text()


def test_explicit_replacement_retains_prefix_response_and_unknown_charge(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, slept = stopped(tmp_path, monkeypatch)
    prefix = (root/'calls.jsonl').read_bytes()
    before = Ledger(root, 'origin', execution['config']).inspect()
    assert slept == [5.]
    continued = c.ContinuationLedger(root, origin, execution, epoch, receipt)
    c.safe(continued.inspect(), epoch)
    forbidden = Backend(fail=True)
    continued.call('committed', req, forbidden)
    assert forbidden.calls == 0
    replacement = Backend()
    continued.call('failed', req, replacement)
    continued.call('failed', req, forbidden)
    assert replacement.calls == 1 and forbidden.calls == 0
    assert (root/'calls.jsonl').read_bytes().startswith(prefix)
    after = continued.inspect()
    assert after['physical_calls'] == 3 and len(after['responses']) == 2
    assert after['unknown_usage_attempts'] == 1 and after['blocking_unknown_usage_attempts'] == 0
    assert after['reserved_exposure_nano_usd'] == before['reserved_exposure_nano_usd']
    assert after['known_cost_nano_usd'] == 2*before['known_cost_nano_usd']
    c.safe(after, epoch)
    assert 0 < slept[-1] < 1
    starts = [e for e in continued.events if e['event']=='dispatched']
    assert starts[-1]['execution_epoch'] == epoch['plan_id']
    assert starts[-1]['reserved_rate_tokens'] > 2048
    # The original/default ledger still identifies the unknown usage as blocking.
    assert Ledger(root, 'origin', execution['config']).inspect()['blocking_unknown_usage_attempts'] == 1


def test_replacement_requires_exact_request_and_explicit_disposition(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    prefix = (root/'calls.jsonl').read_bytes()
    invalid = dict(receipt, replace_exact_failed_slot=False)
    invalid['sha256'] = fingerprint({k:v for k,v in invalid.items() if k!='sha256'})
    with pytest.raises(ValueError, match='receipt'):
        c.ContinuationLedger(root, origin, execution, epoch, invalid)
    continued = c.ContinuationLedger(root, origin, execution, epoch, receipt)
    with pytest.raises(ValueError, match='differs'):
        continued.call('failed', request('Changed question'), Backend())
    assert (root/'calls.jsonl').read_bytes() == prefix


def test_new_ambiguity_is_not_covered_by_old_recovery_receipt(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    continued = c.ContinuationLedger(root, origin, execution, epoch, receipt)
    with pytest.raises(RuntimeError, match='failed'):
        continued.call('failed', req, Backend(fail=True))
    with pytest.raises(ValueError, match='blocks'):
        c.safe(continued.inspect(), epoch)
    prefix = (root/'calls.jsonl').read_bytes()
    backend = Backend()
    with pytest.raises(RuntimeError, match='Unknown usage'):
        continued.call('new', req, backend)
    assert backend.calls == 0 and (root/'calls.jsonl').read_bytes() == prefix


def test_receipt_expiry_preserves_readonly_accounting_but_prevents_dispatch(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    monkeypatch.setattr(c.live, 'now', lambda: datetime.now(timezone.utc)+timedelta(days=2))
    continued = c.ContinuationLedger(root, origin, execution, epoch, receipt)
    assert continued.inspect()['unknown_usage_attempts'] == 1
    with pytest.raises(ValueError, match='expired'):
        continued.call('failed', req, Backend())


def test_unknown_reservation_still_counts_against_hard_budget(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    state = Ledger(root, 'origin', execution['config']).inspect()
    cap = state['known_cost_nano_usd']+state['reserved_exposure_nano_usd']
    execution['config']['budget_nano_usd'] = cap
    epoch['budget_nano_usd'] = cap
    epoch['plan_id'] = fingerprint({k:v for k,v in epoch.items() if k!='plan_id'})
    receipt.update(plan_id=epoch['plan_id'], budget_nano_usd=cap)
    receipt['sha256'] = fingerprint({k:v for k,v in receipt.items() if k!='sha256'})
    continued = c.ContinuationLedger(root, origin, execution, epoch, receipt)
    backend = Backend()
    with pytest.raises(RuntimeError, match='budget exhausted'):
        continued.call('failed', req, backend)
    assert backend.calls == 0


def test_run_rejects_missing_approval_before_loading_encoder_or_provider(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    monkeypatch.setattr(c, 'check', lambda _:epoch)
    monkeypatch.setattr(c, 'check_regression', lambda *_:pytest.fail('Encoder loaded before approval'))
    path = tmp_path/'invalid.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='receipt'):
        c.run('unused', path)


def test_continuation_check_rejects_modified_paid_bytes(tmp_path, monkeypatch):
    root, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    authorization = tmp_path/'original_authorization.json'
    authorization.write_text('{}')
    preserved = root/'checkpoint.bin'
    preserved.write_bytes(b'original paid optimizer')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    epoch.update(source_files={'fixture':'source'}, versions={},
        origin_source_root=str(tmp_path),
        origin_authorization=str(authorization), origin_authorization_sha256=sha(authorization),
        original_journal_bytes=(root/'calls.jsonl').stat().st_size,
        original_journal_sha256=sha(root/'calls.jsonl'),
        preserved_files={'calls.jsonl':sha(root/'calls.jsonl'), 'checkpoint.bin':sha(preserved)})
    epoch['plan_id'] = fingerprint({k:v for k,v in epoch.items() if k!='plan_id'})
    plan = tmp_path/'plan'
    plan.mkdir()
    (plan/'manifest.json').write_text(json.dumps(epoch))
    monkeypatch.setattr(c, '_origin', lambda _: (origin, execution))
    monkeypatch.setattr(c, 'sources', lambda:epoch['source_files'])
    monkeypatch.setattr(c.live, 'versions', lambda:{})
    assert c.check(plan, assets=False)['plan_id'] == epoch['plan_id']
    preserved.write_bytes(b'edited optimizer')
    with pytest.raises(ValueError, match='paid evidence changed'):
        c.check(plan, assets=False)
    preserved.write_bytes(b'original paid optimizer')
    raw = (root/'calls.jsonl').read_bytes()
    (root/'calls.jsonl').write_bytes(raw.replace(b'Public question', b'Altered question'))
    with pytest.raises(ValueError, match='paid evidence changed'):
        c.check(plan, assets=False)


def test_episode_hidden_state_and_outputs_match_uninterrupted_execution(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from src.method_execution import writer
    from src.methods.todycomm.policy import PotentialNetwork, RecurrentPolicy
    from src.methods.todycomm.recovery import Caller, run_episode
    from src.methods.todycomm.schemas import Task, Settings
    _, origin, execution, epoch, receipt, req, _ = stopped(tmp_path, monkeypatch)
    cfg = execution['config']
    class Encoder:
        dimension, identity = 2, 'explicit-unit-test-encoder'
        def encode(self, texts):
            return np.asarray([[1.,0.] for _ in texts], dtype=np.float32)
    class FailSecond(Backend):
        def generate_request(self, req):
            if self.calls == 1:
                self.calls += 1
                raise RuntimeError('lost second response')
            return super().generate_request(req)
    with torch.random.fork_rng():
        torch.manual_seed(888)
        policy = RecurrentPolicy(PotentialNetwork(17,4), identity='explicit-unit-test-policy')
    encoder = Encoder()
    task = Task('fixture-question','gsm8k','What is 2 + 4?','numeric')
    settings = Settings(agents=2,rounds=2)
    kwargs = dict(settings=settings,training=dict(seed=888,epsilon=.1))
    root = tmp_path/'interrupted'
    with writer(root):
        caller = Caller(root,'origin',cfg,max_calls=20,simulated=False)
        failed = FailSecond()
        with pytest.raises(RuntimeError,match='failed'):
            run_episode(task,failed,policy,encoder,caller,**kwargs)
        state = caller.ledger.inspect()
    prefix = (root/'calls.jsonl').read_bytes()
    snapshots = {str(p.relative_to(root)):p.read_bytes() for p in (root/'episodes').rglob('*.json')}
    first_slot, first_response = next(iter(state['responses'].items()))
    epoch.update(origin_root=str(root.resolve()), max_calls=21, failure=c._validate_failure(state))
    epoch['plan_id'] = fingerprint({k:v for k,v in epoch.items() if k!='plan_id'})
    receipt.update(plan_id=epoch['plan_id'],origin_root=epoch['origin_root'],max_calls=21,failure=epoch['failure'])
    receipt['sha256'] = fingerprint({k:v for k,v in receipt.items() if k!='sha256'})
    with writer(root):
        caller = Caller(root,'origin',cfg,max_calls=20,simulated=False)
        caller.ledger = c.ContinuationLedger(root,origin,execution,epoch,receipt)
        caller.max_calls = 21
        replacement = Backend()
        resumed = run_episode(task,replacement,policy,encoder,caller,**kwargs)
        state = caller.ledger.inspect()
        assert state['responses'][first_slot] == first_response
        assert state['physical_calls'] == resumed['logical_calls']+1
        assert replacement.calls == resumed['logical_calls']-1
        assert state['reserved_exposure_nano_usd'] == epoch['failure']['retained_reservation_nano_usd']
        after = (root/'calls.jsonl').read_bytes()
        assert after.startswith(prefix)
        for name, raw in snapshots.items():
            assert (root/name).read_bytes() == raw
        assert run_episode(task,None,policy,encoder,caller,**kwargs) == resumed
        assert (root/'calls.jsonl').read_bytes() == after
    with writer(tmp_path/'uninterrupted'):
        caller = Caller(tmp_path/'uninterrupted','origin',cfg,max_calls=20,simulated=False)
        expected = run_episode(task,Backend(),policy,encoder,caller,**kwargs)
    assert resumed == expected


def epoch_environment(tmp_path,monkeypatch):
    root,origin,execution,old,receipt,req,_=stopped(tmp_path,monkeypatch)
    origin.update(pools_path='fixture-pools',pools_sha256='fixture-pools-sha',
        encoder_root='fixture-encoder',encoder_identity='fixture-encoder-sha',
        evaluator={'fixture':'explicit'},pricing=execution['config']['pricing'])
    original_auth=tmp_path/'original_authorization.json'
    original_auth.write_text('{}')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    old.update(origin_plan_id=origin['plan_id'],source_files={},versions={},
        origin_source_root=str(tmp_path/'original_source'),origin_authorization=str(original_auth),
        origin_authorization_sha256=sha(original_auth),
        original_journal_bytes=(root/'calls.jsonl').stat().st_size,
        original_journal_sha256=sha(root/'calls.jsonl'),
        preserved_files={'calls.jsonl':sha(root/'calls.jsonl')})
    old['plan_id']=fingerprint({k:v for k,v in old.items() if k!='plan_id'})
    receipt['plan_id']=old['plan_id']
    receipt['sha256']=fingerprint({k:v for k,v in receipt.items() if k!='sha256'})
    plan1=tmp_path/'epoch1/plan';plan1.mkdir(parents=True)
    (plan1/'manifest.json').write_text(json.dumps(old))
    auth1=tmp_path/'epoch1/authorization.json';auth1.write_text(json.dumps(receipt))
    c.register(root,plan1,auth1,old)
    monkeypatch.setattr(c,'_origin',lambda _: (origin,execution))
    monkeypatch.setattr(c,'sources',lambda:{})
    monkeypatch.setattr(c.live,'versions',lambda:{})
    monkeypatch.setattr(c.live,'_pricing',lambda value:value)
    monkeypatch.setattr(c.all_six,'validate_receipt',lambda *a:None)
    monkeypatch.setattr(c.pools_v2,'check',lambda *a,**k:{'sha256':origin['pools_sha256']})
    monkeypatch.setattr(c,'preflight',lambda *_:{})
    monkeypatch.setattr(c,'verify_artifacts',lambda *_:origin['encoder_identity'])
    return root,origin,execution,old,receipt,req,original_auth


def test_second_epoch_retains_both_unknowns_and_original_registry(tmp_path,monkeypatch):
    root,origin,execution,old,receipt,req,original_auth=epoch_environment(tmp_path,monkeypatch)
    first_registry=(root/'continuation.json').read_bytes()
    ledger=c.ContinuationLedger(root,origin,execution,old,receipt)
    ledger.call('failed',req,Backend())
    with pytest.raises(RuntimeError,match='failed'):
        ledger.call('second',req,Backend(fail=True))
    prefix=(root/'calls.jsonl').read_bytes()
    plan2=tmp_path/'epoch2/plan'
    value=c.prepare(plan2,root,origin_source_root=tmp_path/'original_source',origin_authorization=original_auth)
    assert value['epoch_index']==2 and len(c.dispositions(value))==2
    assert value['max_calls']==origin['max_calls']+2
    auth2=tmp_path/'epoch2/authorization.json'
    approval=c.authorize(plan2,auth2,expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),
        confirm_funding=True,confirm_ambiguous_replacement=True)
    assert len(approval['failure_dispositions'])==2
    c.register(root,plan2,auth2,value)
    assert (root/'continuation.json').read_bytes()==first_registry
    assert (root/'execution_epochs/epoch_000002.json').exists()
    _,resumed=c.context(root,assets=False)
    c.safe(resumed.inspect(),value)
    forbidden=Backend(fail=True)
    resumed.call('committed',req,forbidden)
    resumed.call('failed',req,forbidden)
    assert forbidden.calls==0
    resumed.call('second',req,Backend())
    assert (root/'calls.jsonl').read_bytes().startswith(prefix)
    state=resumed.inspect()
    c.safe(state,value)
    assert state['unknown_usage_attempts']==2 and state['blocking_unknown_usage_attempts']==0
    assert state['reserved_exposure_nano_usd']==sum(f['retained_reservation_nano_usd'] for f in c.dispositions(value))
    assert state==dict(Ledger.inspect(resumed),blocking_unknown_usage_attempts=0)
    assert c.context(root,assets=False)[0]['plan_id']==value['plan_id']
    auth1=tmp_path/'epoch1/authorization.json'
    auth1.write_text(auth1.read_text().replace('"retain_unknown_reservation": true','"retain_unknown_reservation": false'))
    with pytest.raises(ValueError,match='Historical execution epoch'):
        c.context(root,assets=False)


def test_epoch_receipt_cannot_drop_previous_unknown_charge(tmp_path,monkeypatch):
    root,origin,execution,old,receipt,req,original_auth=epoch_environment(tmp_path,monkeypatch)
    ledger=c.ContinuationLedger(root,origin,execution,old,receipt)
    ledger.call('failed',req,Backend())
    with pytest.raises(RuntimeError):ledger.call('next',req,Backend(fail=True))
    plan=tmp_path/'epoch2/plan'
    value=c.prepare(plan,root,origin_source_root=tmp_path/'original_source',origin_authorization=original_auth)
    auth=c.authorize(plan,tmp_path/'epoch2/authorization.json',
        expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),
        confirm_funding=True,confirm_ambiguous_replacement=True)
    auth['failure_dispositions']=auth['failure_dispositions'][1:]
    auth['sha256']=fingerprint({k:v for k,v in auth.items() if k!='sha256'})
    with pytest.raises(ValueError,match='omitted or changed'):
        c.ContinuationLedger(root,origin,execution,value,auth)


def test_stop_during_rate_wait_creates_no_new_reservation(tmp_path,monkeypatch):
    root,origin,execution,value,receipt,req,_=stopped(tmp_path,monkeypatch)
    value.update(schema_version=2,stop_file=str(tmp_path/'stop'),
        failure_dispositions=[value['failure']],scheduling=dict(value['scheduling'],reserved_tokens_per_minute=5000))
    value['plan_id']=fingerprint({k:v for k,v in value.items() if k!='plan_id'})
    receipt.update(schema_version=2,plan_id=value['plan_id'],failure_dispositions=c.dispositions(value))
    receipt['sha256']=fingerprint({k:v for k,v in receipt.items() if k!='sha256'})
    ledger=c.ContinuationLedger(root,origin,execution,value,receipt)
    raw=(root/'calls.jsonl').read_bytes()
    def stop_while_waiting(_):
        Path(value['stop_file']).touch()
        c.check_stop(value)
    ledger.pacing.sleep=stop_while_waiting
    with pytest.raises(c.StopRequested):ledger.call('failed',req,Backend())
    assert (root/'calls.jsonl').read_bytes()==raw
    assert ledger.inspect()['unknown_usage_attempts']==1


def test_receipt_expiring_during_rate_wait_prevents_dispatch(tmp_path,monkeypatch):
    root,origin,execution,value,receipt,req,_=stopped(tmp_path,monkeypatch)
    value.update(schema_version=2,stop_file=str(tmp_path/'stop'),failure_dispositions=[value['failure']],
        scheduling=dict(value['scheduling'],reserved_tokens_per_minute=5000))
    value['plan_id']=fingerprint({k:v for k,v in value.items() if k!='plan_id'})
    receipt.update(schema_version=2,plan_id=value['plan_id'],failure_dispositions=c.dispositions(value))
    receipt['sha256']=fingerprint({k:v for k,v in receipt.items() if k!='sha256'})
    ledger=c.ContinuationLedger(root,origin,execution,value,receipt)
    raw=(root/'calls.jsonl').read_bytes()
    def expire_while_waiting(_):
        monkeypatch.setattr(c.live,'now',lambda:datetime.now(timezone.utc)+timedelta(days=2))
        ledger.pacing._guard()
    ledger.pacing.sleep=expire_while_waiting
    backend=Backend()
    with pytest.raises(ValueError,match='expired'):ledger.call('failed',req,backend)
    assert backend.calls==0 and (root/'calls.jsonl').read_bytes()==raw


def test_stop_signal_sets_marker_and_restores_handlers(tmp_path,monkeypatch):
    handlers={c.signal.SIGINT:'old-int',c.signal.SIGTERM:'old-term'}
    def install(number,handler):
        previous=handlers[number]
        handlers[number]=handler
        return previous
    monkeypatch.setattr(c.signal,'signal',install)
    value={'stop_file':str(tmp_path/'stop')}
    with c._stop_signals(value):
        handlers[c.signal.SIGTERM](c.signal.SIGTERM,None)
        assert Path(value['stop_file']).exists()
    assert handlers=={c.signal.SIGINT:'old-int',c.signal.SIGTERM:'old-term'}


def test_existing_stop_marker_precedes_encoder_and_provider_construction(tmp_path,monkeypatch):
    root,origin,execution,value,receipt,req,_=stopped(tmp_path,monkeypatch)
    value.update(schema_version=2,stop_file=str(tmp_path/'stop'),failure_dispositions=[value['failure']])
    value['plan_id']=fingerprint({k:v for k,v in value.items() if k!='plan_id'})
    receipt.update(schema_version=2,plan_id=value['plan_id'],failure_dispositions=c.dispositions(value))
    receipt['sha256']=fingerprint({k:v for k,v in receipt.items() if k!='sha256'})
    Path(value['stop_file']).touch()
    auth=tmp_path/'authorization.json';auth.write_text(json.dumps(receipt))
    monkeypatch.setattr(c,'check',lambda _:value)
    monkeypatch.setattr(c,'_origin',lambda *_:pytest.fail('Stopped execution loaded further assets'))
    with pytest.raises(c.StopRequested):c.run('unused',auth)
