"""Shared quota and immutable worker boundaries; no paid inference."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from src.method_protocol import MethodRequest
from src.methods.st_evo import rate_gate, study


def request():
    return MethodRequest((dict(role='system', content='Only public text.'), dict(role='user', content='A short question.')))


def test_legacy_training_pacing_and_new_policy(tmp_path):
    from src.methods.st_evo.planning import configuration
    from src import single_agent_poc as poc
    cohort = dict(config=poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml'))
    value = rate_gate.policy(tmp_path/'quota.json')
    assert configuration(cohort, '3')['minimum_request_interval_seconds'] == 5
    assert configuration(cohort, '3', value)['minimum_request_interval_seconds'] == .12
    rate_gate.validate_policy(value)
    assert rate_gate.prompt_bound(value, request()) < 500


def test_token_quota_and_inflight_reservations_wait(tmp_path, monkeypatch):
    value = rate_gate.policy(tmp_path/'quota.json')
    value.update(tokens_per_minute=5000, minimum_gap=0)
    monkeypatch.setattr(rate_gate, 'prompt_bound', lambda *a: 400)
    now = [100.]
    clock = lambda: now[0]
    def wait(seconds):
        now[0] += seconds
    one = rate_gate.admit(value, request(), 2048, 'p', 'one', lambda:None, clock=clock, sleep=wait)
    two = rate_gate.admit(value, request(), 2048, 'p', 'two', lambda:None, clock=clock, sleep=wait)
    assert one['started'] == two['started'] == 100
    # Completed requests still reserve the whole rolling minute; live requests
    # remain reserved even after that minute until their response is durable.
    rate_gate.complete(value, one['id'], dispatched_at=100., clock=clock)
    guards = [0]
    def guard():
        guards[0] += 1
        if guards[0] == 62:
            raise RuntimeError('test abort')
    three = rate_gate.admit(value, request(), 2048, 'p', 'three', guard, clock=clock, sleep=wait)
    assert three['started'] >= 160
    assert json.loads(Path(value['state_path']).read_text())['leases'][1]['completed'] is None
    with pytest.raises(RuntimeError, match='test abort'):
        rate_gate.admit(value, request(), 2048, 'p', 'four', guard, clock=clock, sleep=wait)


def _worker(value, index):
    lease = rate_gate.admit(value, request(), 2048, 'p', str(index), lambda:None)
    rate_gate.complete(value, lease['id'], dispatched_at=lease['started'])
    return lease


def test_six_processes_share_one_start_gap(tmp_path):
    value = rate_gate.policy(tmp_path/'quota.json')
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, [value]*6, range(6)))
    rows = json.loads(Path(value['state_path']).read_text())['leases']
    assert len(rows) == 6 and len({x['id'] for x in results}) == 6
    assert all(b['started']-a['started'] >= .119 for a,b in zip(rows,rows[1:]))
    assert sum(x['reserved_tokens'] for x in rows) < 200000
    assert all(x['completed'] is not None for x in rows)


def test_stop_corrupt_state_and_scope_mismatch_fail_closed(tmp_path):
    value = rate_gate.policy(tmp_path/'quota.json')
    Path(value['stop_path']).write_text('{}')
    with pytest.raises(RuntimeError, match='stop marker'):
        rate_gate.admit(value, request(), 2048, 'p', 's', lambda:None)
    Path(value['stop_path']).unlink()
    Path(value['state_path']).write_text('{broken')
    with pytest.raises(json.JSONDecodeError):
        rate_gate.admit(value, request(), 2048, 'p', 's', lambda:None)
    scope = dict(plan_id='p', benchmark='gsm8k',keys=['gsm8k/q'])
    study._scope(tmp_path, scope)
    study._scope(tmp_path, scope, validate_only=True)
    with pytest.raises(ValueError, match='scope mismatch'):
        study._scope(tmp_path, None, validate_only=True)
    with pytest.raises(ValueError, match='scope mismatch'):
        study._scope(tmp_path, scope|{'benchmark':'mmlu'}, validate_only=True)


def test_delayed_dispatch_reserves_actual_rolling_minute(tmp_path, monkeypatch):
    value = rate_gate.policy(tmp_path/'quota.json')
    value.update(tokens_per_minute=100, minimum_gap=0)
    monkeypatch.setattr(rate_gate, 'prompt_bound', lambda *a: 40)
    now = [100.]
    clock = lambda: now[0]
    lease = rate_gate.admit(value, request(), 60, 'p', 'one', lambda:None, clock=clock)
    # Slow bookkeeping delays dispatch by 30 seconds. Admission-clock expiry
    # would incorrectly permit another full reservation at t=160.
    now[0] = 131.
    rate_gate.complete(value, lease['id'], dispatched_at=130., clock=clock)
    now[0] = 160.
    def wait(seconds):
        now[0] += seconds
    next_lease = rate_gate.admit(value, request(), 60, 'p', 'two', lambda:None, clock=clock, sleep=wait)
    assert next_lease['started'] == 190.


def test_cancelled_admission_releases_quota_and_legacy_cannot_dispatch(tmp_path, monkeypatch):
    value = rate_gate.policy(tmp_path/'quota.json')
    value.update(tokens_per_minute=100, minimum_gap=0)
    monkeypatch.setattr(rate_gate, 'prompt_bound', lambda *a: 40)
    lease = rate_gate.admit(value, request(), 60, 'p', 'cancel', lambda:None)
    rate_gate.complete(value, lease['id'], dispatched_at=None)
    rate_gate.admit(value, request(), 60, 'p', 'next', lambda:None)
    rows = json.loads(Path(value['state_path']).read_text())['leases']
    assert rows[0]['cancelled_before_dispatch'] and rows[0]['dispatched_at'] is None
    with pytest.raises(RuntimeError, match='fresh plan'):
        rate_gate.admit(value | {'schema_version':1}, request(), 60, 'p', 'legacy', lambda:None)


def test_expired_authorization_after_admission_closes_unused_lease(tmp_path, monkeypatch):
    from types import SimpleNamespace
    value = rate_gate.policy(tmp_path/'quota.json')
    checks = []
    def authorize(*args):
        checks.append(True)
        if len(checks) == 3:
            raise RuntimeError('receipt expired')
    monkeypatch.setattr(study, '_authorization', authorize)
    state = dict(bound_violations=0, model_errors=0, blocking_unknown_usage_attempts=0,
                 attempts={}, responses={}, physical_calls=0)
    ledger = SimpleNamespace(events=[], inspect=lambda: state)
    plan = dict(phase='evaluation', smoke_keys=['q'], nominal_calls=13, plan_id='p',
                config={'max_output_tokens':2048}, execution_rate_policy=value)
    calls = study._Calls(ledger, plan, None, 'smoke', ())
    with pytest.raises(RuntimeError, match='receipt expired'):
        calls.call({'key':'q'}, 'final', request())
    row, = json.loads(Path(value['state_path']).read_text())['leases']
    assert row['completed'] is not None and row['cancelled_before_dispatch']
    assert not ledger.events and calls.backend is None


def test_call_binds_dispatch_timestamp_and_cached_replay_has_no_admission(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import time
    value = rate_gate.policy(tmp_path/'quota.json')
    monkeypatch.setattr(study, '_authorization', lambda *a: None)
    state = dict(bound_violations=0, model_errors=0, blocking_unknown_usage_attempts=0,
                 attempts={}, responses={}, physical_calls=0)
    result = SimpleNamespace(usage={'input_tokens':1})
    events = []
    def call(slot, request, backend, **kw):
        if slot not in state['responses']:
            events.append(dict(event='dispatched', slot=slot, time=time.time()))
            state['responses'][slot] = result
        return result
    ledger = SimpleNamespace(events=events, inspect=lambda:state, call=call)
    plan = dict(phase='evaluation', smoke_keys=['q'], nominal_calls=13, plan_id='p',
                config={'max_output_tokens':2048}, execution_rate_policy=value)
    calls = study._Calls(ledger, plan, None, 'smoke', ())
    calls.backend = object()
    assert calls.call({'key':'q'}, 'final', request()) is result
    before = Path(value['state_path']).read_bytes()
    row, = json.loads(before)['leases']
    assert row['dispatched_at'] == events[0]['time']
    assert not row['cancelled_before_dispatch']
    assert calls.call({'key':'q'}, 'final', request()) is result
    assert Path(value['state_path']).read_bytes() == before
