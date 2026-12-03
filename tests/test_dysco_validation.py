from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import threading
import time

import pytest

from src.arithmetic_data import ROOT, digest
from src.method_protocol import MethodRequest
from src.methods.dysco import plan, study, validation
from src.methods.dysco.execution import artifact


@pytest.fixture
def prepared(tmp_path):
    old = tmp_path/'old'
    plan.prepare(ROOT/'configs/dysco.yaml', old/'plan', budget_usd='1')
    study.run(old/'plan', old/'run', fixture_backend=study.ConsensusFixture())
    output = tmp_path/'new'
    scope = validation.prepare(output, [old/'run'], per_benchmark=1)
    return output, scope


def test_balanced_unattempted_selection_and_keyless_resume(prepared, monkeypatch):
    output, scope = prepared
    assert len(scope['selected_keys']) == 5
    _, manifest, items = validation.check(output)
    assert set(scope['selected_keys']).isdisjoint(manifest['smoke_keys'])
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(study, 'Backend', lambda **kw: pytest.fail('Unexpected provider'))
    report = validation.run(output, fixture_factory=study.ConsensusFixture)
    assert report['simulated_dispatches'] == 150
    assert all(v['status'] == 'completed' for v in report['selected_outcomes'].values())
    assert report['benchmarks']['humaneval']['outcomes'] == {'unsupported_method':32}
    assert report['timing']['execution'].startswith('four_independent')
    assert not report['acceptance']['api_ready']
    before = digest(output/'fixture/calls.jsonl')
    def forbidden(): pytest.fail('Resume constructed backend')
    validation.run(output, resume=True, fixture_factory=forbidden)
    assert digest(output/'fixture/calls.jsonl') == before
    # Reconstruct every prompt, stage barrier and outcome from concurrent evidence.
    replay = validation.Coordinator(output/'fixture', manifest, scope, simulated=True)
    for item in items:
        if item['key'] not in scope['selected_keys']:
            continue
        result = validation.execute(validation.TaskView.from_item(item), validation.Policy(**manifest['policy']),
            lambda slot, request: replay.call(slot, request, forbidden, []),
            checkpoint=lambda k,n,v: artifact(output/'fixture','rounds',[k,n],manifest['plan_id'],v))
        stored = report['selected_outcomes'][item['key']]
        assert result == {k:v for k,v in stored.items() if k != 'call_slots'}
    assert digest(output/'fixture/calls.jsonl') == before


def test_no_receipt_no_artifacts(prepared):
    output, _ = prepared
    with pytest.raises((ValueError,TypeError)):
        validation.run(output)
    assert not (output/'live').exists()


def test_overlapping_requests_are_durable_and_replay_is_exact(prepared):
    output, scope = prepared
    _, manifest, _ = validation.check(output)
    coordinator = validation.Coordinator(output/'overlap',manifest,scope,simulated=True)
    barrier = threading.Barrier(4)
    class Parallel(study.ConsensusFixture):
        def generate_request(self,request):
            barrier.wait(timeout=5)
            return super().generate_request(request)
    request = MethodRequest((dict(role='user',content='public only'),),0)
    def call(key):
        return coordinator.call(key+'/round/0/solve/0',request,Parallel,[])
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert len(list(pool.map(call,scope['selected_keys'][:4]))) == 4
    state = coordinator.ledger.inspect()
    assert state['physical_calls'] == 4 and len(state['responses']) == 4
    assert state['reserved_exposure_nano_usd'] == 0
    kinds = [e['event'] for e in coordinator.ledger.events]
    assert kinds[:8] == ['reserved','dispatched']*4
    slot = scope['selected_keys'][0]+'/round/0/solve/0'
    altered = MethodRequest((dict(role='user',content='different'),),0)
    with pytest.raises(ValueError,match='Replay prompt'):
        coordinator.call(slot,altered,Parallel,[])


def test_reservations_are_atomic_and_failure_drains_inflight(prepared):
    output, scope = prepared
    _, manifest, _ = validation.check(output)
    tiny = deepcopy(scope)
    tiny['budget_nano_usd'] = 1_500_000  # One conservative reservation, not two.
    coordinator = validation.Coordinator(output/'budget',manifest,tiny,simulated=True)
    entered, release = threading.Event(), threading.Event()
    class Slow(study.ConsensusFixture):
        def generate_request(self,request):
            entered.set()
            assert release.wait(5)
            return super().generate_request(request)
    request = MethodRequest((dict(role='user',content='public only'),),0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(coordinator.call,scope['selected_keys'][0]+'/round/0/solve/0',request,Slow,[])
        assert entered.wait(5)
        with pytest.raises(RuntimeError,match='ceiling'):
            coordinator.call(scope['selected_keys'][1]+'/round/0/solve/0',request,Slow,[])
        release.set()
        first.result()
    state = coordinator.ledger.inspect()
    assert state['physical_calls'] == 1 and len(state['responses']) == 1
    assert state['known_cost_nano_usd'] > 0 and state['reserved_exposure_nano_usd'] == 0


def test_unknown_failure_persists_exposure_and_blocks_restart(prepared):
    output, scope = prepared
    _, manifest, _ = validation.check(output)
    coordinator = validation.Coordinator(output/'failed',manifest,scope,simulated=True)
    class Broken(study.ConsensusFixture):
        def generate_request(self,request): raise RuntimeError('fixture failure')
    request = MethodRequest((dict(role='user',content='public'),),0)
    slot = scope['selected_keys'][0]+'/round/0/solve/0'
    with pytest.raises(RuntimeError,match='failed'):
        coordinator.call(slot,request,Broken,[])
    assert coordinator.ledger.inspect()['reserved_exposure_nano_usd'] > 0
    with pytest.raises(RuntimeError,match='blocks resume'):
        validation.Coordinator(output/'failed',manifest,scope,simulated=True)


def test_terminal_invalid_stops_new_dispatch_and_is_not_repaired(prepared):
    output, scope = prepared
    class Invalid(study.ConsensusFixture):
        def generate_request(self,request):
            return replace(super().generate_request(request),text='invalid')
    report = validation.run(output,fixture_factory=Invalid)
    assert any(v and v['status'] == 'invalid' for v in report['selected_outcomes'].values())
    assert report['simulated_dispatches'] <= 4
    assert report['unknown_usage_attempts'] == 0 and report['held_reservation_nano_usd'] == 0


def test_changed_scope_and_history_are_rejected(prepared):
    output, scope = prepared
    from src.paired_execution import read_json
    import json
    path = output/'scope.json'
    row = read_json(path)
    row['profile']['workers'] = 32
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='scope/profile'):
        validation.check(output)
