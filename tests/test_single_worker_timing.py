"""One-worker enforcement, native baseline parity, durability and censoring; no network."""
from dataclasses import asdict
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from src.runtime_timing import serial as s
from src.method_protocol import MethodCompletion


def item(fmt='numeric', benchmark='gsm8k'):
    return dict(key=f'{benchmark}/fixture', benchmark=benchmark, question='What is 1 + 1?',
        answer_format=fmt, option_labels='ABCDE', phase='measured', order=0)


def test_one_worker_only():
    p = dict(workers_per_method=1, active_methods_at_once=1, methods=[dict(workers=1)])
    s.validate_workers(p)
    for field in ('workers_per_method', 'active_methods_at_once'):
        with pytest.raises(ValueError):
            s.validate_workers(dict(p, **{field: 4}))
    with pytest.raises(ValueError):
        s.validate_workers(dict(p, methods=[dict(workers=4)]))


def test_bounds_match_all_baseline_slots():
    from src.baselines_final import METHODS, slots, configuration
    cfg = configuration()
    for m in METHODS:
        for fmt, b in [('numeric', 'gsm8k'), ('code', 'humaneval')]:
            it = item(fmt, b)
            assert s.baseline_bound(m, it) == (5 if m == 'self_consistency' and fmt == 'code' else len(slots(m, it, cfg)))


def test_baseline_execution_matches_existing_algorithms():
    from src import baselines_final as b
    from src.llm_client import Completion
    cfg = b.configuration()
    it = item()
    for method in b.METHODS:
        old_prompts, new_prompts = [], []
        class Old:
            simulated = False
            model = s.MODEL
            pending = list(b.slots(method, it, cfg))
            def generate(self, prompt):
                old_prompts.append(prompt); self.pending.pop(0)
                return Completion('#### 2', 5, 5, .1)
        old = Old()
        expected = b._single(it, method, old) if method in b.SINGLE else b._graph(it, method, old, cfg)
        def call(slot, request):
            new_prompts.append(request.messages[0]['content'])
            return MethodCompletion('#### 2', dict(input_tokens=5, output_tokens=5, total_tokens=10, cached_input_tokens=0),
                s.MODEL, 'fixture', 'stop', False, None, .1)
        result = s.BaselineAdapter(method, cfg).execute(it, call)
        assert result['raw'] == expected
        assert new_prompts == old_prompts


def test_sleep_is_durable_and_stops(tmp_path):
    clock = [10., 10.]
    event = threading.Event()
    guard = s.SleepGuard(tmp_path, event, clocks=lambda: tuple(clock))
    guard.check()
    clock[0] += 10
    with pytest.raises(RuntimeError):
        guard.check()
    assert event.is_set()
    assert json.loads((tmp_path/'measurement_interrupted.json').read_text())['suspend_seconds'] == 10


def test_question_outputs_preserved_and_no_cached_timing(tmp_path):
    it = item(); row = dict(method='vanilla')
    class Broker:
        def outcome(self, method, key, value):
            s.save(tmp_path/'saved_outcome.json', value)
    class Adapter:
        def execute(self, public, calls):
            assert set(public) == set(s.PUBLIC)
            assert 'reference' not in public
            return dict(prediction='2', invalid=False)
    guard = s.SleepGuard(tmp_path, threading.Event(), clocks=lambda: (10., 10.))
    trace = s.measure_question(dict(it, reference='SECRET'), row, Adapter(), None, Broker(), tmp_path, 'session', guard)
    assert trace['workers'] == 1 and trace['complete'] and not trace['cached']
    assert (tmp_path/'saved_outcome.json').exists()
    assert len(list((tmp_path/'vanilla/traces').glob('*.json'))) == 1


def test_failed_question_preserves_censored_trace(tmp_path):
    class Adapter:
        def execute(self, *args):
            raise RuntimeError('provider failed')
    guard = s.SleepGuard(tmp_path, threading.Event(), clocks=lambda: (10., 10.))
    with pytest.raises(RuntimeError):
        s.measure_question(item(), dict(method='vanilla'), Adapter(), None, None, tmp_path, 's', guard)
    trace = json.loads(next((tmp_path/'vanilla/traces').glob('*.json')).read_text())
    assert trace['complete'] is False
    assert trace['outcome_sha256'] is None


def test_receipt_rejects_four_workers_before_dispatch(tmp_path):
    root = tmp_path/'vanilla'; root.mkdir()
    receipt = tmp_path/'receipt.json'
    receipt.write_text(json.dumps(dict(workers=4, budgets=dict(vanilla=10), call_caps=dict(vanilla=1))))
    broker = SimpleNamespace(root=root, identity=dict(plan_id='p', workers=1,
        initial_methods=[dict(method='vanilla', budget=10, cap=1)]))
    call = s.SerialCalls(broker, dict(method='vanilla'), receipt, threading.Event())
    with pytest.raises(RuntimeError):
        call.guard()


def test_humaneval_sc_consumes_all_five_without_hidden_tests():
    from src.baselines_final import configuration
    calls = []
    it = dict(item('code', 'humaneval'), question='def add(a, b):\n    """Add."""\n')
    def call(slot, request):
        calls.append(slot)
        return MethodCompletion('```python\n    return a + b\n```',
            dict(input_tokens=5, output_tokens=5, total_tokens=10, cached_input_tokens=0),
            s.MODEL, 'fixture', 'stop', False, None, .1)
    result = s.BaselineAdapter('self_consistency', configuration()).execute(it, call)
    assert len(calls) == 5
    assert result['raw']['contract'] == 'self_consistency_humaneval_ast_v1'
    assert result['prediction'] == '    return a + b'


def test_real_controller_preserves_response_and_accounting(tmp_path):
    from datetime import datetime, timedelta, timezone
    from src.parallel_eval.broker import Broker
    root = tmp_path/'vanilla'
    broker = Broker.create(root, dict(plan_id='fixture', purpose=s.PURPOSE, workers=1),
        [dict(method='vanilla', cap=1, budget=5_000_000_000)], pool_rpm=500, pool_tpm=200000)
    receipt = tmp_path/'receipt.json'
    s.save(receipt, dict(purpose=s.PURPOSE, plan_id='fixture', output=str(tmp_path.resolve()),
        workers=1, active_methods_at_once=1, funding_confirmed=True, new_replacement_allowance=0,
        model=s.MODEL, rpm=500, reserved_tpm=200000, methods=['vanilla'],
        budgets=dict(vanilla=5_000_000_000), call_caps=dict(vanilla=1),
        expires_at=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()))
    row = dict(method='vanilla', kind='baseline', native=dict(max_context_tokens=128000), selected_keys=['gsm8k/fixture'])
    call = s.SerialCalls(broker, row, receipt, threading.Event())
    class Fake:
        def generate_request(self, request):
            return MethodCompletion('#### 2', dict(input_tokens=5, output_tokens=5, total_tokens=10, cached_input_tokens=0),
                s.MODEL, 'fixture', 'stop', False, None, .1)
        def close(self):
            pass
    call.client = Fake()
    from src.method_protocol import MethodRequest
    result = call('gsm8k/fixture/sample/0', MethodRequest((dict(role='user', content='1+1?'),)))
    assert result.text == '#### 2'
    broker.verify()
    assert broker.status()['vanilla']['known'] == 3750
    assert broker.status()['vanilla']['held'] == 0
    # Unresolved unknown usage is retained and blocks further calls, without retries.
    root2 = tmp_path/'cot'
    broker2 = Broker.create(root2, dict(plan_id='fixture', purpose=s.PURPOSE, workers=1),
        [dict(method='cot', cap=1, budget=5_000_000_000)], pool_rpm=500, pool_tpm=200000)
    bad_receipt = tmp_path/'bad_receipt.json'
    value = json.loads(receipt.read_text())
    value.update(methods=['cot'], budgets=dict(cot=5_000_000_000), call_caps=dict(cot=1))
    s.save(bad_receipt, value)
    stopped = threading.Event()
    bad = s.SerialCalls(broker2, dict(row, method='cot'), bad_receipt, stopped)
    class Failed(Fake):
        def generate_request(self, request):
            raise RuntimeError('fixture provider failure')
    bad.client = Failed()
    with pytest.raises(RuntimeError):
        bad('gsm8k/fixture/sample/0', MethodRequest((dict(role='user', content='1+1?'),)))
    assert stopped.is_set()
    assert broker2.status()['cot']['held'] > 0
    assert broker2.status()['cot']['halt'] is not None
