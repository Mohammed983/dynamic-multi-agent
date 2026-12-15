"""Offline recovery regression checks: no provider, credentials, or evaluator."""
from dataclasses import asdict

import pytest

from experiments.recover_baseline_sample import recovery_factory
from src import baselines_final as b
from src.method_execution import Ledger
from src.method_protocol import MethodCompletion, MethodRequest


class Good:
    def __init__(self):
        self.calls = 0

    def generate_request(self, request):
        self.calls += 1
        return MethodCompletion('#### 6', dict(input_tokens=4, output_tokens=2,
                                total_tokens=6, cached_input_tokens=0),
                                'gpt-4o-mini-2024-07-18', 'r', 'stop', False, None, 0.0)


class Broken:
    def generate_request(self, request):
        raise RuntimeError('synthetic timeout')


def fixture(tmp_path):
    settings = b.configuration()
    config = b._ledger_config(dict(settings=settings), 'empty')
    config['minimum_request_interval_seconds'] = 0
    ledger = Ledger(tmp_path, 'plan', config)
    request = MethodRequest((dict(role='user', content='3 + 3'),), top_logprobs=5)
    good = Good()
    ledger.call('saved', request, good)
    with pytest.raises(RuntimeError, match='Workflow request failed'):
        ledger.call('failed', request, Broken())
    failure = ledger.events[-1]
    start = ledger.inspect()['attempts'][failure['attempt']]['start']
    plan = dict(root=str(tmp_path.resolve()), plan_id='plan', parent_head=failure['sha256'],
                attempt=failure['attempt'], slot='failed', request_sha256=b.poc.object_hash(asdict(request)),
                held_reservation=start['reservation'], recovery_id='a' * 64)
    return config, ledger, request, plan


def test_recovery_preserves_prefix_charge_and_reuses_committed_calls(tmp_path):
    config, original, request, plan = fixture(tmp_path)
    prefix = original.path.read_bytes()
    Factory = recovery_factory(plan, 'b' * 64)
    ledger = Factory(tmp_path, 'plan', config)
    good = Good()
    ledger.call('saved', request, good)
    ledger.call('failed', request, good)
    assert good.calls == 1
    assert ledger.path.read_bytes().startswith(prefix)
    state = ledger.inspect()
    assert state['reserved_exposure_nano_usd'] == plan['held_reservation']
    assert state['unknown_usage_attempts'] == 1
    assert state['blocking_unknown_usage_attempts'] == 0
    assert state['physical_calls'] == 3
    again = Factory(tmp_path, 'plan', config)
    again.call('failed', request, good)
    assert good.calls == 1
    # Normal runner must still reject an explicit-disposition journal.
    with pytest.raises(ValueError, match='Unapproved'):
        Ledger(tmp_path, 'plan', config)


def test_second_failure_stays_blocked(tmp_path):
    config, _, request, plan = fixture(tmp_path)
    Factory = recovery_factory(plan, 'b' * 64)
    ledger = Factory(tmp_path, 'plan', config)
    with pytest.raises(RuntimeError, match='Workflow request failed'):
        ledger.call('failed', request, Broken())
    with pytest.raises(ValueError, match='Replacement failed'):
        Factory(tmp_path, 'plan', config)


def test_changed_prompt_cannot_be_replaced(tmp_path):
    config, _, _, plan = fixture(tmp_path)
    ledger = recovery_factory(plan, 'b' * 64)(tmp_path, 'plan', config)
    with pytest.raises(ValueError, match='prompt changed'):
        ledger.call('failed', MethodRequest((dict(role='user', content='changed'),)), Good())


def test_changed_journal_cannot_be_disposed(tmp_path):
    config, original, _, plan = fixture(tmp_path)
    # Even an otherwise valid change after preparation invalidates the handoff.
    original.append('reserved', attempt='extra', slot='extra', parent=None,
                    input_bound=1, reservation=1, request_sha256='x', request={})
    with pytest.raises(ValueError, match='Journal changed'):
        recovery_factory(plan, 'b' * 64)(tmp_path, 'plan', config)


def test_existing_disposition_requires_original_authorization(tmp_path):
    config, _, _, plan = fixture(tmp_path)
    recovery_factory(plan, 'b' * 64)(tmp_path, 'plan', config)
    with pytest.raises(ValueError, match='authorization mismatch'):
        recovery_factory(plan, 'c' * 64)(tmp_path, 'plan', config)


def test_full_runner_finishes_partial_question_and_completed_resume_is_keyless(tmp_path, monkeypatch):
    settings = b.configuration()
    settings['minimum_request_interval_seconds'] = 0
    manifest = dict(plan_id='plan', settings=settings, study='final_test_sample_580_v1',
                    selected_keys=['gsm8k/demo'])
    item = dict(key='gsm8k/demo', benchmark='gsm8k', question='3 + 3',
                answer_format='numeric', option_labels='ABCDE')
    root = tmp_path / 'run'
    ledger = Ledger(root, 'plan', b._ledger_config(manifest, 'empty'))

    class FailSecond(Good):
        def generate_request(self, request):
            if self.calls == 1:
                raise RuntimeError('synthetic timeout')
            return super().generate_request(request)

    with pytest.raises(RuntimeError):
        b.execute_item(item, 'empty', settings, ledger, FailSecond())
    failure = ledger.events[-1]
    start = ledger.inspect()['attempts'][failure['attempt']]['start']
    recovery = dict(root=str(root.resolve()), plan_id='plan', parent_head=failure['sha256'],
                    attempt=failure['attempt'], slot=failure['slot'],
                    request_sha256=start['request_sha256'], held_reservation=start['reservation'],
                    recovery_id='a' * 64)
    b.poc.write_json(root / 'execution.json', dict(schema_version=1, kind='baselines_final_v1',
                     plan_id='plan', method='empty', prompt_contract='reasoning_v1'))
    monkeypatch.setattr(b, 'check', lambda _: (manifest, [item]))
    monkeypatch.setattr(b, '_receipt', lambda *args: None)
    monkeypatch.setattr(b.final_cohort, 'check', lambda *args, **kwargs: (None, None, {'gsm8k/demo': '6'}))
    live = Good()
    result = b.run(tmp_path / 'plan', root, 'receipt', 'empty', stage='sample', resume=True,
                   live_factory=lambda: live, ledger_factory=recovery_factory(recovery, 'b' * 64))
    assert result['scored'] == 1 and result['correct'] == 1 and live.calls == 7
    before = (root / 'calls.jsonl').read_bytes()
    def forbidden():
        raise AssertionError('Completed resume constructed a provider')
    result = b.run(tmp_path / 'plan', root, 'receipt', 'empty', stage='sample', resume=True,
                   live_factory=forbidden, ledger_factory=recovery_factory(recovery, 'b' * 64))
    assert result['scored'] == 1 and (root / 'calls.jsonl').read_bytes() == before


@pytest.mark.parametrize('method', ['empty', 'static_sparse'])
def test_prepare_freezes_exact_pending_graph_failure_without_changing_journal(tmp_path, monkeypatch, method):
    from experiments import recover_baseline_sample as recovery
    settings = b.configuration()
    settings['minimum_request_interval_seconds'] = 0
    manifest = dict(plan_id='plan', settings=settings, study='final_test_sample_580_v1',
                    selected_keys=['gsm8k/demo'])
    item = dict(key='gsm8k/demo', benchmark='gsm8k', question='3 + 3',
                answer_format='numeric', option_labels='ABCDE')
    base = tmp_path / 'baselines'
    ledger = Ledger(base / method, 'plan', b._ledger_config(manifest, method))
    with pytest.raises(RuntimeError):
        b.execute_item(item, method, settings, ledger, Broken())
    before = ledger.path.read_bytes()
    monkeypatch.setattr(recovery, 'BASE', base)
    monkeypatch.setattr(b, 'check', lambda _: (manifest, [item]))
    monkeypatch.setattr(recovery, 'source_files', lambda: [])
    output = tmp_path / 'recovery'
    result = recovery.prepare(method, output)
    assert result['unfinished_questions'] == 1 and result['provider_calls_made'] == 0
    assert result['failed_slot'] == b.slots(method, item, settings)[0]
    assert recovery.load_plan(output)['slot'] == result['failed_slot']
    assert ledger.path.read_bytes() == before
    assert not (output / 'recovery_approval.json').exists()


def test_fresh_epoch_binds_prior_disposition_and_keeps_both_charges(tmp_path):
    config, _, request, first = fixture(tmp_path)
    ledger = recovery_factory(first, 'b' * 64)(tmp_path, 'plan', config)
    ledger.call('failed', request, Good())
    with pytest.raises(RuntimeError):
        ledger.call('later', request, Broken())
    failure = ledger.events[-1]
    start = ledger.inspect()['attempts'][failure['attempt']]['start']
    second = dict(first, parent_head=failure['sha256'], attempt=failure['attempt'], slot='later',
                  held_reservation=start['reservation'], recovery_id='c' * 64,
                  prior_dispositions={first['attempt']: dict(evidence_sha256=first['parent_head'],
                                                           authorization_sha256='b' * 64)})
    factory = recovery_factory(second, 'd' * 64)
    resumed = factory(tmp_path, 'plan', config)
    resumed.call('later', request, Good())
    state = resumed.inspect()
    assert state['reserved_exposure_nano_usd'] == first['held_reservation'] + second['held_reservation']
    assert state['unknown_usage_attempts'] == 2 and state['blocking_unknown_usage_attempts'] == 0
    assert factory(tmp_path, 'plan', config).inspect()['physical_calls'] == 5
