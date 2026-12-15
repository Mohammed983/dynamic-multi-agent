"""Offline checks for the seven held-out baselines. No provider and no Docker."""
from src.baselines_final import METHODS, configuration, execute_item, selection, slots
from src.final_cohort import build
from src.poster_subset import membership
from src.method_execution import Ledger
from src.method_protocol import MethodCompletion
from experiments.heldout_comparison import Stop, steps


ITEM = dict(key='gsm8k/demo', benchmark='gsm8k', question='How many is 3 + 3?',
            answer_format='numeric', option_labels='ABCDE', split='test')
CODE = dict(key='humaneval/HumanEval/0', benchmark='humaneval', question='def f():\n',
            answer_format='code', option_labels='ABCDE', split='test')


class Live:
    def __init__(self):
        self.calls = 0

    def generate_request(self, request):
        self.calls += 1
        text = request.messages[0]['content']
        if '3 + 3' not in text or 'HIDDEN_REFERENCE' in text:
            raise AssertionError('provider prompt lost the question or gained a hidden reference')
        if 'Do not include an explanation' in text or 'Reason step by step' in text:
            raise AssertionError('vanilla prompt forbids reasoning or requests chain-of-thought')
        usage = dict(input_tokens=4, output_tokens=2, total_tokens=6, cached_input_tokens=0)
        return MethodCompletion('#### 6', usage, 'gpt-4o-mini-2024-07-18', 'r', 'stop', False, None, 0.0)


def test_lock_uses_fixed_sparse_edges_and_seven_methods():
    settings = configuration()
    assert list(settings['methods']) == list(METHODS)
    assert settings['static_sparse_edges'] == [[0, 1], [1, 2], [2, 3]]
    assert settings['self_consistency_humaneval'] == 'unsupported'
    assert settings['vanilla_temperature'] == 1.0
    assert settings['temperature'] == 1.0
    assert slots('self_consistency', CODE, settings) == ()
    assert len(slots('empty', ITEM, settings)) == 8
    assert slots('static_sparse', CODE, settings)[-1].endswith('/synthesis')


def test_saved_call_replays_without_a_second_provider_call(tmp_path):
    settings = configuration()
    ledger = Ledger(tmp_path, 'plan', dict(
        model=settings['model'], max_output_tokens=settings['max_output_tokens'],
        context_token_limit=settings['context_token_limit'],
        minimum_request_interval_seconds=0,
        budget_nano_usd=settings['budget_nano_usd']['vanilla'], pricing=settings['pricing']))
    live = Live()
    first = execute_item(ITEM, 'vanilla', settings, ledger, live)
    assert first['prediction'] == '6' and live.calls == 1
    second = execute_item(ITEM, 'vanilla', settings, ledger, None)
    assert second['prediction'] == '6' and live.calls == 1


def test_empty_graph_resumes_the_same_eight_calls(tmp_path):
    settings = configuration()
    ledger = Ledger(tmp_path, 'plan', dict(
        model=settings['model'], max_output_tokens=settings['max_output_tokens'],
        context_token_limit=settings['context_token_limit'],
        minimum_request_interval_seconds=0,
        budget_nano_usd=settings['budget_nano_usd']['empty'], pricing=settings['pricing']))
    live = Live()
    first = execute_item(ITEM, 'empty', settings, ledger, live)
    assert first['prediction'] == '6' and live.calls == 8
    execute_item(ITEM, 'empty', settings, ledger, None)
    assert live.calls == 8


def test_unknown_failure_is_not_retried(tmp_path):
    settings = configuration()
    ledger = Ledger(tmp_path, 'plan', dict(
        model=settings['model'], max_output_tokens=settings['max_output_tokens'],
        context_token_limit=settings['context_token_limit'],
        minimum_request_interval_seconds=0,
        budget_nano_usd=settings['budget_nano_usd']['cot'], pricing=settings['pricing']))

    class Broken(Live):
        def generate_request(self, request):
            raise RuntimeError('timeout')

    try:
        execute_item(ITEM, 'cot', settings, ledger, Broken())
    except RuntimeError:
        pass
    else:
        raise AssertionError('failed call should stop')
    try:
        execute_item(ITEM, 'cot', settings, ledger, Live())
    except RuntimeError as exc:
        assert 'Unresolved' in str(exc) or 'explicit recovery' in str(exc)
    else:
        raise AssertionError('failed slot was retried')


def test_sample_stage_is_the_only_stage_for_the_580_plan():
    manifest = dict(study='final_test_sample_580_v1', selected_keys=['gsm8k/a'])
    assert selection(manifest, [], 'sample') == ['gsm8k/a']
    try:
        selection(manifest, [], 'poster')
    except ValueError as exc:
        assert 'stage sample' in str(exc)
    else:
        raise AssertionError('poster stage was accepted for the 580 plan')


def test_poster_subset_is_the_frozen_prefix():
    locked = membership()
    assert len(locked) == 120 and len(set(locked)) == 120
    _, public, _ = build('configs/final_test_cohort.yaml')
    derived = tuple(item['key'] for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval')
                    for item in [row for row in public if row['benchmark'] == name][:20])
    assert locked == derived
    smoke = [item['key'] for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval')
             for item in [row for row in public if row['benchmark'] == name][:2]]
    assert set(smoke) <= set(locked)


def test_driver_plans_the_poster_stage_only_after_funding():
    commands = steps('vanilla', funding_confirmed=True, stage='poster')
    assert any('--stage' in command and 'poster' in command for command in commands)
    try:
        steps('vanilla', funding_confirmed=False, stage='poster')
    except Stop as exc:
        assert 'No request was sent' in str(exc)
    else:
        raise AssertionError('unfunded poster stage was planned')


def test_driver_refuses_a_baseline_without_funding():
    try:
        steps('ring', funding_confirmed=False, stage='smoke')
    except Stop as exc:
        assert 'No request was sent' in str(exc)
    else:
        raise AssertionError('unfunded baseline was planned')
