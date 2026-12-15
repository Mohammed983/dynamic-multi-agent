"""Scripted boundary, stopping, aggregation and leakage tests."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from src.method_protocol import TaskView
from src.methods.dytopo.orchestrator import run_task
from src.methods.dytopo.schemas import ProtocolError, decode


class Encoder:
    def encode(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)


class Script:
    def __init__(self, stop=1):
        self.stop, self.requests = stop, []

    def call(self, request):
        self.requests.append(request)
        value = dict(public_content=f'PUBLIC_{request.agent}_{request.round}',
                     private_content={'Solver': f'PRIVATE_{request.agent}_{request.round}'},
                     q_vector='Need help', k_vector='Offer help')
        if request.stage == 'manager':
            value.update(private_content={}, is_complete=request.round >= self.stop,
                         next_goal='Verify the unresolved solution.')
        if request.agent in {'Solver', 'Developer'}:
            value['answer'] = '    return 6\n' if request.agent == 'Developer' else '6'
        return json.dumps(value)


def task(name='gsm8k'):
    fmt = 'code' if name == 'humaneval' else 'option' if name in {'mmlu', 'aqua_rat'} else 'numeric'
    return TaskView(f'{name}/fixture', name, 'def f():\n    """Return six."""\n' if fmt == 'code' else 'What is 3 + 3?',
                    fmt, 'ABCD' if name == 'mmlu' else 'ABCDE')


def test_barrier_manager_visibility_memory_and_terminal_delivery():
    script = Script()
    result = run_task(task(), script, Encoder())
    assert result['prediction'] == '6' and result['rounds'] == 2
    assert result['stop_reason'] == 'manager_complete'
    workers = [r for r in script.requests if r.stage == 'worker']
    assert all(json.loads(r.user)['communication_history'] == [] for r in workers if r.round == 0)
    for request in workers:
        if request.round == 1:
            history = json.loads(request.user)['communication_history']
            assert len(history) == 3
            assert history[0]['content'] == f'PUBLIC_{request.agent}_0'
            assert all(m['kind'] == 'private' for m in history[1:])
            assert all('PUBLIC_' not in m['content'] for m in history[1:])
    managers = [r for r in script.requests if r.stage == 'manager']
    assert all('PRIVATE_' not in r.user for r in managers)
    assert result['trace'][0]['deliveries_consumed'] is True
    assert result['trace'][1]['deliveries_consumed'] is False
    assert result['selected_agent'] == 'Solver' and result['selected_round'] == 1


@pytest.mark.parametrize('stop,early,rounds,reason', [(0, True, 1, 'manager_complete'),
                                                    (20, True, 10, 'round_cap'),
                                                    (0, False, 10, 'round_cap')])
def test_stopping_and_forced_round_schedule(stop, early, rounds, reason):
    script = Script(stop)
    result = run_task(task(), script, Encoder(), early_stop=early)
    assert result['rounds'] == rounds and result['stop_reason'] == reason
    assert len(script.requests) == 4 * rounds


@pytest.mark.parametrize('name', ['gsm8k', 'multi_arith', 'svamp', 'aqua_rat', 'mmlu', 'humaneval'])
def test_six_benchmark_adapters_and_reference_allowlist(name):
    class Adapted(Script):
        def call(self, request):
            output = json.loads(super().call(request))
            if request.agent == 'Solver' and name in {'aqua_rat', 'mmlu'}:
                output['answer'] = 'A'
            return json.dumps(output)
    public = asdict(task(name))
    # Hostile reference-only metadata is discarded at the public boundary.
    public.update(reference='REFERENCE_CANARY', test='HIDDEN_TEST_CANARY', canonical_solution='CANONICAL_CANARY')
    runtime = TaskView.from_item(public)
    caller = Adapted(0)
    result = run_task(runtime, caller, Encoder())
    assert result['status'] == 'valid'
    assert all('CANARY' not in r.system + r.user for r in caller.requests)
    assert result['selected_agent'] == ('Developer' if name == 'humaneval' else 'Solver')


def test_final_selection_never_falls_back_to_earlier_answer_or_vote():
    class Missing(Script):
        def call(self, request):
            value = json.loads(super().call(request))
            if request.agent == 'Solver' and request.round == 1:
                value['answer'] = '6 or 7'
            return json.dumps(value)
    result = run_task(task(), Missing(), Encoder())
    assert result['prediction'] is None and result['status'] == 'invalid_final_answer'
    assert result['selected_round'] == 1


def test_invalid_json_aborts_round_and_does_not_route_partial_outputs():
    class Malformed(Script):
        def call(self, request):
            return '```json\n{}\n```' if request.agent == 'Solver' else super().call(request)
    script = Malformed()
    result = run_task(task(), script, Encoder())
    assert result['status'] == 'invalid_protocol' and result['trace'] == []
    assert not any(r.stage == 'manager' for r in script.requests)


@pytest.mark.parametrize('changes', [{'q_vector': ''}, {'q_vector': [1, 2]}, {'q_desc': 'alias too'},
                                     {'extra': 'field'}, {'public_content': ''}])
def test_strict_envelopes(changes):
    value = dict(public_content='work', private_content={}, q_vector='need', k_vector='offer')
    value.update(changes)
    with pytest.raises(ProtocolError):
        decode(json.dumps(value))


def test_string_boolean_and_duplicate_json_keys_are_rejected():
    with pytest.raises(ProtocolError):
        decode('{"public_content":"a","public_content":"b"}')
    value = dict(public_content='work', private_content={}, q_vector='need', k_vector='offer',
                 is_complete='false', next_goal='continue')
    with pytest.raises(ProtocolError):
        decode(json.dumps(value), manager=True)


def test_invalid_embedding_aborts_before_routing_or_manager():
    class InvalidEncoder:
        def encode(self, texts): return np.zeros((len(texts), 384))
    script = Script()
    result = run_task(task(), script, InvalidEncoder())
    assert result['status'] == 'invalid_protocol' and result['trace'] == []
    assert result['stop_reason'] == 'invalid_descriptor_embeddings'
    assert not any(r.stage == 'manager' for r in script.requests)
