"""Durable multi-stage replay/accounting with synthetic provider evidence only."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import single_agent_poc as poc
from src.method_protocol import MethodCompletion, StageRequest
from src.methods.dytopo.execution import Caller
from src.methods.dytopo.orchestrator import run_task
from src.methods.dytopo import plan, study
from src.paired_execution import publish, read_json

from test_dytopo_protocol import Encoder, Script, task


@pytest.fixture
def settings():
    cfg = poc.configuration(poc.ROOT / 'configs/gpt4o_mini_single_agent_poc.yaml')
    cfg['minimum_request_interval_seconds'] = 0
    return dict(plan_id='synthetic-plan', generation=cfg, budget_nano_usd=poc.money('1'), max_context_tokens=120000)


class Backend:
    def __init__(self, **kwargs):
        self.calls, self.last_response = [], None
        self.unknown = self.fail = self.truncated = self.mismatch = False
        self.closed = False

    def generate_request(self, request):
        self.calls.append(request)
        usage = None if self.unknown else dict(input_tokens=20, output_tokens=10, total_tokens=30, cached_input_tokens=5)
        self.last_response = dict(usage=usage)
        if self.fail:
            raise RuntimeError('synthetic transport failure')
        system = request.messages[0]['content']
        role = system.split('You are ')[1].split('.')[0].split(',')[0]
        value = dict(public_content=f'{role} public', private_content={'Solver': 'private'},
                     q_vector='need', k_vector='offer')
        if role == 'Manager':
            value.update(private_content={}, is_complete=False, next_goal='Check again')
        if role in {'Solver', 'Developer'}:
            answer = ('    return 6\n' if role == 'Developer' else 'A' if 'uppercase choice' in system else '6')
            value['answer'] = answer
        return MethodCompletion(json.dumps(value), usage, 'wrong-model' if self.mismatch else poc.MODEL,
                                'synthetic-request-id', 'length' if self.truncated else 'stop', False, None, .01)

    def close(self):
        self.closed = True


def request():
    return StageRequest('gsm8k/fixture', 0, 'worker', 'Solver', 'You are Solver.', 'question')


def test_staged_responses_replay_after_local_failure_without_regeneration(tmp_path, settings):
    backend = Backend()
    caller = Caller(tmp_path, settings, backend, call_limit=12)
    class FailingEncoder:
        def encode(self, texts):
            raise RuntimeError('simulated crash before local embedding commit')
    with pytest.raises(RuntimeError):
        run_task(task(), caller, FailingEncoder(), rounds=2, checkpoint=caller.checkpoint)
    assert len(backend.calls) == 3
    caller = Caller(tmp_path, settings, backend, call_limit=12)
    result = run_task(task(), caller, Encoder(), rounds=2, checkpoint=caller.checkpoint)
    assert len(backend.calls) == 8
    caller.result(task(), result)
    replay = Caller(tmp_path, settings, None, call_limit=12)
    class ForbiddenEncoder:
        def encode(self, texts):
            pytest.fail('Local work regenerated during replay')
    again = run_task(task(), replay, ForbiddenEncoder(), rounds=2, checkpoint=replay.checkpoint)
    assert again == result
    state = replay.ledger.inspect()
    assert state['physical_calls'] == 8
    assert state['known_tokens']['input_tokens'] == 160
    assert state['known_cost_nano_usd'] == 8 * (15 * 150 + 5 * 75 + 10 * 600)
    assert not state['reserved_exposure_nano_usd']


@pytest.mark.parametrize('flag', ['unknown', 'mismatch', 'fail'])
def test_failure_or_uncertain_evidence_never_automatically_reissues(tmp_path, settings, flag):
    backend = Backend()
    setattr(backend, flag, True)
    caller = Caller(tmp_path, settings, backend, call_limit=12)
    with pytest.raises(RuntimeError):
        caller.call(request())
    restored = Caller(tmp_path, settings, backend, call_limit=12)
    with pytest.raises(RuntimeError):
        restored.call(request())
    assert len(backend.calls) == 1
    assert restored.ledger.inspect()['physical_calls'] == 1
    if flag == 'unknown':
        assert restored.ledger.inspect()['reserved_exposure_nano_usd'] > 0


def test_truncation_saved_and_classified_without_an_extra_call(tmp_path, settings):
    from src.methods.dytopo.schemas import ProtocolError
    backend = Backend()
    backend.truncated = True
    caller = Caller(tmp_path, settings, backend, call_limit=1)
    with pytest.raises(ProtocolError):
        caller.call(request())
    with pytest.raises(ProtocolError):
        caller.call(request())
    assert len(backend.calls) == 1


def test_budget_context_and_call_limits_precede_dispatch(tmp_path, settings):
    backend = Backend()
    small = dict(settings, budget_nano_usd=1)
    with pytest.raises(RuntimeError, match='budget'):
        Caller(tmp_path / 'budget', small, backend, call_limit=1).call(request())
    with pytest.raises(RuntimeError, match='context'):
        Caller(tmp_path / 'context', dict(settings, max_context_tokens=10), backend, call_limit=1).call(request())
    with pytest.raises(RuntimeError, match='ceiling'):
        Caller(tmp_path / 'calls', settings, backend, call_limit=0).call(request())
    assert not backend.calls


def test_torn_and_tampered_journal_are_rejected(tmp_path, settings):
    backend = Backend()
    caller = Caller(tmp_path, settings, backend, call_limit=2)
    caller.call(request())
    path = tmp_path / 'calls.jsonl'
    original = path.read_bytes()
    path.write_bytes(original[:-1])
    with pytest.raises(ValueError):
        Caller(tmp_path, settings, backend, call_limit=2)
    path.write_bytes(original.replace(b'Solver', b'SolveX'))
    with pytest.raises(ValueError):
        Caller(tmp_path, settings, backend, call_limit=2)


@pytest.fixture
def prepared(tmp_path):
    destination = tmp_path / 'plan'
    plan.prepare(poc.ROOT / 'configs/dytopo.yaml', destination, '10')
    return destination


def test_actual_frozen_cohort_and_nominal_caps(prepared):
    manifest, items, refs = plan.check(prepared)
    assert len(items) == len(refs) == manifest['selected_count'] == 282
    assert manifest['nominal_call_cap'] == 11600 and manifest['smoke_call_cap'] == 500
    assert manifest['cohort_plan_id'] == plan.PINNED_COHORT
    assert all('reference' not in vars(task_) for task_ in [task()])


def test_authorization_fails_before_any_provider_or_encoder(prepared, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('Client created without authorization')
    with pytest.raises(ValueError, match='authorization'):
        study.run(prepared, tmp_path / 'run', backend_factory=forbidden, encoder_factory=forbidden)
    with pytest.raises(ValueError, match='funded'):
        study.authorize(prepared, tmp_path / 'run_approval.json')


def test_complete_bounded_synthetic_smoke_resume_score_report(prepared, tmp_path, monkeypatch):
    # No network, no actual provider or model inference. Real 282-question membership is imported read-only.
    monkeypatch.setattr('src.method_execution.time.sleep', lambda _: None)
    monkeypatch.setattr(study, 'preflight', lambda _: None)
    root = tmp_path / 'run'
    approval = tmp_path / 'smoke_approval.json'
    study.authorize(prepared, approval, funding_confirmed=True)
    backend = Backend()
    result = study.run(prepared, root, authorization_file=approval,
                       backend_factory=lambda **_: backend, encoder_factory=lambda *_: Encoder())
    assert len(backend.calls) == result['physical_calls'] == 500 and backend.closed
    assert sum(b['completed'] for b in result['benchmarks'].values()) == 12
    assert not result['smoke_ready']
    def forbidden(*args, **kwargs):
        pytest.fail('Completed smoke regenerated')
    resumed = study.run(prepared, root, authorization_file=approval, resume=True,
                        backend_factory=forbidden, encoder_factory=forbidden)
    assert resumed['physical_calls'] == 500
    class Evaluator:
        def __init__(self, cfg): self.cfg = cfg
        def evaluate(self, task_, prediction):
            import hashlib
            manifest, items, refs = plan.check(prepared)
            item = next(i for i in items if refs[i['key']] == task_['task_id'])
            return dict(passed=True, status='passed', task_id=task_['task_id'],
                        program_sha256=hashlib.sha256((item['question'] + prediction).encode()).hexdigest(),
                        environment=dict(settings=self.cfg, evaluator_source_sha256=manifest['evaluator_source_sha256']))
    monkeypatch.setattr(study, 'ContainerEvaluator', Evaluator)
    monkeypatch.setattr(study, 'evaluator_tasks', lambda *_: {f'HumanEval/{i}': {'task_id': f'HumanEval/{i}'} for i in range(164)})
    scored = study.score(prepared, root)
    assert scored['smoke_ready'] and scored['smoke_has_cross_round_delivery']
    assert sum(b['scored'] for b in scored['benchmarks'].values()) == 12
    assert study.score(prepared, root) == scored
    remaining = tmp_path / 'remaining_approval.json'
    study.authorize(prepared, remaining, funding_confirmed=True, stage='remaining', run_output=root)
    assert read_json(remaining)['smoke_report_sha256']


def test_known_failure_explicit_stage_retry_retains_both_costs(tmp_path, settings):
    backend = Backend()
    backend.fail = True
    caller = Caller(tmp_path, settings, backend, call_limit=3)
    with pytest.raises(RuntimeError):
        caller.call(request())
    backend.fail = False
    slot = 'gsm8k/fixture/round/0/worker/Solver'
    retry = Caller(tmp_path, settings, backend, call_limit=3, retry_slots=[slot])
    assert json.loads(retry.call(request()))['answer'] == '6'
    state = retry.ledger.inspect()
    assert state['physical_calls'] == 2 and len(state['attempts']) == 2
    assert state['known_cost_nano_usd'] == 2 * (15 * 150 + 5 * 75 + 10 * 600)


def test_structured_openai_transport_preserves_roles_and_json_without_sdk_retries(monkeypatch):
    from src.openai_client import OpenAILLM
    import openai
    calls = []
    usage = SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=5))
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(model=poc.MODEL, usage=usage, _request_id='synthetic', choices=[
            SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='{}', refusal=None))])
    monkeypatch.setattr(openai, 'OpenAI', lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None))
    provider = OpenAILLM(api_key='synthetic-key')
    provider.generate_messages([dict(role='system', content='Return JSON'), dict(role='user', content='Question')],
                               json_object=True)
    assert calls[0]['response_format'] == dict(type='json_object')
    assert calls[0]['messages'][0]['role'] == 'system'
    assert calls[0]['store'] is False and calls[0]['n'] == 1
    assert provider.last_response['usage']['cached_input_tokens'] == 5


def test_plan_rejects_changed_source_and_cohort(prepared, monkeypatch):
    with monkeypatch.context() as scoped:
        scoped.setattr(plan, 'source_identity', lambda: 'changed-source')
        with pytest.raises(ValueError, match='source/dependencies'):
            plan.check(prepared)
    path = prepared / 'cohort/questions.jsonl'
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='cohort file changed'):
        plan.check(prepared, current=False)
