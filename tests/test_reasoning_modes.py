"""Offline fixtures for prompt contracts, durable sampled execution and scoring."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys

import pytest
import yaml

from experiments import reasoning_modes as cli
from src import reasoning_modes as rm
from src import single_agent_poc as poc
from src.agents import Agent
from src.llm_client import Completion


@pytest.fixture
def cohort(tmp_path):
    """A complete frozen cohort contract, with synthetic public questions only."""
    root = tmp_path / 'historical'
    root.mkdir()
    cfg = poc.configuration(poc.ROOT / 'configs/gpt4o_mini_single_agent_poc.yaml')
    cfg['minimum_request_interval_seconds'] = 0
    items, refs, prompts = [], [], []
    for name, count in rm.COUNTS.items():
        for index in range(count):
            key = f'{name}/{index}'
            question = (f'def task_{index}():\n    """Return six."""\n' if name == 'humaneval' else
                        f'Synthetic question {name} {index}: what is 3 + 3?')
            fmt = poc.FORMATS[name]
            style = 'concise_option_v2' if fmt == 'option' else 'default'
            labels = 'ABCD' if name == 'mmlu' else 'ABCDE'
            item = dict(key=key, benchmark=name, question=question, answer_format=fmt,
                        prompt_style=style, option_labels=labels, split='validation',
                        item_id=f'{name}:{index}', provenance={'source': 'synthetic'})
            prompt = Agent(0, None, answer_format=fmt, prompt_style=style,
                           option_labels=labels).build_prompt(question, ())
            items.append(item)
            refs.append(dict(key=key, reference=key if fmt == 'code' else 'A' if fmt == 'option' else '6'))
            prompts.append(dict(key=key, prompt=prompt, prompt_sha256=poc.object_hash(prompt)))
    for name, rows in zip(poc.PLAN_FILES, (items, refs, prompts)):
        (root / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    evaluator = yaml.safe_load((poc.ROOT / 'configs/humaneval.yaml').read_text())['evaluator']
    from src.code_evaluator import settings, evaluator_source_hash
    plan = dict(schema_version=1, mode=poc.GENERATION_POLICY, config=cfg,
                source_sha256='historical-source-identity', sources={},
                selected_count=282, nominal_calls=282, smoke_keys=['gsm8k/0', 'humaneval/0'],
                evaluator=settings(evaluator), evaluator_source_sha256=evaluator_source_hash(),
                cross_benchmark_question_groups=[])
    plan['files'] = {f: poc.digest(root / f) for f in poc.PLAN_FILES}
    plan['plan_id'] = poc.object_hash(plan)
    poc.write_json(root / 'manifest.json', plan)
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(dict(cohort_plan=str(root), modes=list(rm.MODES), samples=5)))
    return SimpleNamespace(root=root, config=config, items=items, plan=plan)


@pytest.fixture
def study(cohort, tmp_path):
    plan_path = tmp_path / 'plan'
    summary = rm.prepare(cohort.config, plan_path, budget_usd='10.00')
    return SimpleNamespace(path=plan_path, root=tmp_path / 'run', summary=summary)


@pytest.fixture
def backend(monkeypatch):
    state = SimpleNamespace(calls=[], clients=0, closed=0, fail_at=None, unknown_at=None,
                            finishes={}, answers={}, code_pass=True, code_error=False, evaluated=[])
    monkeypatch.setenv('OPENAI_API_KEY', 'synthetic-key')
    class Backend:
        def __init__(self, **kwargs):
            state.clients += 1
            self.last_response = None
        def generate(self, prompt):
            n = len(state.calls)
            state.calls.append(prompt)
            usage = dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4)
            self.last_response = dict(usage=None if n == state.unknown_at else usage,
                                      returned_model=poc.MODEL, finish_reason=state.finishes.get(n, 'stop'),
                                      refusal=False)
            if n == state.fail_at:
                raise RuntimeError('Synthetic transport error')
            if 'function-body' in prompt:
                text = ('Check the required return value.\n```python\n    return 6\n```'
                        if 'Reason step by step' in prompt else '    return 6\n')
            elif 'Final answer: X' in prompt:
                text = 'Final answer: A'
            else:
                text = '#### 6'
            text = state.answers.get(n, text)
            return Completion(text, None if n == state.unknown_at else 10,
                              None if n == state.unknown_at else 5, 0.1)
        def close(self):
            state.closed += 1
    monkeypatch.setattr(poc, 'OpenAILLM', Backend)
    from src import code_evaluator, humaneval_data
    monkeypatch.setattr(code_evaluator, 'preflight', lambda cfg: None)
    monkeypatch.setattr(humaneval_data, 'evaluator_tasks',
                        lambda *args: {f'humaneval/{i}': f'humaneval/{i}' for i in range(32)})
    class Evaluator:
        def __init__(self, settings):
            self.settings = settings
        def evaluate(self, task, prediction):
            state.evaluated.append(prediction)
            if state.code_error:
                return dict(passed=None)
            index = int(task.split('/')[-1])
            question = f'def task_{index}():\n    """Return six."""\n'
            parsed = poc.parse_continuation(question, prediction or '')
            return dict(passed=bool(prediction) and state.code_pass, task_id=task,
                        environment=dict(evaluator_source_sha256=code_evaluator.evaluator_source_hash(),
                                         settings=self.settings),
                        program_sha256=hashlib.sha256((question + (parsed.continuation or '')).encode()).hexdigest())
    monkeypatch.setattr(code_evaluator, 'ContainerEvaluator', Evaluator)
    return state


def approve(study, tmp_path, stage='smoke'):
    dest = tmp_path / f'{stage}_approval.json'
    poc.authorize(study.path, dest, funding_confirmed=True, stage=stage,
                  smoke_reviewed=stage == 'remaining')
    return dest


def test_frozen_prompt_contracts_and_default_call_counts(study, cohort):
    summary = study.summary
    assert summary['nominal_calls'] == 1814
    assert summary['nominal_calls_by_mode'] == dict(vanilla=282, cot=282, self_consistency=1250)
    plan, items, refs, prompts = rm.check_plan(study.path)
    assert plan['cohort_plan_id'] == cohort.plan['plan_id']
    assert (study.path / 'cohort/questions.jsonl').read_bytes() == (cohort.root / 'questions.jsonl').read_bytes()
    cot = {i['original_key']: prompts[i['key']]['prompt'] for i in items if i['reasoning_mode'] == 'cot'}
    for item in items:
        prompt = prompts[item['key']]['prompt']
        if item['reasoning_mode'] == 'vanilla':
            assert 'Reason step by step' not in prompt
            if item['answer_format'] == 'code':
                assert 'fenced python block' in prompt
            else:
                assert 'Do not include an explanation' not in prompt
                assert '####' in prompt or 'Final answer:' in prompt
        else:
            assert 'Reason step by step' in prompt
        if item['reasoning_mode'] == 'self_consistency':
            assert prompt == cot[item['original_key']]
            assert item['benchmark'] != 'humaneval'
    assert len([i for i in items if i['reasoning_mode'] == 'self_consistency']) == 1250


@pytest.mark.parametrize('answers,prediction,status', [
    (['A','A','B','C','D'], 'A', 'resolved'),
    (['A','A','B','B',None], 'A', 'resolved_tie'),
    (['6','7'], '6', 'resolved_tie'),
    ([None]*5, None, 'unresolved_no_valid_answers'),
    (['A', None, None, None, None], 'A', 'resolved'),
    (['6'], '6', 'resolved'),
])
def test_unique_plurality_without_tie_break(answers, prediction, status):
    result = rm.aggregate(answers)
    assert result['prediction'] == prediction and result['status'] == status
    assert result['valid_votes'] + result['invalid_samples'] == len(answers)


def item(fmt='numeric', mode='cot', labels='ABCDE'):
    return dict(answer_format=fmt, reasoning_mode=mode, option_labels=labels,
                question='def answer():\n    """Return six."""\n')


def test_strict_answers_ignore_reasoning_and_normalize():
    a = item()
    for answer in ('6', '6.00', '12/2', '+6'):
        assert rm.parse_response(a, f'Intermediate 99.\n#### {answer}')['prediction'] == '6'
    for text in ('The result is 6', '#### 6\nMore explanation.', '#### 1/0'):
        assert rm.parse_response(a, text)['invalid']
    assert rm.parse_response(a, '1#### 1')['prediction'] == '1'
    assert rm.parse_response(a, '#### 6 or 7')['prediction'] == '7'
    assert rm.parse_response(item('option', labels='ABCD'), 'Checks A and B.\nFinal answer: D')['prediction'] == 'D'
    assert rm.parse_response(item('option', labels='ABCD'), 'Final answer: D.')['prediction'] == 'D'
    assert rm.parse_response(item('option', labels='ABCD'), 'Final answer: E')['invalid']
    assert rm.parse_response(item('option'), 'Final answer: A/B')['prediction'] == 'B'
    assert rm.parse_response(item('option'), '**Final answer: B** (0.26).')['prediction'] == 'B'
    assert rm.parse_response(a, '#### 6', finish_reason='length')['invalid']
    assert rm.parse_response(a, '#### 6', refusal=True)['invalid']


def test_humaneval_reasoning_extraction_preserves_code_only():
    a = item('code')
    text = 'Reason step by step: return the requested constant.\n```python\n    return 6\n```'
    result = rm.parse_response(a, text)
    assert result['prediction'] == '    return 6' and not result['invalid']
    assert result['code_sha256'] == hashlib.sha256(b'    return 6').hexdigest()
    for bad in ('Reasoning without a block', '```python\n    return 6',
                text+'\nMore prose', text+'\n```python\n    return 7\n```',
                '```python\nreturn 6\n```', '```python\n    return (\n```',
                '```python\n\n```'):
        assert rm.parse_response(a, bad)['invalid']
    assert rm.parse_response(item('code', 'vanilla'), '    return 6')['prediction'] == '    return 6'
    assert rm.parse_response(item('code', 'vanilla'), '```python\n    return 6\n```')['prediction'] == '    return 6'
    assert rm.parse_response(item('code', 'vanilla'), text)['invalid']
    with pytest.raises(ValueError, match='deferred'):
        rm.render_prompt(item('code'), 'self_consistency')


def test_configurable_samples_and_new_budget_required(cohort, tmp_path):
    with pytest.raises(ValueError, match='budget'):
        rm.prepare(cohort.config, tmp_path / 'missing')
    with pytest.raises(ValueError, match='reservations'):
        rm.prepare(cohort.config, tmp_path / 'small', budget_usd='0.01')
    with pytest.raises(ValueError, match='only'):
        rm.prepare(cohort.config, tmp_path / 'invalid', modes=['vanilla'], samples=5, budget_usd='10')
    for k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='positive integer'):
            rm.selections(['self_consistency'], k)
    assert rm.prepare(cohort.config, tmp_path/'k1', samples=1, budget_usd='10')['nominal_calls'] == 814
    assert rm.prepare(cohort.config, tmp_path/'vanilla', modes=['vanilla'], budget_usd='10')['nominal_calls'] == 282


def test_smoke_calls_accounting_resume_and_offline_scores(study, backend, tmp_path, monkeypatch):
    approval = approve(study, tmp_path)
    result = poc.run(study.path, study.root, authorization_file=approval)
    assert len(backend.calls) == 9  # One math + one code per single mode, five math SC samples.
    assert backend.evaluated == ['    return 6\n', '    return 6']
    assert result['api_calls'] == 9 and result['known_api_cost_usd'] == '0.000037800'
    assert result['known_provider_tokens'] == dict(input_tokens=90, output_tokens=45, total_tokens=135, cached_input_tokens=36)
    sc = result['modes']['self_consistency']['benchmarks']['gsm8k']
    assert sc['correct'] == sc['scored'] == 1 and sc['accuracy'] == 1/50 and sc['provisional']
    assert not result['modes']['self_consistency']['benchmarks']['humaneval']['applicable']
    state = poc.inspect_run(study.root)
    assert len(state['aggregates']) == 1
    assert all(e['parsed']['extractor_version'] == rm.EXTRACTOR for e in state['responses'].values())
    for mode in rm.MODES:
        assert result['modes'][mode]['shared_five_benchmark_comparison']['planned'] == 250
    monkeypatch.delenv('OPENAI_API_KEY')
    monkeypatch.setattr(poc, 'OpenAILLM', lambda **kwargs: pytest.fail('Completed/offline path created provider'))
    poc.run(study.path, study.root, resume=True)
    poc.score(study.path, study.root)
    assert poc.report(study.root)['api_calls'] == 9
    cli.save_report(tmp_path / 'report', result)
    assert 'self_consistency' in (tmp_path/'report.md').read_text()
    assert json.loads((tmp_path/'report.json').read_text())['api_calls'] == 9


@pytest.mark.parametrize('answers,status,correct', [
    (['#### 6','#### 6','#### 7','#### 7','invalid'], 'resolved_tie', 1),
    (['#### 7','#### 7','#### 8','#### 8','invalid'], 'resolved_tie', 0),
    (['invalid']*5, 'unresolved_no_valid_answers', 0)])
def test_tied_sc_picks_one_answer_and_scores_it(study, backend, tmp_path, answers, status, correct):
    backend.answers = dict(enumerate(answers, start=4))
    result = poc.run(study.path, study.root, authorization_file=approve(study, tmp_path))
    row = result['modes']['self_consistency']['benchmarks']['gsm8k']
    assert row['correct'] == correct and row['incorrect'] == 1 - correct
    state = poc.inspect_run(study.root)
    assert state['aggregates']['gsm8k/0']['status'] == status
    assert (state['aggregates']['gsm8k/0']['prediction'] is None) == (status == 'unresolved_no_valid_answers')


def test_transport_failure_keeps_slot_pending_and_recovery_cost(study, backend, tmp_path):
    approval = approve(study, tmp_path)
    backend.fail_at = 5
    with pytest.raises(RuntimeError, match='halted'):
        poc.run(study.path, study.root, authorization_file=approval)
    state = poc.inspect_run(study.root)
    assert not state['aggregates']
    failed = [key for key, status in state['states'].items() if status == 'failed']
    assert len(failed) == 1
    with pytest.raises(ValueError, match='restart-item'):
        poc.run(study.path, study.root, authorization_file=approval, resume=True)
    backend.fail_at = None
    result = poc.run(study.path, study.root, authorization_file=approval, resume=True, restart_items=failed)
    assert result['api_calls'] == 10 and result['failed_requests'] == 1
    assert result['known_api_cost_usd'] == '0.000042000'
    assert result['modes']['self_consistency']['benchmarks']['gsm8k']['scored'] == 1


def test_unknown_usage_retains_reservation_and_halts(study, backend, tmp_path):
    approval = approve(study, tmp_path)
    backend.unknown_at = 4
    with pytest.raises(RuntimeError, match='usage/model'):
        poc.run(study.path, study.root, authorization_file=approval)
    result = poc.report(study.root)
    assert result['api_calls'] == 5 and result['total_inference_cost_usd'] is None
    assert result['unknown_usage_attempts'] == 1
    assert float(result['unresolved_maximum_cost_usd']) > 0
    with pytest.raises(ValueError, match='unknown usage'):
        poc.run(study.path, study.root, authorization_file=approval, resume=True)
    assert len(backend.calls) == 5


def test_evaluator_failure_recovers_without_generation(study, backend, tmp_path):
    backend.code_error = True
    with pytest.raises(RuntimeError, match='Offline scoring stopped'):
        poc.run(study.path, study.root, authorization_file=approve(study, tmp_path))
    assert len(backend.calls) == 9
    backend.code_error = False
    result = poc.score(study.path, study.root)
    assert len(backend.calls) == 9
    assert result['modes']['cot']['benchmarks']['humaneval']['scored'] == 1


def resign(root):
    manifest = poc.read_json(root / 'manifest.json')
    manifest['files'] = {f: poc.digest(root / f) for f in manifest['files']}
    manifest['plan_id'] = poc.object_hash({k: v for k, v in manifest.items() if k != 'plan_id'})
    (root / 'manifest.json').write_text(json.dumps(manifest))


def test_prompt_tampering_rejected_before_provider(study, backend, tmp_path):
    prompts = poc.read_rows(study.path/'prompts.jsonl')
    prompts[-1]['prompt'] += 'Use a different strategy.'
    (study.path/'prompts.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in prompts))
    resign(study.path)
    with pytest.raises(ValueError, match='contracts'):
        poc.run(study.path, study.root)
    assert backend.clients == 0


def test_changed_k_cannot_resume_existing_execution(study, backend, tmp_path):
    poc.run(study.path, study.root, authorization_file=approve(study, tmp_path))
    manifest = poc.read_json(study.path / 'manifest.json')
    manifest['samples'] = 3
    (study.path / 'manifest.json').write_text(json.dumps(manifest))
    resign(study.path)
    with pytest.raises(ValueError, match='contracts'):
        poc.run(study.path, study.root, resume=True)
    assert len(backend.calls) == 9


@pytest.mark.parametrize('started', [False, True])
def test_crash_reservation_and_dispatch_hold_exposure_until_explicit_recovery(study, backend, tmp_path, started):
    plan, items, _, prompts = rm.check_plan(study.path)
    study.root.mkdir()
    shutil.copytree(study.path, study.root/'plan')
    poc.write_json(study.root/'execution.json', dict(schema_version=rm.SCHEMA, mode=rm.POLICY, plan_id=plan['plan_id']))
    key = plan['smoke_keys'][0]
    poc._event(study.root, plan, 'reserved', key=key, attempt_id='interrupted', previous_attempt_id=None,
               reservation_nano_usd=prompts[key]['maximum_cost_nano_usd'])
    if started:
        poc._event(study.root, plan, 'request_started', key=key, attempt_id='interrupted',
                   prompt_sha256=prompts[key]['prompt_sha256'])
    state = poc.inspect_run(study.root)
    assert state['states'][key] == 'ambiguous' and state['unknown_usage_attempts'] == 1
    assert state['unresolved_reservation_nano_usd'] == prompts[key]['maximum_cost_nano_usd']
    with pytest.raises(ValueError, match='restart-item'):
        poc.run(study.path, study.root, resume=True)
    result = poc.run(study.path, study.root, resume=True, restart_items=[key],
                     authorization_file=approve(study, tmp_path))
    assert len(backend.calls) == 9
    assert result['api_calls'] == 9 + int(started)
    assert result['unknown_usage_attempts'] == 1 and result['total_inference_cost_usd'] is None
    assert result['physical_reserved_attempts'] == 10


def test_durable_aggregation_survives_interrupted_score_commit(study, backend, tmp_path, monkeypatch):
    original = poc.append_jsonl
    def interrupted(path, row):
        original(path, row)
        if path.name == 'aggregates.jsonl':
            raise KeyboardInterrupt('Synthetic crash after aggregate commit')
    monkeypatch.setattr(poc, 'append_jsonl', interrupted)
    with pytest.raises(KeyboardInterrupt):
        poc.run(study.path, study.root, authorization_file=approve(study, tmp_path))
    monkeypatch.setattr(poc, 'append_jsonl', original)
    assert len(poc.inspect_run(study.root)['aggregates']) == 1
    poc.run(study.path, study.root, resume=True)
    assert len(backend.calls) == 9
    assert len(poc.read_rows(study.root/'aggregates.jsonl')) == 1


def test_private_reference_changes_never_change_rendered_prompts(cohort):
    _, _, _, before = rm._build(cohort.root, list(rm.MODES), 5, '10')
    references = poc.read_rows(cohort.root/'references.jsonl')
    for row in references:
        row['reference'] = 'PRIVATE_REFERENCE_AND_HIDDEN_TEST_SENTINEL'
    (cohort.root/'references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in references))
    resign(cohort.root)
    _, _, after_refs, after = rm._build(cohort.root, list(rm.MODES), 5, '10')
    assert before == after
    assert all(r['reference'] == 'PRIVATE_REFERENCE_AND_HIDDEN_TEST_SENTINEL' for r in after_refs)
    assert all('PRIVATE_REFERENCE_AND_HIDDEN_TEST_SENTINEL' not in p['prompt'] for p in after)


def test_offline_paths_never_load_credentials(cohort, tmp_path, monkeypatch):
    monkeypatch.setattr(poc, 'OpenAILLM', lambda **kwargs: pytest.fail('Offline path initialized provider'))
    import dotenv
    monkeypatch.setattr(dotenv, 'dotenv_values', lambda **kwargs: pytest.fail('Offline path read .env'))
    path = tmp_path/'no_credentials'
    rm.prepare(cohort.config, path, budget_usd='10')
    rm.check_plan(path)
    with pytest.raises(ValueError, match='No access authorization'):
        poc.run(path, tmp_path/'no_run')
    assert not (tmp_path/'no_run').exists()


def test_local_dispatch_failure_does_not_reuse_previous_usage(study, backend, tmp_path, monkeypatch):
    original = poc._event
    starts = 0
    def fail_local_dispatch(root, plan, kind, **fields):
        nonlocal starts
        if kind == 'request_started':
            starts += 1
            if starts == 2:
                raise OSError('Synthetic local failure before durable dispatch')
        return original(root, plan, kind, **fields)
    monkeypatch.setattr(poc, '_event', fail_local_dispatch)
    approval = approve(study, tmp_path)
    with pytest.raises(RuntimeError, match='halted'):
        poc.run(study.path, study.root, authorization_file=approval)
    state = poc.inspect_run(study.root)
    undispatched = [a for a in state['attempts'].values() if a['state'] == 'request_not_dispatched']
    assert len(backend.calls) == 1 and len(undispatched) == 1
    assert undispatched[0]['outcome']['usage'] is None
    result = poc.report(study.root)
    assert result['known_api_cost_usd'] == poc.dollars(state['known_cost_nano_usd']) == '0.000004200'
    assert result['api_calls'] == 1 and result['unknown_usage_attempts'] == 0
    # Old/stale metadata on an undispatched attempt must also be ignored by
    # reporting, consistently with the execution ledger's no-dispatch rule.
    undispatched[0]['outcome']['usage'] = dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4)
    assert rm.accounting(state, state['items'])['known_api_cost_usd'] == '0.000004200'
    failed = [k for k, status in state['states'].items() if status == 'failed']
    result = poc.run(study.path, study.root, resume=True, authorization_file=approval, restart_items=failed)
    assert result['api_calls'] == 9 and len(backend.calls) == 9


def test_aggregation_tampering_is_detected(study, backend, tmp_path):
    poc.run(study.path, study.root, authorization_file=approve(study, tmp_path))
    rows = poc.read_rows(study.root/'aggregates.jsonl')
    rows[0]['prediction'] = '999'
    (study.root/'aggregates.jsonl').write_text(json.dumps(rows[0])+'\n')
    with pytest.raises(ValueError, match='aggregation'):
        poc.report(study.root)


def test_cli_rejects_samples_without_sc(cohort, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['reasoning', 'prepare', '--config', str(cohort.config),
                        '--output', str(tmp_path/'bad'), '--modes', 'cot', '--samples', '5', '--budget-usd', '10'])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1 and 'only' in capsys.readouterr().err
