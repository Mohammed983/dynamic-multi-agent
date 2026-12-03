from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import openai
import pytest

from src.arithmetic_data import ROOT
from src.methods.dysco import plan, study, reporting
from src.methods.dysco.execution import Backend, artifact
from src.method_protocol import MethodRequest
from src.paired_execution import writer


@pytest.fixture
def prepared(tmp_path):
    path = tmp_path/'plan'
    plan.prepare(ROOT/'configs/dysco.yaml', path, budget_usd='5')
    return path


def test_exact_historical_cohort_and_support(prepared):
    value, items, refs = plan.check(prepared)
    assert len(items) == 282 and len(refs) == 282
    assert Counter(i['benchmark'] for i in items) == dict(gsm8k=50, aqua_rat=50, multi_arith=50, svamp=50, mmlu=50, humaneval=32)
    assert len(value['smoke_keys']) == 10
    assert value['maximum_calls'] == 19500 and value['smoke_maximum_calls'] == 780
    assert value['choices']['message_cost'] == 'min_1_utf8_bytes_div_4_div_cost_scale'
    assert value['provider_calls_made'] == 0 and value['reproduction'] is False
    with (prepared/'cohort/questions.jsonl').open('a') as f: f.write('\n')
    with pytest.raises(ValueError, match='cohort file mismatch'): plan.check(prepared)


def test_prepare_budget_error_has_no_partial_plan(tmp_path):
    with pytest.raises(ValueError):
        plan.prepare(ROOT/'configs/dysco.yaml', tmp_path/'bad', budget_usd='nan')
    assert not (tmp_path/'bad').exists()


def test_v2_plan_remains_inspectable_but_generation_requires_v3(tmp_path,monkeypatch):
    from src.methods.dysco import prompts
    path=tmp_path/'v2'
    with monkeypatch.context() as patch:
        patch.setattr(plan,'CHOICES',dict(plan.CHOICES,prompts=prompts.HISTORICAL_VERSIONS[-1]))
        plan.prepare(ROOT/'configs/dysco.yaml',path,budget_usd='1')
    assert plan.check(path,current=False)[0]['choices']['prompts'].endswith('_v2')
    with pytest.raises(ValueError,match='prompt protocol changed'):
        plan.check(path)


def test_legacy_prompt_plan_can_be_reported_but_not_resumed_as_current(tmp_path, monkeypatch):
    from src.methods.dysco import prompts
    old = tmp_path/'old-plan'
    root = tmp_path/'old-run'
    with monkeypatch.context() as patch:
        patch.setattr(plan, 'CHOICES', dict(plan.CHOICES, prompts=prompts.LEGACY_VERSION))
        plan.prepare(ROOT/'configs/dysco.yaml', old, budget_usd='5')
        study.run(old, root, fixture_backend=study.ConsensusFixture())
    from src.arithmetic_data import digest
    before = {name:digest(root/name) for name in ('calls.jsonl','plan/manifest.json')}
    monkeypatch.setattr(study, 'Backend', lambda **kw: pytest.fail('Legacy plan constructed provider'))
    assert plan.check(old, current=False)[0]['choices']['prompts'] == prompts.LEGACY_VERSION
    assert study.report(root)['simulated_dispatches'] == 300
    assert study.score(root)['simulated_dispatches'] == 300
    with pytest.raises(ValueError, match='prompt protocol changed'):
        study.run(old, root, resume=True)
    assert before == {name:digest(root/name) for name in before}


def test_full_fixed_smoke_offline_and_keyless_resume(prepared, tmp_path, monkeypatch):
    root = tmp_path/'run'
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(study, 'Backend', lambda **kw: pytest.fail('Live provider construction'))
    result = study.run(prepared, root, fixture_backend=study.ConsensusFixture())
    assert result['physical_api_calls'] == 0 and result['simulated_dispatches'] == 300
    assert result['known_tokens']['total_tokens'] > 0
    assert result['held_reservation_nano_usd'] == 0 and result['unknown_usage_attempts'] == 0
    assert sum(r['known_cost_nano_usd'] for r in result['benchmarks'].values()) == result['known_cost_nano_usd']
    for name in ('gsm8k','aqua_rat','multi_arith','svamp','mmlu'):
        row = result['benchmarks'][name]
        assert row['scored'] == 2 and row['simulated_dispatches'] == 60
        assert row['provisional'] and row['missing'] == 48
    human = result['benchmarks']['humaneval']
    assert human['unsupported'] == 32 and human['scored'] == 0 and human['missing'] == 0
    assert human['accuracy'] is None and human['simulated_dispatches'] == 0
    assert result['timing']['unclosed_sessions'] == 0
    rerun = study.run(prepared, root, resume=True, fixture_backend=study.ConsensusFixture())
    assert rerun['simulated_dispatches'] == 300 and rerun['known_tokens'] == result['known_tokens']
    assert study.score(root)['simulated_dispatches'] == 300
    # Offline and live identities cannot be mixed, even for completed resume.
    with pytest.raises(ValueError, match='execution identity'):
        study.run(prepared, root, resume=True)
    assert not (root/'writer.lock').exists()


def test_no_authorization_no_artifacts_or_provider(prepared, tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'Backend', lambda **kw: pytest.fail('provider initialized'))
    with pytest.raises(ValueError, match='authorization'):
        study.run(prepared, tmp_path/'run')
    assert not (tmp_path/'run').exists()
    with pytest.raises(ValueError, match='Confirm funding'):
        study.authorize(prepared, tmp_path/'approval.json')
    with pytest.raises(ValueError, match='Confirm funding'):
        study.authorize(prepared, tmp_path/'approval.json', funding_confirmed=True, stage='remaining')


def test_returned_invalid_answer_is_terminal_not_retry(prepared, tmp_path):
    class Invalid(study.ConsensusFixture):
        def generate_request(self, request):
            result = super().generate_request(request)
            from dataclasses import replace
            return replace(result, text='Final Answer: uncertain\nKey Reasoning: Number 12.\nConfidence: 0.8')
    root = tmp_path/'run'
    result = study.run(prepared, root, fixture_backend=Invalid())
    assert result['simulated_dispatches'] == 10
    assert all(result['benchmarks'][n]['outcomes'] == {'invalid':2} for n in ('gsm8k','aqua_rat','multi_arith','svamp','mmlu'))
    assert study.run(prepared, root, resume=True, fixture_backend=study.ConsensusFixture())['simulated_dispatches'] == 10


def test_failed_known_usage_explicit_recovery_does_not_reset_spend(prepared, tmp_path):
    class Failed(study.ConsensusFixture):
        def generate_request(self, request):
            self.last_response = dict(usage=dict(input_tokens=10, output_tokens=2,total_tokens=12,cached_input_tokens=4))
            raise RuntimeError('Synthetic transport failure')
    root = tmp_path/'run'
    with pytest.raises(RuntimeError, match='request failed'):
        study.run(prepared, root, fixture_backend=Failed())
    before = study.report(root)
    assert before['simulated_dispatches'] == 1 and before['known_cost_nano_usd'] == 2400
    with pytest.raises(ValueError, match='restart slots'):
        study.run(prepared, root, resume=True, fixture_backend=study.ConsensusFixture())
    after = study.run(prepared, root, resume=True, fixture_backend=study.ConsensusFixture(), restart_slots=before['failed_slots'])
    assert after['simulated_dispatches'] == 301 and after['known_cost_nano_usd'] > 2400
    assert not after['failed_slots']


def test_unknown_usage_failure_cannot_be_retried(prepared, tmp_path):
    class Unknown(study.ConsensusFixture):
        def generate_request(self, request): raise RuntimeError('Unknown billable outcome')
    root = tmp_path/'run'
    with pytest.raises(RuntimeError): study.run(prepared, root, fixture_backend=Unknown())
    before = study.report(root)
    assert before['held_reservation_nano_usd'] > 0 and before['unknown_usage_attempts'] == 1
    with pytest.raises(RuntimeError, match='ambiguous'):
        study.run(prepared, root, resume=True, fixture_backend=study.ConsensusFixture(), restart_slots=before['failed_slots'])
    assert study.report(root)['simulated_dispatches'] == 1


def test_exclusive_lock(prepared, tmp_path):
    root = tmp_path/'run'
    with writer(root):
        with pytest.raises(FileExistsError):
            with writer(root): pass


def test_sdk_adapter_preserves_single_user_prompt_and_shared_settings(monkeypatch):
    calls = []
    response = SimpleNamespace(model='gpt-4o-mini-2024-07-18', _request_id='fixture-id',
        usage=SimpleNamespace(prompt_tokens=10,completion_tokens=3,total_tokens=13,
                              prompt_tokens_details=SimpleNamespace(cached_tokens=4)),
        choices=[SimpleNamespace(message=SimpleNamespace(content='fixture response',refusal=None),finish_reason='stop')])
    def factory(**kwargs):
        assert kwargs['max_retries'] == 0 and kwargs['base_url'] == 'https://api.openai.com/v1'
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: calls.append(kw) or deepcopy(response))), close=lambda: None)
    monkeypatch.setattr(openai, 'OpenAI', factory)
    backend = Backend(api_key='fixture-key',temperature=1,max_output_tokens=2048,timeout=60)
    value = backend.generate_request(MethodRequest((dict(role='user',content='fixture prompt'),),0))
    assert calls == [dict(model='gpt-4o-mini-2024-07-18',messages=[dict(role='user',content='fixture prompt')],
                          n=1,temperature=1,max_completion_tokens=2048,stream=False,store=False)]
    assert value.usage['cached_input_tokens'] == 4 and value.request_id == 'fixture-id'
    backend.close()


def test_reference_data_is_absent_from_method_boundary():
    from src.method_protocol import TaskView
    item = dict(key='gsm8k/q',benchmark='gsm8k',question='public',answer_format='numeric',option_labels='ABCDE',
                reference='SECRET_REFERENCE_CANARY',hidden_tests='SECRET_TEST_CANARY',provenance={'solution':'SECRET_SOLUTION'})
    task = TaskView.from_item(item)
    from src.methods.dysco import prompts
    from src.methods.dysco.policy import State
    outputs = [prompts.solve(task), prompts.critique(task,State(0,'6','reason',.8,.5),State(1,'7','reason',.7,.5)),
               prompts.revise(task,State(0,'6','reason',.8,.5),[]), prompts.verifier(task,State(0,'6','reason',.8,.5))]
    assert not any('SECRET_' in str(o.messages) for o in outputs)
    item['reference'] = 'DIFFERENT_CANARY'
    assert TaskView.from_item(item) == task


def test_scoring_failure_preserves_answers_for_offline_recovery(prepared, tmp_path, monkeypatch):
    original = study.exact_match
    def broken(*args): raise RuntimeError('Synthetic evaluator failure')
    monkeypatch.setattr(study, 'exact_match', broken)
    root = tmp_path/'run'
    with pytest.raises(RuntimeError, match='evaluator failure'):
        study.run(prepared, root, fixture_backend=study.ConsensusFixture())
    assert study.report(root)['simulated_dispatches'] == 300
    monkeypatch.setattr(study, 'exact_match', original)
    monkeypatch.setattr(study, 'Backend', lambda **kw: pytest.fail('Scoring created provider'))
    report = study.score(root)
    assert report['simulated_dispatches'] == 300
    assert sum(b['scored'] for b in report['benchmarks'].values()) == 10


def test_method_budget_accounts_for_all_stage_inputs_and_outputs(prepared):
    result = reporting.budget(prepared)
    smoke, full = result['stages']['smoke'], result['stages']['full']
    assert smoke['maximum_attempts'] == 780 and full['maximum_attempts'] == 19500
    assert smoke['maximum_output_tokens'] == 1597440
    assert full['maximum_output_tokens'] == 39936000
    assert smoke['output_ceiling_cost_nano_usd'] == 958464000
    assert smoke['context_bound_cost_nano_usd'] == 15694848000
    assert full['context_bound_cost_nano_usd'] == 392371200000
    assert not smoke['planned_budget_covers_context_bound']
    assert result['funding_authorized'] is False


def test_verified_resume_retains_journal_proof_and_fixture_cannot_pass_live_gate(prepared, tmp_path, monkeypatch):
    from src.arithmetic_data import digest
    root = tmp_path/'run'
    initial = study.run(prepared, root, fixture_backend=study.ConsensusFixture())
    assert not initial['acceptance']['stages']['smoke']['no_new_generation_resume']
    original = digest(root/'calls.jsonl')
    monkeypatch.setattr(study.ConsensusFixture, 'generate_request', lambda *args: pytest.fail('Resume dispatched'))
    receipt = reporting.verify_resume(root, prepared)
    assert receipt['journal_sha256'] == original == digest(root/'calls.jsonl')
    result = study.report(root)
    assert result['acceptance']['stages']['smoke'] == dict(scored=True, no_new_generation_resume=True)
    assert not result['acceptance']['api_ready']
    assert not result['acceptance']['supported_cohort_complete']
    assert result['acceptance']['accounting_reconciled']
    assert max(result['acceptance']['diagnostics']['critique_word_counts']) <= 120
    assert result['acceptance']['diagnostics']['judge_scores'] == [1.] * 60
    assert reporting.verify_resume(root, prepared) == receipt


def test_resume_verification_rejects_incomplete_stage_without_dispatch(prepared, tmp_path, monkeypatch):
    class Invalid(study.ConsensusFixture):
        def generate_request(self, request):
            raise RuntimeError('incomplete')
    root = tmp_path/'run'
    with pytest.raises(RuntimeError):
        study.run(prepared, root, fixture_backend=Invalid())
    from src.arithmetic_data import digest
    original = digest(root/'calls.jsonl')
    with pytest.raises(ValueError, match='Complete and score'):
        reporting.verify_resume(root, prepared)
    assert digest(root/'calls.jsonl') == original


def test_paired_report_matches_saved_single_agent_and_rejects_foreign_identity(prepared, tmp_path, monkeypatch):
    root = tmp_path/'run'
    study.run(prepared, root, fixture_backend=study.ConsensusFixture())
    result = reporting.compare(root, ROOT/'results/gpt4o_mini_poc_v1/run')
    assert result['simulated'] and not result['performance_comparison_valid']
    assert result['benchmarks']['humaneval']['paired'] == 0
    assert result['benchmarks']['humaneval']['supported'] == 0
    assert result['benchmarks']['humaneval']['single_agent']['scored'] == 32
    for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu'):
        row = result['benchmarks'][name]
        assert row['paired'] == 2 and row['missing_pairs'] == 48
        assert sum(row[k] for k in ('both_correct', 'both_incorrect', 'dysco_only_correct', 'single_only_correct')) == 2
        assert row['single_agent']['physical_api_calls'] >= 50
        assert row['single_agent']['known_tokens']['total_tokens'] > 0
    inspect = reporting.poc.inspect_run
    def foreign(*args, **kwargs):
        value = inspect(*args, **kwargs)
        value['plan']['plan_id'] = 'foreign'
        return value
    monkeypatch.setattr(reporting.poc, 'inspect_run', foreign)
    with pytest.raises(ValueError, match='frozen DySCo cohort'):
        reporting.compare(root, ROOT/'results/gpt4o_mini_poc_v1/run')
