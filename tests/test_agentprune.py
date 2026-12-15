import json
from pathlib import Path
import pytest
import torch
from src.methods.agentprune.config import Config, BENCHMARKS
from src.methods.agentprune.graph import Graph
from src.methods.agentprune.executor import execute
from src.methods.agentprune.artifacts import identity, read, verified, write
from src.methods.agentprune.ledger import Ledger
from src.methods.agentprune.runtime import FixtureBackend, authorize
from src.methods.agentprune import study


LIMITS = dict(budget_nano_usd=10**11, max_calls=1000, setup_budget_nano_usd=10**11,
              setup_max_calls=500, evaluation_budget_nano_usd=10**11, evaluation_max_calls=500)
PRICING = dict(input=150, cached=75, output=600)


class Evaluator:
    def evaluate(self, task, text):
        return dict(passed=bool(text and 'return None' in text), status='passed')


@pytest.fixture
def frozen(tmp_path):
    cfg = Config(agents=4, reasoning_rounds=2, code_rounds=2, iterations=2, batch_size=1, training_questions=1)
    public, training, refs, tasks = [], [], {}, {}
    for name in BENCHMARKS:
        question = 'def target():\n    """validation"""\n' if name == 'humaneval' else f'{name} validation question'
        setup_question = 'def target():\n    """training"""\n' if name == 'humaneval' else f'{name} training question'
        reference = 'HumanEval/1' if name == 'humaneval' else 'A' if name in ('mmlu', 'aqua_rat') else '0'
        public.append(dict(key=name+'/val', question=question, benchmark=name, split='validation'))
        refs[name+'/val'] = reference
        training.append(dict(key=name+'/train', question=setup_question, benchmark=name, split='train',
                             reference='HumanEval/2' if name == 'humaneval' else reference))
        if name == 'humaneval':
            tasks = {'HumanEval/1': dict(prompt=question), 'HumanEval/2': dict(prompt=setup_question)}
    root = tmp_path/'study'
    study.freeze(root, cfg, public, refs, training, tasks, list(refs), LIMITS, provenance={}, fixture=True)
    return root


def test_spatial_and_temporal_message_identity():
    cfg = Config(agents=4, reasoning_rounds=2, inference_policy='retained')
    graph = Graph(cfg)
    seen = {}
    def generate(key, prompt):
        seen[key] = prompt
        return key
    item = dict(benchmark='gsm8k', question='Public question')
    result, _ = execute(graph, item, generate, identity='test')
    first, second = result['trace']
    assert first['temporal'] == []
    assert (0, 1) in first['spatial']
    assert (1, 0) not in first['spatial']
    assert first['calls'][1]['spatial'][0]['output'] == 'test/round/0/agent/0'
    assert all('round/0/' in m['output'] for call in second['calls'] for m in call['temporal'])
    assert len(second['temporal']) == 16  # Includes temporal self-memory.
    assert len(seen) == 9


def test_pruned_messages_never_delivered():
    graph = Graph(Config(agents=4, inference_policy='retained'), [0]*16, [0]*16)
    result, _ = execute(graph, dict(benchmark='mmlu', question='Question'), lambda k, p: 'ANSWER: A', identity='empty')
    assert all(not call['spatial'] and not call['temporal'] for row in result['trace'] for call in row['calls'])


def test_masks_rounding_and_immutable_candidates():
    graph = Graph(Config(agents=4, pruning_rate=0))
    graph.prune()
    assert graph.spatial_mask.sum() == 11  # Released-code min-one behavior at zero.
    assert graph.temporal_mask.sum() == 15
    for _ in range(20):
        graph.prune()
    assert not graph.spatial_mask.any() and not graph.temporal_mask.any()
    with pytest.raises(ValueError):
        Graph(Config(agents=4), [1]*16)
    bad = graph.state()
    bad['spatial_logits'][0] = float('nan')
    with pytest.raises(ValueError):
        graph.load(bad)


def test_train_evaluate_score_replay_and_dense(frozen):
    backend = FixtureBackend()
    study.train(frozen, backend, evaluator=Evaluator())
    learned_hashes = {p.name: p.read_bytes() for p in frozen.glob('learned_*.json')}
    study.evaluate(frozen, backend, evaluator=Evaluator())
    book_before = (frozen/'calls.jsonl').read_bytes()
    study.evaluate(frozen, backend, evaluator=Evaluator())
    study.train(frozen, backend, evaluator=Evaluator())
    assert (frozen/'calls.jsonl').read_bytes() == book_before
    assert study.score(frozen, evaluator=Evaluator())['new_scores'] == 6
    assert study.score(frozen, evaluator=Evaluator())['new_scores'] == 0
    assert learned_hashes == {p.name: p.read_bytes() for p in frozen.glob('learned_*.json')}
    study.evaluate(frozen, backend, arm='dense', evaluator=Evaluator())
    study.score(frozen, evaluator=Evaluator())
    report = study.report(frozen)
    assert all(r['correct'] == 1 for r in report['benchmarks'].values())
    assert report['simulated'] and report['accounting']['setup']['calls'] > 0
    assert report['accounting']['evaluation']['calls'] == 108
    assert set(report['setup_timing_by_benchmark']) == set(BENCHMARKS)
    assert report['cost_comparison'] is None  # Synthetic cost is not break-even evidence.
    with pytest.raises(ValueError, match='Fixture'):
        authorize(frozen, frozen/'authorization.json', stage='setup', arm='pruned', funding_confirmed=True, rates_confirmed=True)


def test_preflight_is_offline_and_oracle_skip_is_explicit(frozen, monkeypatch):
    def prohibited(*args, **kwargs):
        raise AssertionError('Offline preflight must not initialize evaluator/provider.')
    monkeypatch.setattr(study, '_evaluator', prohibited)
    before = {p.name: p.read_bytes() for p in frozen.iterdir()}
    result = study.preflight(frozen)
    assert result['source_oracle']['status'] == 'skipped'
    assert result['evaluator']['status'] == 'not_checked'
    assert result['logical_call_bounds'] == dict(setup=108, evaluation_both_arms=108, smoke_both_arms=108,
                                               evaluation_planned_arms=108, smoke_planned_arms=108)
    assert result['api_ready'] is False
    assert {p.name: p.read_bytes() for p in frozen.iterdir()} == before
    assert study.preflight(frozen, check_evaluator=True)['evaluator']['status'] == 'blocked'


def test_live_freeze_rejects_historical_train_now_in_active_test(frozen, tmp_path):
    from src.humaneval_data import read_lock
    plan, cfg, public, private = study.load(frozen)
    for item in private['training']:
        if item['benchmark'] == 'humaneval':
            item['reference'] = read_lock()['split_membership']['test'][0]
    with pytest.raises(ValueError, match='active v2 training'):
        study.freeze(tmp_path/'live', cfg, public, private['references'], private['training'],
                     private['tasks'], plan['smoke_keys'], LIMITS, provenance={})
    assert not (tmp_path/'live').exists()


def test_preflight_probes_are_valid_body_continuations(frozen, monkeypatch):
    from src.code_support import parse_continuation
    class ProbeEvaluator:
        environment = {'isolated': 'test-only'}
        def evaluate(self, task, text):
            assert parse_continuation(task['prompt'], text).syntax_status == 'valid'
            passed = 'return value' in text
            return dict(passed=passed, status='passed' if passed else 'assertion_failure')
    monkeypatch.setattr(study, '_evaluator', lambda _: ProbeEvaluator())
    result = study.preflight(frozen, check_evaluator=True)
    assert result['evaluator']['status'] == 'passed'
    assert result['evaluator']['probes'] == dict(correct='passed', incorrect='assertion_failure')


def test_all_learned_graphs_validated_before_evaluation_dispatch(frozen):
    from src.methods.agentprune.artifacts import seal
    study.train(frozen, FixtureBackend(), evaluator=Evaluator())
    path = frozen/'learned_humaneval.json'
    bank = verified(read(path))
    bank['graph']['spatial_logits'][0] = 'invalid'
    write(path, seal(bank))
    before = (frozen/'calls.jsonl').read_bytes()
    with pytest.raises((ValueError, TypeError)):
        study.evaluate(frozen, FixtureBackend(), evaluator=Evaluator())
    assert (frozen/'calls.jsonl').read_bytes() == before


def test_evaluator_failure_blocks_entire_code_stage_before_spending(frozen, monkeypatch):
    def unavailable(*args):
        raise RuntimeError('isolated runtime unavailable')
    monkeypatch.setattr(study, '_evaluator', unavailable)
    with pytest.raises(RuntimeError, match='runtime unavailable'):
        study.train(frozen, FixtureBackend())
    assert not (frozen/'calls.jsonl').exists()
    study.train(frozen, FixtureBackend(), evaluator=Evaluator())
    before = (frozen/'calls.jsonl').read_bytes()
    with pytest.raises(RuntimeError, match='runtime unavailable'):
        study.evaluate(frozen, FixtureBackend())
    assert (frozen/'calls.jsonl').read_bytes() == before


def test_controlled_profile_enforces_minimum_pacing():
    with pytest.raises(ValueError, match='five-second'):
        Config(minimum_interval_seconds=4.9)
    assert Config(minimum_interval_seconds=6).minimum_interval_seconds == 6


def test_pruned_only_validation_smoke_scope_and_resume(frozen, tmp_path):
    from dataclasses import replace
    plan, cfg, public, private = study.load(frozen)
    cfg = replace(cfg, study_purpose='validation_smoke', evaluation_arms=['pruned'])
    root = tmp_path/'single_arm'
    # Include a remaining stage so the complete workflow exercises the smoke gate.
    study.freeze(root, cfg, public, private['references'], private['training'], private['tasks'],
                 [public[0]['key']], LIMITS, provenance={}, fixture=True)
    study.train(root, FixtureBackend(), evaluator=Evaluator())
    before = (root/'calls.jsonl').read_bytes()
    with pytest.raises(ValueError, match='outside the frozen study scope'):
        study.evaluate(root, FixtureBackend(), arm='dense', evaluator=Evaluator())
    assert (root/'calls.jsonl').read_bytes() == before
    with pytest.raises(ValueError, match='outside the frozen study scope'):
        authorize(root, root/'dense_approval.json', stage='smoke', arm='dense',
                  funding_confirmed=True, rates_confirmed=True)
    study.evaluate(root, FixtureBackend(), evaluator=Evaluator())
    study.score(root, evaluator=Evaluator())
    study.evaluate(root, FixtureBackend(), stage='remaining', evaluator=Evaluator())
    study.score(root, evaluator=Evaluator())
    before = (root/'calls.jsonl').read_bytes()
    for stage in ('smoke', 'remaining'):
        study.evaluate(root, FixtureBackend(), stage=stage, evaluator=Evaluator())
    assert (root/'calls.jsonl').read_bytes() == before
    result = study.report(root)
    assert set(result['evaluation_by_arm']) == {'pruned'}
    assert set(result['benchmarks']) == {f'pruned/{name}' for name in BENCHMARKS}
    assert all(row['scored'] == row['planned'] for row in result['benchmarks'].values())
    assert result['paired_outcomes'] == {} and result['cost_comparison'] is None
    bounds = study.preflight(root)['logical_call_bounds']
    assert bounds['evaluation_planned_arms'] == 54 and bounds['smoke_planned_arms'] == 9


@pytest.mark.parametrize('arms', [[], ['pruned', 'pruned'], ['unknown']])
def test_invalid_evaluation_arms_rejected(arms):
    with pytest.raises(ValueError):
        Config(study_purpose='validation_smoke', evaluation_arms=arms)


def test_choice_v2_training_reward_and_offline_score_use_same_contract(frozen, tmp_path):
    from dataclasses import replace
    from src.methods.agentprune.answers import COSMETIC
    plan, config, public, private = study.load(frozen)
    config = replace(config, answer_contract=COSMETIC, study_purpose='validation_smoke', evaluation_arms=('pruned',))
    root = tmp_path/'choice_v2'
    study.freeze(root, config, public, private['references'], private['training'], private['tasks'],
                 plan['smoke_keys'], LIMITS, provenance={}, fixture=True)
    class CosmeticBackend(FixtureBackend):
        def generate(self, prompt):
            if 'controlled_no_tools_flattened_choice_v2' in prompt:
                from src.llm_client import Completion
                text = '**ANSWER: A (12)**'
                return Completion(text, len(prompt.encode()), len(text), 0.)
            return super().generate(prompt)
    study.train(root, CosmeticBackend(), evaluator=Evaluator())
    for name in ('aqua_rat', 'mmlu'):
        bank = verified(read(root/f'learned_{name}.json'))
        assert all(h['utilities'] == [1.] for h in bank['history'])
    study.evaluate(root, CosmeticBackend(), evaluator=Evaluator())
    study.score(root, evaluator=Evaluator())
    report = study.report(root)
    assert all(v['correct'] == 1 and v['invalid'] == 0 for v in report['benchmarks'].values())


def test_journal_replay_and_unknown_usage(tmp_path):
    class Backend(FixtureBackend):
        simulated = False
        last_response = dict(usage=None, returned_model='fake')
        model = 'fake'
    book = Ledger(tmp_path, 'binding', LIMITS, PRICING, 2048, simulated=False)
    with pytest.raises(RuntimeError, match='preserved'):
        book.generate('a', 'prompt', 'setup', Backend())
    assert book.summary()['setup']['held_nano_usd'] > 0
    reopened = Ledger(tmp_path, 'binding', LIMITS, PRICING, 2048, simulated=False)
    with pytest.raises(RuntimeError, match='unresolved usage'):
        reopened.generate('a', 'prompt', 'setup', Backend())
    with pytest.raises(RuntimeError, match='unresolved'):
        reopened.generate('b', 'prompt', 'setup', Backend())
    with pytest.raises(ValueError, match='changed'):
        reopened.generate('a', 'another prompt', 'setup', Backend())


def test_dispatch_failure_never_retried(tmp_path):
    class Broken(FixtureBackend):
        def generate(self, prompt):
            raise TimeoutError()
    book = Ledger(tmp_path, 'binding', LIMITS, PRICING, 2048, simulated=True)
    with pytest.raises(RuntimeError, match='Backend failed'):
        book.generate('a', 'p', 'setup', Broken())
    with pytest.raises(RuntimeError, match='automatic retry'):
        book.generate('a', 'p', 'setup', FixtureBackend())
    assert book.summary()['setup']['calls'] == 1


def test_budget_guard_and_corrupt_journal(tmp_path):
    book = Ledger(tmp_path, 'binding', dict(LIMITS, budget_nano_usd=1), PRICING, 2048, simulated=True)
    with pytest.raises(RuntimeError, match='cap'):
        book.generate('a', 'p', 'setup', FixtureBackend())
    assert not book.path.exists()
    book.path.write_bytes(b'{')
    with pytest.raises(ValueError, match='Partial'):
        Ledger(tmp_path, 'binding', LIMITS, PRICING, 2048, simulated=True)


def test_cohort_and_artifact_tampering(frozen):
    public = read(frozen/'public.json')
    public[0]['question'] = 'changed'
    (frozen/'public.json').write_text(json.dumps(public))
    with pytest.raises(ValueError, match='changed'):
        study.load(frozen)


def test_option_scoring_and_hidden_fields():
    item = dict(benchmark='mmlu', question='Pick A-D')
    assert not study.score_answer(item, 'ANSWER: E', 'A')['correct']
    assert study.score_answer(item, 'ANSWER: A', 'A')['correct']
    assert study.score_answer(item, 'ANSWER: A', 'A', invalid=True)['invalid']
    graph = Graph(Config(agents=4))
    prompts = []
    execute(graph, dict(item, reference='SECRET', test='HIDDEN'), lambda k,p: prompts.append(p) or 'A', identity='privacy')
    assert all('SECRET' not in p and 'HIDDEN' not in p for p in prompts)


def test_reference_checkout_if_available():
    import os
    path = os.environ.get('AGENTPRUNE_REFERENCE_ROOT')
    if not path:
        pytest.skip('Set AGENTPRUNE_REFERENCE_ROOT to the reviewed official checkout.')
    from src.methods.agentprune.reference import verify_reference
    assert verify_reference(path)['cases'] == 108


def test_training_interruption_replays_committed_calls(frozen, tmp_path):
    import shutil
    copy = tmp_path/'uninterrupted'
    shutil.copytree(frozen, copy)
    class Interrupt(FixtureBackend):
        def __init__(self):
            self.count = 0
        def generate(self, prompt):
            self.count += 1
            if self.count == 7:
                raise TimeoutError()
            return super().generate(prompt)
    with pytest.raises(RuntimeError, match='Backend failed'):
        study.train(frozen, Interrupt(), evaluator=Evaluator())
    plan, config, _, _ = study.load(frozen)
    book = study.ledger(frozen, plan, config, True)
    failed = [key for key, call in book.calls.items() if call['failure']]
    assert len(failed) == 1
    held = book.summary()['setup']['held_nano_usd']
    study.recover(frozen, failed)
    study.train(frozen, FixtureBackend(), evaluator=Evaluator())
    study.train(copy, FixtureBackend(), evaluator=Evaluator())
    for name in BENCHMARKS:
        resumed, fresh = (verified(read(p/f'learned_{name}.json')) for p in (frozen, copy))
        for key in ('graph', 'history', 'optimizer'):
            assert resumed[key] == fresh[key]
    book = study.ledger(frozen, plan, config, True)
    fresh_book = study.ledger(copy, plan, config, True)
    assert book.summary()['setup']['calls'] == fresh_book.summary()['setup']['calls'] + 1
    assert book.summary()['setup']['held_nano_usd'] == held
    # Restarted failed call is archived and still counted after reopening.
    assert len(book.archived) == 1


def test_offline_rescore_after_evaluator_failure(frozen):
    study.train(frozen, FixtureBackend(), evaluator=Evaluator())
    study.evaluate(frozen, FixtureBackend(), evaluator=Evaluator())
    before = (frozen/'calls.jsonl').read_bytes()
    class Unavailable(Evaluator):
        def evaluate(self, task, text):
            return dict(passed=None, status='infrastructure_error')
    with pytest.raises(RuntimeError, match='infrastructure'):
        study.score(frozen, evaluator=Unavailable())
    assert study.score(frozen, evaluator=Evaluator())['new_scores'] >= 1
    assert (frozen/'calls.jsonl').read_bytes() == before


def test_setup_evaluation_overlap_rejected(frozen, tmp_path):
    plan, config, public, private = study.load(frozen)
    private['training'][0]['question'] = public[0]['question']
    with pytest.raises(ValueError, match='leakage'):
        study.freeze(tmp_path/'bad', config, public, private['references'], private['training'], private['tasks'],
                     plan['smoke_keys'], LIMITS, provenance={}, fixture=True)


def test_study_model_and_source_guards(frozen):
    for values in (dict(profile='paper'), dict(agents=3), dict(model='gpt-4o'), dict(inference_policy='invented')):
        with pytest.raises(ValueError):
            Config(**values)
    # A different runtime is not silently accepted even if file integrity is valid.
    from src.methods.agentprune.artifacts import seal
    value = verified(read(frozen/'study.json'))
    value['source_sha256'] = '0'*64
    write(frozen/'study.json', seal(value))
    with pytest.raises(ValueError, match='Executable'):
        study.load(frozen)


def test_smoke_attempt_cap_includes_recovered_failures(tmp_path):
    class Broken(FixtureBackend):
        def generate(self, prompt):
            raise TimeoutError()
    book = Ledger(tmp_path, 'binding', LIMITS, PRICING, 2048, simulated=True)
    with pytest.raises(RuntimeError, match='Backend failed'):
        book.generate('smoke/a', 'p', 'evaluation', Broken(), stage_limit=(['smoke/'], 1))
    book.restart('smoke/a')
    with pytest.raises(RuntimeError, match='smoke physical-attempt cap'):
        book.generate('smoke/a', 'p', 'evaluation', FixtureBackend(), stage_limit=(['smoke/'], 1))
    assert book.summary()['evaluation']['calls'] == 1


def test_remaining_requires_scored_smoke_and_committed_answers_cannot_restart(frozen):
    study.train(frozen, FixtureBackend(), evaluator=Evaluator())
    with pytest.raises(ValueError, match='complete smoke'):
        study.evaluate(frozen, FixtureBackend(), stage='remaining', evaluator=Evaluator())
    study.evaluate(frozen, FixtureBackend(), evaluator=Evaluator())
    plan, config, _, _ = study.load(frozen)
    book = study.ledger(frozen, plan, config, True)
    completed = next(iter(book.calls))
    with pytest.raises(ValueError, match='exact failed'):
        study.recover(frozen, [completed])


def test_cached_cost_and_provider_identity(tmp_path):
    class Provider(FixtureBackend):
        simulated = False
        model = 'frozen'
        last_response = dict(usage=dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4),
                             returned_model='different', finish_reason='stop')
    book = Ledger(tmp_path, 'binding', LIMITS, PRICING, 2048, simulated=False)
    with pytest.raises(RuntimeError, match='preserved'):
        book.generate('a', 'p', 'setup', Provider())
    assert book.summary()['setup']['known_nano_usd'] == 6*150+4*75+5*600
    with pytest.raises(RuntimeError, match='unresolved usage/identity'):
        book.generate('a', 'p', 'setup', Provider())


def test_missing_usage_final_answer_can_be_committed_without_more_requests(frozen):
    from src.methods.agentprune.artifacts import seal
    study.train(frozen, FixtureBackend(), evaluator=Evaluator())
    class LoseFinalUsage(FixtureBackend):
        simulated = False
        model = 'frozen'
        def generate(self, prompt):
            response = super().generate(prompt)
            self.last_response = dict(usage=None if 'Final decision maker' in prompt else
                                      dict(input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                                           total_tokens=response.input_tokens+response.output_tokens, cached_input_tokens=0),
                                      returned_model=self.model, finish_reason='stop')
            return response
    # Rebind fixture evidence to the injected provider mode strictly for this unit test.
    (frozen/'calls.jsonl').unlink()
    for path in frozen.glob('learned_*.json'):
        value = verified(read(path)); value['simulated'] = False
        write(path, seal(value))
    with pytest.raises(RuntimeError, match='preserved'):
        study.evaluate(frozen, LoseFinalUsage(), evaluator=Evaluator())
    prior = (frozen/'calls.jsonl').read_bytes()
    with pytest.raises(RuntimeError, match='unresolved'):
        study.evaluate(frozen, LoseFinalUsage(), evaluator=Evaluator())
    assert (frozen/'calls.jsonl').read_bytes() == prior
    assert len(list(frozen.glob('result_*.json'))) == 1
    assert study.score(frozen, evaluator=Evaluator())['new_scores'] == 1
    assert study.report(frozen)['accounting']['evaluation']['unknown_usage'] == 1
