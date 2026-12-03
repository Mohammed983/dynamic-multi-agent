"""HumanEval data contracts and generation/evaluation separation; no host code execution."""
import copy
from dataclasses import replace
import gzip
import io
import json
from pathlib import Path
import sys

import pytest
import yaml

from experiments import run_baseline
from experiments.evaluate_humaneval import validate_records, evaluate_records
from src.arithmetic_data import digest
from src.benchmarks import HumanEval, make_benchmark
from src.code_evaluator import ContainerEvaluator, settings
from src.code_journal import CodeJournalBackend
from src.code_support import parse_continuation, code_vote
from src.controllers.heuristic import HeuristicController
from src.controllers.mlp import MLPController, EdgeMLP
from src.experiment_plan import build_plan, write_plan
from src.features import FEATURE_NAMES, FeatureExtractor
from src.humaneval_data import prepare_data, check_preparation, prepared_items, evaluator_tasks, fetch_sources, source_tasks, read_lock
from src.humaneval_reporting import summarize_records, wilson
from src.llm_client import Completion
from src.runner import run_question

PROMPT = 'def increment(x):\n    """Return x plus one."""\n'
BODY = '    return x + 1\n'


class Backend:
    model, simulated = 'fixture-model', False
    def __init__(self, responses=None):
        self.responses = iter(responses) if responses else None
        self.prompts, self.usage_records = [], []
    def validate_free_access(self): pass
    def close(self): pass
    def generate(self, prompt):
        self.prompts.append(prompt)
        self.usage_records.append({'prompt_token_count': 10, 'candidates_token_count': 5})
        return Completion(next(self.responses) if self.responses else BODY, 10, 5, .01)


@pytest.fixture
def sources(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    tasks = [{'task_id': f'HumanEval/{i}', 'prompt': PROMPT.replace('increment', f'increment_{i}'),
              'entry_point': f'increment_{i}', 'canonical_solution': BODY,
              'test': 'def check(candidate):\n    assert candidate(8) == 9\n'} for i in range(6)]
    path = cache / 'HumanEval.jsonl.gz'
    path.write_bytes(gzip.compress(('\n'.join(json.dumps(t) for t in tasks) + '\n').encode()))
    lock = {'schema_version': 1, 'repository': 'openai/human-eval', 'path': 'data/HumanEval.jsonl.gz',
            'revision': 'a' * 40, 'sha256': digest(path), 'count': 6, 'partition_seed': 42,
            'split_counts': {'train': 3, 'validation': 1, 'test': 2}}
    lock_path = tmp_path / 'source.yaml'
    lock_path.write_text(yaml.safe_dump(lock))
    return cache, lock_path


@pytest.fixture
def prepared(sources, tmp_path):
    output = tmp_path / 'prepared'
    prepare_data(output, *sources)
    return output


def config():
    cfg = yaml.safe_load((run_baseline.ROOT / 'configs/humaneval.yaml').read_text())
    cfg.update(model='fixture-model', split='test')
    return cfg


@pytest.mark.parametrize('text,extraction,syntax', [
    (BODY, 'extracted', 'valid'), ('```python\n' + BODY + '```', 'extracted', 'valid'),
    ('', 'empty_output', 'not_checked'), ('def increment(x):\n    return x + 1', 'not_a_body_continuation', 'not_checked'),
    ('Explanation\n```python\n' + BODY + '```', 'ambiguous_output', 'not_checked'),
    ('```python\n' + BODY + '```\n```python\n' + BODY + '```', 'ambiguous_output', 'not_checked'),
    ('    return (', 'extracted', 'invalid'), ('    return x\ndef increment(x):\n    return 1', 'redefined_entry_point', 'not_checked'),
])
def test_completion_contract(text, extraction, syntax):
    result = parse_continuation(PROMPT, text)
    assert (result.extraction_status, result.syntax_status) == (extraction, syntax)
    assert bool(result.structural_key) == (syntax == 'valid')


def test_ast_is_static_conservative_and_tie_deterministic(tmp_path):
    marker = tmp_path / 'must-not-exist'
    malicious = f'    return __import__("pathlib").Path({str(marker)!r}).write_text("oops")\n'
    assert parse_continuation(PROMPT, malicious).syntax_status == 'valid'
    assert not marker.exists()
    assert parse_continuation(PROMPT, BODY).structural_key == parse_continuation(PROMPT, '    return x+1 # comment\n').structural_key
    assert parse_continuation(PROMPT, BODY).structural_key != parse_continuation(PROMPT, '    return 1 + x\n').structural_key
    assert code_vote(['b', 'a', None]) == 'a' and code_vote([None]) is None


def test_preparation_private_fields_frozen_membership_and_adapter(prepared):
    manifest = check_preparation(prepared)
    assert manifest['counts']['humaneval'] == {'train': 3, 'validation': 1, 'test': 2}
    all_ids = []
    for split in ('train', 'validation', 'test'):
        public = prepared_items(prepared, split=split)
        private = evaluator_tasks(prepared, split)
        all_ids.extend(i.item_id for i in public)
        assert {i.item_id for i in public} == set(private)
        for item in public:
            assert item.question == private[item.item_id]['prompt']
            assert item.reference == item.item_id and 'check(candidate)' not in item.question
            assert not {'test', 'canonical_solution'} & item.provenance.keys()
    assert len(set(all_ids)) == 6
    adapter = make_benchmark({'benchmark': 'humaneval', 'prepared_data': prepared})
    assert isinstance(adapter, HumanEval) and adapter.answer_format == 'code'
    assert adapter.load('train', 1, 9) == adapter.load('train', 3, 9)[:1]
    with pytest.raises(RuntimeError): adapter.evaluate(BODY, all_ids[0])
    with pytest.raises(ValueError): adapter.load_all('dev')
    with pytest.raises(ValueError): prepare_data(prepared)


def test_hash_rewrite_does_not_hide_source_mapping_tamper(prepared):
    path = prepared / 'humaneval_test_questions.jsonl'
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    rows[0]['question'] += '# changed'
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    with pytest.raises(ValueError, match='hash mismatch'): check_preparation(prepared)
    manifest_path = prepared / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files'][path.name] = digest(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='locked source mapping'): check_preparation(prepared)


def test_explicit_membership_controls_order_and_preserves_legacy_preparation(sources, prepared, tmp_path):
    cache, original = sources
    legacy_hash = digest(prepared/'manifest.json')
    lock = yaml.safe_load(original.read_text())
    lock.update(split_policy='explicit_task_membership_v2', split_membership={
        'train':['HumanEval/5','HumanEval/4','HumanEval/3'],
        'validation':['HumanEval/2'], 'test':['HumanEval/1','HumanEval/0']})
    path = tmp_path/'explicit.yaml'
    path.write_text(yaml.safe_dump(lock))
    out = tmp_path/'explicit'
    prepare_data(out, cache, path)
    check_preparation(out)
    membership = json.loads((out/'splits.json').read_text())
    assert membership['policy'] == 'explicit_task_membership_v2'
    assert membership['membership'] == lock['split_membership']
    check_preparation(prepared)
    assert digest(prepared/'manifest.json') == legacy_hash
    lock['split_membership']['test'][0] = 'HumanEval/5'
    path.write_text(yaml.safe_dump(lock))
    with pytest.raises(ValueError, match='unique task IDs'):
        read_lock(path)
    lock['split_membership']['test'][0] = 'HumanEval/99'
    path.write_text(yaml.safe_dump(lock))
    with pytest.raises(ValueError, match='source task IDs'):
        prepare_data(tmp_path/'unknown', cache, path)
    assert not (tmp_path/'unknown').exists()


def test_active_humaneval_split_counts_and_development_exclusion():
    from src.humaneval_data import SOURCE_LOCK
    lock = read_lock(SOURCE_LOCK)
    assert lock['split_counts'] == dict(train=60,validation=24,test=80)
    assert not set(lock['split_membership']['test']) & set(
        lock['split_provenance']['excluded_test_development_ids'])
    assert {i for ids in lock['split_membership'].values() for i in ids} == {
        f'HumanEval/{i}' for i in range(164)}


def test_checksum_and_fetch(sources, monkeypatch):
    path = sources[0] / 'HumanEval.jsonl.gz'
    original = path.read_bytes()
    monkeypatch.setattr('src.humaneval_data.urlopen', lambda *a, **k: pytest.fail('Unexpected network'))
    assert fetch_sources(*sources) == {'source': 'verified_cached'}
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum'): source_tasks(*sources)
    monkeypatch.setattr('src.humaneval_data.urlopen', lambda *a, **k: io.BytesIO(b'incorrect'))
    with pytest.raises(ValueError, match='cache not replaced'): fetch_sources(*sources)
    assert path.read_bytes() == b'corrupt'
    monkeypatch.setattr('src.humaneval_data.urlopen', lambda *a, **k: io.BytesIO(original))
    assert fetch_sources(*sources) == {'source': 'downloaded_verified'}


def test_full_split_plan_and_synthesis_budget(prepared):
    cfg = config()
    cfg['limit'] = 40
    plan = build_plan(prepared, cfg)
    assert plan['selected_count'] == 2 and plan['limit'] is None
    assert plan['generation_requests'] == 2 * (4 * 2 + 1) * 3
    assert plan['feature_semantics'] == 'python_ast_v1'
    assert plan['synthesis_requests_per_topology'] == 2
    for changes in ({'prompt_style': 'concise_option_v2'}, {'roles_config': 'configs/roles.yaml'}):
        with pytest.raises(ValueError): build_plan(prepared, {**cfg, **changes})


def test_synchronized_runner_synthesis_and_code_features():
    backend = Backend()
    row = run_question(PROMPT, backend, count=4, rounds=2, topology='dynamic',
                       controller=HeuristicController(), answer_format='code')
    assert len(backend.prompts) == 9
    assert row['prediction'] == BODY and row['final_program'] == PROMPT + BODY
    assert row['total_tokens'] == 9 * 15 and row['reasoning_input_tokens'] == 80
    assert row['synthesis']['input_tokens'] == 10
    assert row['feature_semantics'] == 'python_ast_v1'
    assert row['trace'][1]['candidate_features']['feature_semantics'] == 'python_ast_v1'
    assert len(row['trace'][1]['candidate_features']['values'][0]) == len(FEATURE_NAMES) == 12
    final = backend.prompts[-1]
    assert final.index('Agent 0:') < final.index('Agent 3:') and 'check(candidate)' not in final
    assert all('function-body continuation' in p for p in backend.prompts)


def test_code_checkpoint_semantics_guard_before_inference():
    backend = Backend()
    legacy = MLPController(EdgeMLP(), provenance={'validated': True})
    with pytest.raises(ValueError, match='semantics'):
        run_question(PROMPT, backend, answer_format='code', controller=legacy)
    code = MLPController(EdgeMLP(), provenance={'validated': True, 'feature_semantics': 'python_ast_v1'})
    with pytest.raises(ValueError): run_question('q', backend, controller=code)
    assert not backend.prompts


def test_journal_failure_is_durable_and_never_retried(tmp_path):
    class Failing(Backend):
        def generate(self, prompt):
            raise RuntimeError('sensitive provider message')
    path = tmp_path / 'calls.jsonl'
    journal = CodeJournalBackend(Failing(), path, 4, 2)
    journal.start_question('HumanEval/0', 'ring')
    with pytest.raises(RuntimeError): journal.generate('public prompt')
    events = [json.loads(s) for s in path.read_text().splitlines()]
    assert [e['event'] for e in events] == ['request_started', 'call_failed']
    assert 'sensitive' not in path.read_text()
    with pytest.raises(ValueError): CodeJournalBackend(Backend(), path, 4, 2)


@pytest.fixture(params=['empty', 'ring', 'fully_connected', 'heuristic'])
def generations(prepared, tmp_path, monkeypatch, capsys, request):
    plan_path, output = tmp_path / 'plan.json', tmp_path / 'generated.jsonl'
    write_plan(plan_path, prepared, config(), topologies=(request.param,))
    backend = Backend()
    monkeypatch.setattr('src.gemini_client.GeminiLLM', lambda *a, **k: backend)
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr(run_baseline, 'dotenv_values', lambda *a: {})
    monkeypatch.setattr(sys, 'argv', ['test', '--prepared-plan', str(plan_path), '--topology', request.param, '--output', str(output)])
    run_baseline.main()
    capsys.readouterr()
    rows = [json.loads(s) for s in output.read_text().splitlines()]
    assert len(rows) == 2 and len(backend.prompts) == 18
    assert all(r['correct'] is None and 'ground_truth' not in r for r in rows)
    assert all(r['evaluation_status'] == 'pending_isolated_evaluation' for r in rows)
    events = [json.loads(s) for s in output.with_suffix('.calls.jsonl').read_text().splitlines()]
    assert sum(e['event'] == 'call_completed' and e['stage'] == 'synthesis' for e in events) == 2
    return rows, output, plan_path


def test_frozen_record_validation(generations):
    rows, _, plan = generations
    validate_records(rows, plan)
    for mutation in (lambda r: r.update(prediction='    return 8'), lambda r: r.update(question='changed'),
                     lambda r: r['config'].update(rounds=3)):
        changed = copy.deepcopy(rows)
        mutation(changed[0])
        with pytest.raises(ValueError): validate_records(changed, plan)
    with pytest.raises(ValueError): validate_records(rows + rows[:1], plan)


def test_offline_scoring_and_incomplete_accounting(generations, tmp_path, monkeypatch):
    rows, source, plan_path = generations
    class Evaluator:
        def __init__(self, values): self.config = settings(values)
        def evaluate(self, task, continuation):
            import hashlib
            assert 'test' in task and continuation == BODY
            return {'task_id': task['task_id'], 'passed': True, 'status': 'passed',
                    'environment': {'settings': self.config}, 'execution_seconds': .01,
                    'program_sha256': hashlib.sha256((task['prompt'] + continuation).encode()).hexdigest()}
    monkeypatch.setattr('experiments.evaluate_humaneval.ContainerEvaluator', Evaluator)
    output = tmp_path / 'scores.jsonl'
    assert evaluate_records(source, plan_path, output)['provider_calls'] == 0
    scored = [json.loads(s) for s in output.read_text().splitlines()]
    complete = summarize_records(rows, scored, plan_path, generation_hash=digest(source))
    assert complete['pass_at_1_planned'] == 1 and complete['cohort_status'] == 'complete'
    assert complete['total_tokens_successful_questions'] == 270
    partial = summarize_records(rows[:1], scored[:1], plan_path)
    assert partial['pass_at_1_planned'] is None and len(partial['missing_generation_ids']) == 1
    scored[0].update(status='infrastructure_error', passed=None)
    unknown = summarize_records(rows, scored, plan_path)
    assert unknown['scorable_tasks'] == 1 and unknown['pass_at_1_planned'] is None
    scored[0]['passed'] = False
    with pytest.raises(ValueError, match='unknown'): summarize_records(rows, scored, plan_path)
    with pytest.raises(ValueError): evaluate_records(source, plan_path, output)
    assert wilson(0, 0) is None and wilson(0, 50)[1] < .08


def test_limits_and_docker_command_have_no_host_mounts():
    cfg = config()['evaluator']
    evaluator = object.__new__(ContainerEvaluator)
    evaluator.config = settings(cfg)
    command = evaluator.command('fixture')
    for flag in ('--network=none', '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges', '--pull=never'):
        assert flag in command
    assert '--mount' not in command and '-v' not in command and '--privileged' not in command
    for changes in ({'image': 'python:latest'}, {'context': 'ssh://remote'}, {'timeout': -1}, {'output_limit': True}, {'outer_timeout': 2}):
        with pytest.raises(ValueError): settings({**cfg, **changes})


def test_missing_runtime_never_falls_back_to_host(monkeypatch):
    monkeypatch.setattr('src.code_evaluator.docker_json', lambda *a: (_ for _ in ()).throw(RuntimeError('runtime absent')))
    with pytest.raises(RuntimeError, match='absent'): ContainerEvaluator(config()['evaluator'])


def test_training_refuses_mixed_feature_meanings():
    from src.training import EdgeTrainingExample, train_controller
    example = EdgeTrainingExample('train-1', 'train', (0, 1), (0.,) * 12, 1, (), 0,
                                  'experiment', 'snapshot', 'without', 'with')
    changed = replace(example, item_id='train-2', utility=0, feature_semantics='python_ast_v1')
    with pytest.raises(ValueError, match='Do not mix'): train_controller([example, changed], epochs=1)


@pytest.mark.parametrize('failure,stdout,returncode,reason', [
    ('timeout', '', -9, 'container_timeout'),
    (None, 'not json', 0, 'worker_protocol_error'),
    (None, '{"passed": false, "status": "passed"}', 0, 'worker_protocol_error'),
    (None, '', 125, 'worker_protocol_error'),
])
def test_container_infrastructure_outcomes_remain_unknown(monkeypatch, failure, stdout, returncode, reason):
    from types import SimpleNamespace
    monkeypatch.setattr('src.code_evaluator.preflight', lambda values: {'settings': values})
    monkeypatch.setattr('src.code_evaluator.run_bounded', lambda *a: {
        'failure': failure, 'stdout': stdout, 'returncode': returncode, 'latency': .1})
    cleanup = []
    def remove(command, **kwargs):
        cleanup.append(command)
        return SimpleNamespace(returncode=0, stderr='')
    monkeypatch.setattr('src.code_evaluator.subprocess.run', remove)
    evaluator = ContainerEvaluator(config()['evaluator'])
    result = evaluator.evaluate({'task_id': 'synthetic', 'prompt': PROMPT, 'entry_point': 'increment',
                                 'test': 'def check(c): assert c(1) == 2'}, BODY)
    assert result['passed'] is None and result['status'] == 'infrastructure_error' and result['reason'] == reason
    assert cleanup[0][-3:-1] == ['rm', '-f']


def test_invalid_code_never_counts_as_agreement():
    from src.agents import Response
    invalid = tuple(Response(i, 1, '    return (', None, 10, 5, .01) for i in range(4))
    features = FeatureExtractor().extract((invalid,), answer_format='code')
    assert all(not any(row[:8]) for row in features.values)
    valid = parse_continuation(PROMPT, BODY).structural_key
    current = tuple(replace(r, round=2, answer=valid, text=BODY) for r in invalid)
    later = FeatureExtractor().extract((invalid, current), answer_format='code')
    assert all(list(row[:5]) == [1.] * 5 and row[7] == 0 for row in later.values)


def test_bounded_transport_stops_trusted_noisy_or_stalled_processes():
    from src.bounded_process import run_bounded
    noisy = run_bounded([sys.executable, '-c', 'print("x" * 100000)'], b'', 2., 1024)
    assert noisy['failure'] == 'output_limit' and len(noisy['stdout']) <= 1024
    stalled = run_bounded([sys.executable, '-c', 'import time; time.sleep(5)'], b'', .1, 1024)
    assert stalled['failure'] == 'timeout' and stalled['latency'] < 2


def test_cli_report_includes_partial_call_costs(generations, tmp_path, monkeypatch, capsys):
    from experiments import summarize_humaneval
    rows, source, plan = generations
    journal = [json.loads(s) for s in source.with_suffix('.calls.jsonl').read_text().splitlines()]
    report = summarize_records(rows, [], plan, calls=journal)
    assert report['journal_completed_calls'] == 18
    assert report['journal_completed_input_tokens'] == 180
    assert report['inference_slots_left_started'] == 0
    assert report['cohort_status'] == 'partial_or_unknown'
    scores, output = tmp_path / 'scores.jsonl', tmp_path / 'report.json'
    scores.write_text('')
    monkeypatch.setattr(sys, 'argv', ['test', str(source), str(scores), '--plan', str(plan), '--output', str(output)])
    summarize_humaneval.main()
    capsys.readouterr()
    assert json.loads(output.read_text())['source_files'][str(source.resolve())] == digest(source)
    with pytest.raises(ValueError, match='repeats'): summarize_records(rows, [], plan, calls=journal + journal[:1])
