"""Offline end-to-end paired collection and publication/recovery evidence."""
import copy
import json
from pathlib import Path
import pytest
from test_arithmetic import sources, prepared, config
from src.experiment_plan import write_plan
from experiments.prepare_paired import prepare, check
from src.paired_collection import capture, collect, score_pairs, export, inspect, load_export
from src.paired_execution import read_json, publish, reconcile
from src.execution import read_rows
from src.llm_client import Completion


class Backend:
    model, simulated = 'fixture-model', False
    def __init__(self, fail=None):
        self.calls, self.fail, self.last_response = 0, fail, None
    def snapshot_descriptor(self):
        from src.paired_plan import reasoning_descriptor
        return dict(reasoning=reasoning_descriptor(config()), operational={}, provenance={'fixture': True})
    def generate(self, prompt):
        self.calls += 1
        if self.calls == self.fail:
            raise RuntimeError('PRIVATE failure')
        text = '#### 6' if 'Peer messages' in prompt else '#### 7'
        return Completion(text, len(prompt.split()), 3, 0.)


@pytest.fixture
def collection(prepared, tmp_path):
    c = config()
    c.update(rounds=1, max_retries=0, prepared_data=str(prepared))
    path = tmp_path / 'prefix-plan.json'
    write_plan(path, prepared, c, limit=1, topologies=('empty',))
    value = prepare(path, candidates=1, replicates=1)
    publish(tmp_path / 'design.json', value)
    assert check(tmp_path / 'design.json') == value
    return value


def setup_collection(tmp_path, collection):
    source, branches = tmp_path / 'source', tmp_path / 'branches'
    capture(source, collection, Backend)
    return source, branches


def forbidden():
    raise AssertionError('Unexpected provider construction')


def test_end_to_end_resume_score_export(collection, tmp_path):
    source, branches = setup_collection(tmp_path, collection)
    assert inspect(source)['inventory_ready']
    capture(source, collection, forbidden, resume=True)
    collect(branches, source, collection, Backend)
    collect(branches, source, collection, forbidden, resume=True)
    pairs = score_pairs(branches)
    assert len(pairs) == 2
    assert score_pairs(branches) == pairs
    assert all(s == 'labeled' for s in inspect(branches)['pair_states'].values())
    one, two = tmp_path / 'export1', tmp_path / 'export2'
    assert export(branches, one) == export(branches, two)
    for p in one.iterdir():
        assert p.read_bytes() == (two / p.name).read_bytes()
    rows, provenance = load_export(one, evidence_root=branches)
    assert len(rows) == 2 and provenance['evidence_verified']
    assert inspect(branches)['attempted_calls'] == 20
    assert inspect(branches)['unknown_usage_attempts'] == 0
    with pytest.raises(ValueError, match='evidence-root'):
        load_export(one)
    (one / 'COMMITTED.json').unlink()
    with pytest.raises(FileNotFoundError):
        load_export(one, unchecked=True)


@pytest.mark.parametrize('failure_usage', ['absent', 'stale', 'fresh', 'mutated'])
def test_partial_pair_restart_retains_completed_sibling(collection, tmp_path, failure_usage):
    class UsageBackend(Backend):
        def generate(self, prompt):
            if self.calls + 1 == self.fail:
                usage = dict(prompt_token_count=20, candidates_token_count=3,
                             thoughts_token_count=2, cached_content_token_count=4,
                             total_token_count=25)
                if failure_usage == 'fresh':
                    self.last_response = {'usage': usage}
                elif failure_usage == 'mutated':
                    self.last_response['usage'].update(usage)
            completion = super().generate(prompt)
            if failure_usage != 'absent':
                self.last_response = {'usage': dict(prompt_token_count=completion.input_tokens,
                    candidates_token_count=completion.output_tokens,
                    total_token_count=completion.input_tokens + completion.output_tokens)}
            return completion

    source, branches = setup_collection(tmp_path, collection)
    with pytest.raises(RuntimeError):
        collect(branches, source, collection, lambda: UsageBackend(fail=5))
    before = inspect(branches)
    known_failure = failure_usage in {'fresh', 'mutated'}
    assert before['unknown_usage_attempts'] == (0 if known_failure else 1)
    calls = read_rows(branches / 'calls.jsonl')
    failure = calls[-1]
    assert failure['event'] == 'call_failed'
    assert (failure['usage'] is not None) == known_failure
    prefix = inspect(source)['known_tokens']
    def successful_totals(rows):
        completed = [r['completion'] for r in rows if r['event'] == 'call_completed']
        return dict(input_tokens=sum(c['input_tokens'] for c in completed),
                    output_tokens=sum(c['output_tokens'] for c in completed),
                    total_tokens=sum(c['input_tokens'] + c['output_tokens'] for c in completed))
    def expected_totals(rows):
        successes = successful_totals(rows)
        extra = dict(input_tokens=20, output_tokens=5, total_tokens=25)
        return {k: prefix[k] + successes[k] + (extra[k] if known_failure else 0) for k in prefix}
    assert before['known_tokens'] == expected_totals(calls)
    completed = {k for k, s in before['branch_states'].items() if s == 'completed'}
    assert len(completed) == 1
    restart = [k for k, s in before['branch_states'].items() if s == 'failed']
    with pytest.raises(ValueError, match='restart-branch'):
        collect(branches, source, collection, forbidden, resume=True)
    saved = {k: (branches / 'branches' / (k + '.json')).read_bytes() for k in completed}
    collect(branches, source, collection, Backend, resume=True, restart=restart)
    assert all((branches / 'branches' / (k + '.json')).read_bytes() == raw for k, raw in saved.items())
    assert len(score_pairs(branches)) == 2
    after = inspect(branches)
    assert after['attempted_calls'] == 21
    assert after['unknown_usage_attempts'] == before['unknown_usage_attempts']
    assert after['known_tokens'] == expected_totals(read_rows(branches / 'calls.jsonl'))
    assert 'PRIVATE' not in (branches / 'calls.jsonl').read_text()


def test_missing_commit_reconciles_without_provider(collection, tmp_path):
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    path = branches / 'progress.jsonl'
    rows = read_rows(path)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows[:-1]))
    collect(branches, source, collection, forbidden, resume=True)
    assert len(score_pairs(branches)) == 2


def test_result_and_journal_tampering_rejected(collection, tmp_path):
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    path = next((branches / 'branches').glob('*.json'))
    data = read_json(path)
    data['result']['prediction'] = '999'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        inspect(branches)
    with pytest.raises(ValueError):
        collect(branches, source, collection, forbidden, resume=True)


def test_prefix_restart_and_pinned_sources(collection, tmp_path):
    source = tmp_path / 'source'
    with pytest.raises(RuntimeError):
        capture(source, collection, lambda: Backend(fail=3))
    assert not (source / 'inventory.json').exists()
    report = inspect(source)
    restart = list(report['item_statuses'])
    with pytest.raises(ValueError):
        capture(source, collection, forbidden, resume=True)
    capture(source, collection, Backend, resume=True, restart=restart)
    assert inspect(source)['attempted_calls'] == 7
    with pytest.raises(ValueError, match='pinned'):
        capture(source, collection, forbidden, resume=True, restart=restart)


def test_fresh_process_completed_resume_and_export(collection, tmp_path):
    import subprocess
    import sys
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    command = [sys.executable, '-m', 'experiments.run_paired', 'collect', '--plan', str(tmp_path / 'design.json'),
               '--inventory', str(source / 'inventory.json'), '--output', str(branches), '--resume']
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'labeled' in result.stdout
    output = tmp_path / 'fresh-export'
    result = subprocess.run([sys.executable, '-m', 'experiments.export_paired', str(branches), '--output', str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert load_export(output, evidence_root=branches)[1]['evidence_verified']


@pytest.mark.parametrize('with_correct,without_correct', [(True, False), (False, True), (True, True), (False, False)])
def test_all_signed_outcomes(collection, tmp_path, with_correct, without_correct):
    source, branches = setup_collection(tmp_path, collection)
    from src.paired_execution import tasks
    planned = tasks(collection, read_json(source / 'inventory.json'))
    class OutcomeBackend(Backend):
        def generate(self, prompt):
            task = planned[self.calls // 4]
            correct = with_correct if task['side'] == 'with' else without_correct
            self.calls += 1
            return Completion('#### 6' if correct else '#### 9', 4, 2, 0.)
    collect(branches, source, collection, OutcomeBackend)
    pairs = score_pairs(branches)
    assert {p['example']['utility'] for p in pairs.values()} == {int(with_correct) - int(without_correct)}
    assert all(p['example']['features'][7:11] == [0., 0., 0., 0.] for p in pairs.values())


def test_invalid_answers_and_scoring_retry(collection, tmp_path, monkeypatch):
    source, branches = setup_collection(tmp_path, collection)
    class Invalid(Backend):
        def generate(self, prompt):
            self.calls += 1
            return Completion('No answer available', 3, 2, 0.)
    collect(branches, source, collection, Invalid)
    import src.paired_collection as module
    original = module.expected_score
    def failed(*args, **kwargs):
        raise RuntimeError('PRIVATE evaluator detail')
    monkeypatch.setattr(module, 'expected_score', failed)
    with pytest.raises(RuntimeError):
        score_pairs(branches)
    assert not list((branches / 'pairs').glob('*.json'))
    assert 'PRIVATE' not in (branches / 'evaluation_errors.jsonl').read_text()
    monkeypatch.setattr(module, 'expected_score', original)
    assert {p['example']['utility'] for p in score_pairs(branches).values()} == {0}
    assert inspect(branches)['invalid_answers'] == 4


@pytest.mark.parametrize('boundary', ['inventory', 'branch_before', 'branch_after', 'pair', 'export'])
def test_publication_interruption(collection, tmp_path, monkeypatch, boundary):
    import src.paired_collection as module
    import src.paired_execution as execution
    source, branches = tmp_path / 'source', tmp_path / 'branches'
    capture(source, collection, Backend) if boundary != 'inventory' else None
    original = module.publish if boundary in {'inventory', 'pair', 'export'} else execution.publish
    calls = []
    def interrupted(path, value):
        path = Path(path)
        match = ((boundary == 'inventory' and path.name == 'inventory.json') or
                 (boundary.startswith('branch_') and path.parent == branches / 'branches') or
                 (boundary == 'pair' and path.parent.name == 'pairs') or
                 (boundary == 'export' and path.name == 'COMMITTED.json'))
        if match:
            calls.append(path)
        # Final branch interruption can be reconciled with zero generation.
        fail = match and (not boundary.startswith('branch_') or len(calls) == 4)
        if fail and boundary in {'inventory', 'branch_before', 'export'}:
            raise OSError('injected publication interruption')
        original(path, value)
        if fail:
            raise OSError('injected post-publication interruption')
    if boundary == 'inventory':
        monkeypatch.setattr(module, 'publish', interrupted)
        with pytest.raises(OSError):
            capture(source, collection, Backend)
        monkeypatch.setattr(module, 'publish', original)
        capture(source, collection, forbidden, resume=True)
        assert inspect(source)['inventory_ready']
        return
    if boundary.startswith('branch_'):
        monkeypatch.setattr(execution, 'publish', interrupted)
        with pytest.raises(OSError):
            collect(branches, source, collection, Backend)
        monkeypatch.setattr(execution, 'publish', original)
        if boundary == 'branch_before':
            statuses = inspect(branches)['branch_states']
            restart = [k for k, v in statuses.items() if v == 'ambiguous']
            assert len(restart) == 1
            collect(branches, source, collection, Backend, resume=True, restart=restart)
        else:
            collect(branches, source, collection, forbidden, resume=True)
        assert len(score_pairs(branches)) == 2
        return
    collect(branches, source, collection, Backend)
    monkeypatch.setattr(module, 'publish', interrupted)
    if boundary == 'pair':
        with pytest.raises(OSError):
            score_pairs(branches)
        monkeypatch.setattr(module, 'publish', original)
        assert len(score_pairs(branches)) == 2
    else:
        output = tmp_path / 'interrupted-export'
        with pytest.raises(OSError):
            export(branches, output)
        with pytest.raises(FileNotFoundError):
            load_export(output, unchecked=True)


def test_lock_partial_line_and_feature_tamper(collection, tmp_path):
    from src.paired_execution import writer
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    with writer(branches):
        with pytest.raises(FileExistsError):
            collect(branches, source, collection, forbidden, resume=True)
    score_pairs(branches)
    pair_path = next((branches / 'pairs').glob('*.json'))
    pair = read_json(pair_path)
    pair['example']['features'][0] = 0.123
    pair_path.write_text(json.dumps(pair))
    with pytest.raises(ValueError, match='features'):
        inspect(branches)
    with (branches / 'calls.jsonl').open('a') as handle:
        handle.write('{')
    with pytest.raises(ValueError, match='Incomplete'):
        collect(branches, source, collection, forbidden, resume=True)


def test_verified_training_and_checkpoint_provenance(prepared, tmp_path):
    import subprocess
    import sys
    from src.paired_execution import tasks
    from src.controllers.mlp import MLPController
    inputs, evidence = [], []
    for split in ('train', 'validation'):
        c = config()
        c.update(rounds=1, max_retries=0, prepared_data=str(prepared), split=split)
        prefix = tmp_path / (split + '-plan.json')
        write_plan(prefix, prepared, c, limit=1, topologies=('empty',))
        collection = prepare(prefix, candidates=1, replicates=1)
        source, branches = tmp_path / (split + '-source'), tmp_path / (split + '-branches')
        capture(source, collection, Backend)
        planned = tasks(collection, read_json(source / 'inventory.json'))
        first_pair = planned[0]['pair_id']
        class Outcomes(Backend):
            def generate(self, prompt):
                t = planned[self.calls // 4]
                self.calls += 1
                correct = t['side'] == 'with' or t['pair_id'] != first_pair
                return Completion('#### 6' if correct else '#### 7', 5, 2, 0.)
        collect(branches, source, collection, Outcomes)
        bundle = tmp_path / (split + '-bundle')
        export(branches, bundle)
        inputs.append(str(bundle))
        evidence.extend(['--evidence-root', str(branches)])
    checkpoint = tmp_path / 'model.pt'
    result = subprocess.run([sys.executable, '-m', 'experiments.train_controller', *inputs, *evidence,
        '--output', str(checkpoint), '--epochs', '1'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    controller = MLPController.load(checkpoint)
    assert controller.provenance['evidence_verified']
    assert len(controller.provenance['collection_provenance']) == 2
    result = subprocess.run([sys.executable, '-m', 'experiments.train_controller', inputs[0], inputs[0],
        '--evidence-root', evidence[1], '--evidence-root', evidence[1], '--output', str(tmp_path / 'duplicate.pt')], capture_output=True, text=True)
    assert result.returncode != 0 and 'Duplicate pair' in result.stderr


def test_fresh_process_partial_resume(collection, tmp_path):
    import subprocess
    import sys
    source, branches = setup_collection(tmp_path, collection)
    with pytest.raises(RuntimeError):
        collect(branches, source, collection, lambda: Backend(fail=5))
    report = inspect(branches)
    restart = [k for k, v in report['branch_states'].items() if v == 'failed']
    code = "import sys; sys.path.insert(0, 'tests'); from test_paired_collection import Backend; import experiments.run_paired as cli; cli.backend_factory=lambda config: Backend; cli.main()"
    result = subprocess.run([sys.executable, '-c', code, 'collect', '--plan', str(tmp_path / 'design.json'),
        '--inventory', str(source / 'inventory.json'), '--output', str(branches), '--resume', '--restart-branch', restart[0]], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert inspect(branches)['attempted_calls'] == 21
    assert len(score_pairs(branches)) == 2


@pytest.mark.parametrize('event', ['request_started', 'call_completed'])
def test_request_boundary_interruptions(collection, tmp_path, monkeypatch, event):
    import src.code_journal as module
    source, branches = setup_collection(tmp_path, collection)
    original = module.append_jsonl
    def interrupted(path, value):
        original(path, value)
        if value['event'] == event:
            raise KeyboardInterrupt()
    monkeypatch.setattr(module, 'append_jsonl', interrupted)
    with pytest.raises(KeyboardInterrupt):
        collect(branches, source, collection, Backend)
    monkeypatch.setattr(module, 'append_jsonl', original)
    statuses = inspect(branches)['branch_states']
    restart = [k for k, v in statuses.items() if v == 'failed']
    assert len(restart) == 1
    collect(branches, source, collection, Backend, resume=True, restart=restart)
    assert len(score_pairs(branches)) == 2


def test_source_snapshot_publication_interrupt(collection, tmp_path, monkeypatch):
    import src.paired_collection as module
    source = tmp_path / 'source'
    original = module.save_snapshot
    def interrupted(snapshot, path):
        original(snapshot, path)
        raise KeyboardInterrupt()
    monkeypatch.setattr(module, 'save_snapshot', interrupted)
    with pytest.raises(KeyboardInterrupt):
        capture(source, collection, Backend)
    assert len(list((source / 'snapshots').glob('*.json'))) == 1
    assert not (source / 'inventory.json').exists()
    monkeypatch.setattr(module, 'save_snapshot', original)
    capture(source, collection, Backend, resume=True, restart=list(inspect(source)['item_statuses']))
    assert len(list((source / 'snapshots').glob('*.json'))) == 2
    assert inspect(source)['inventory_ready']


def test_svamp_pipeline(prepared, tmp_path):
    c = config('svamp')
    c.update(rounds=1, max_retries=0, prepared_data=str(prepared))
    plan = tmp_path / 'svamp-plan.json'
    write_plan(plan, prepared, c, limit=1, topologies=('empty',))
    collection = prepare(plan, candidates=1, replicates=1)
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    assert len(score_pairs(branches)) == 2
    assert 'SECRET_EQUATION' not in (branches / 'calls.jsonl').read_text()


def test_self_consistent_bundle_tamper_is_not_verified(collection, tmp_path):
    from src.paired_plan import digest
    from src.paired_collection import file_digest
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    bundle = tmp_path / 'bundle'
    export(branches, bundle)
    pairs = read_json(bundle / 'pairs.json')
    pairs[0]['example']['features'][0] = .125
    (bundle / 'pairs.json').write_text(json.dumps(pairs))
    (bundle / 'examples.jsonl').write_text(''.join(json.dumps(p['example']) + '\n' for p in pairs))
    manifest = read_json(bundle / 'manifest.json')
    manifest['members'] = {n: file_digest(bundle / n) for n in manifest['members']}
    (bundle / 'manifest.json').write_text(json.dumps(manifest))
    (bundle / 'COMMITTED.json').write_text(json.dumps({'manifest_digest': digest(manifest)}))
    assert not load_export(bundle, unchecked=True)[1]['evidence_verified']
    with pytest.raises(ValueError, match='features'):
        load_export(bundle, evidence_root=branches)


def test_archived_inspection_after_source_change(collection, tmp_path, monkeypatch):
    from src.paired_collection import inspect_archive
    import src.experiment_plan as plans
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    monkeypatch.setattr(plans, 'code_digest', lambda: 'different-source')
    with pytest.raises(ValueError, match='changed'):
        inspect(branches)
    report = inspect_archive(branches)
    assert not report['executable_compatible']
    assert report['verification'] == 'structural_only'
    assert all(s == 'completed' for s in report['branch_states'].values())


def test_auxiliary_partial_journal_is_preserved(collection, tmp_path):
    source, branches = setup_collection(tmp_path, collection)
    collect(branches, source, collection, Backend)
    path = branches / 'sessions.jsonl'
    with path.open('a') as handle:
        handle.write('{')
    original = path.read_bytes()
    with pytest.raises(ValueError, match='Incomplete'):
        inspect(branches)
    assert path.read_bytes() == original
