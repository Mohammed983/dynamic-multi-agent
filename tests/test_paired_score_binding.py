"""Supplied scoring intent is bound offline before any evidence write."""
import copy
from contextlib import contextmanager
import json
import shutil
import sys

import pytest

from test_arithmetic import sources, prepared
from test_paired_collection import collection, setup_collection, Backend
from experiments import run_paired
from experiments.prepare_paired import prepare, check, validate_current
import src.paired_collection as scoring
from src.experiment_plan import write_plan
from src.paired_execution import publish


def forbidden(*args, **kwargs):
    raise AssertionError('Unexpected scoring side effect')


def tree(root):
    """Include directory membership as well as every evidence byte."""
    return {str(p.relative_to(root)): None if p.is_dir() else p.read_bytes()
            for p in root.rglob('*')}


def cli(monkeypatch, plan, branches, *flags):
    monkeypatch.setattr(sys, 'argv', ['run_paired', 'score', '--plan', str(plan),
                                    '--output', str(branches), *map(str, flags)])
    run_paired.main()


def alternate(tmp_path, collection, change):
    config = dict(collection['prefix_plan']['config'])
    options = dict(candidates=1, replicates=1, seed=42)
    limit = 1
    if change == 'seed':
        options['seed'] = 43
    elif change == 'replicates':
        options['replicates'] = 2
    elif change == 'cohort':
        limit = 2
    elif change == 'generation':
        config['max_output_tokens'] += 1
    elif change == 'timeout':
        config['timeout'] += 1
    elif change == 'rate_limits':
        config['gemini_rate_limits'] = dict(rpm=1, tpm=1000, rpd=100)
    path = tmp_path / 'other-prefix.json'
    write_plan(path, config['prepared_data'], config, limit=limit, topologies=('empty',))
    value = prepare(path, **options)
    validate_current(value)
    assert value['collection_id'] != collection['collection_id']
    return value


@pytest.fixture
def branches(collection, tmp_path):
    source, root = setup_collection(tmp_path, collection)
    scoring.collect(root, source, collection, Backend)
    return root


def test_matching_score_cli_is_offline_and_idempotent(collection, branches, tmp_path, monkeypatch):
    import dotenv
    import src.gemini_client as provider
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.setattr(run_paired, 'backend_factory', forbidden)
    monkeypatch.setattr(dotenv, 'dotenv_values', forbidden)
    monkeypatch.setattr(provider, 'GeminiLLM', forbidden)
    monkeypatch.setattr(Backend, 'generate', forbidden)
    cli(monkeypatch, tmp_path / 'design.json', branches)
    before = tree(tmp_path / 'source'), tree(branches)
    pairs = scoring.score_pairs(branches, expected_collection=collection)
    assert len(pairs) == 2
    assert all(p['collection_id'] == collection['collection_id'] for p in pairs.values())
    overrides = tmp_path / 'operational.yaml'
    overrides.write_text('timeout: 1\ngemini_rate_limits: {rpm: 1}\n')
    cli(monkeypatch, tmp_path / 'design.json', branches, '--operational-config', overrides)
    assert (tree(tmp_path / 'source'), tree(branches)) == before
    overrides.write_text('temperature: 0\n')
    with pytest.raises(SystemExit):
        cli(monkeypatch, tmp_path / 'design.json', branches, '--operational-config', overrides)
    assert (tree(tmp_path / 'source'), tree(branches)) == before


@pytest.mark.parametrize('change', ['seed', 'replicates', 'cohort', 'generation', 'timeout', 'rate_limits'])
def test_valid_mismatch_precedes_lock_and_evaluation(collection, branches, tmp_path, monkeypatch, change):
    other = alternate(tmp_path, collection, change)
    path = tmp_path / 'other.json'
    publish(path, other)
    assert check(path) == other
    before = tree(tmp_path / 'source'), tree(branches)
    monkeypatch.setattr(scoring, 'writer', forbidden)
    monkeypatch.setattr(scoring, 'expected_score', forbidden)
    monkeypatch.setattr(scoring, 'expected_pair', forbidden)
    monkeypatch.setattr(scoring, 'publish', forbidden)
    monkeypatch.setattr(run_paired, 'backend_factory', forbidden)
    for action in (lambda: scoring.score_pairs(branches, expected_collection=other),
                   lambda: cli(monkeypatch, path, branches)):
        with pytest.raises(ValueError, match='Scoring plan binding differs') as exc:
            action()
        assert other['collection_id'] in str(exc.value)
        assert collection['collection_id'] in str(exc.value)
        assert (tree(tmp_path / 'source'), tree(branches)) == before


@pytest.mark.parametrize('state', ['scored', 'partial_scores', 'evaluation_error', 'partial_journal', 'locked'])
def test_rejection_preserves_existing_evidence(collection, branches, tmp_path, monkeypatch, state):
    other = alternate(tmp_path, collection, 'seed')
    if state in {'scored', 'partial_scores'}:
        scoring.score_pairs(branches)
        if state == 'partial_scores':
            next((branches / 'scores').glob('*.json')).unlink()
    elif state == 'evaluation_error':
        original = scoring.expected_score
        count = 0
        def fail_second(*args):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError('private evaluator detail')
            return original(*args)
        with monkeypatch.context() as patch:
            patch.setattr(scoring, 'expected_score', fail_second)
            with pytest.raises(RuntimeError):
                scoring.score_pairs(branches, expected_collection=collection)
        assert len(list((branches / 'scores').glob('*.json'))) == 1
        assert (branches / 'evaluation_errors.jsonl').exists()
    elif state == 'partial_journal':
        with (branches / 'sessions.jsonl').open('ab') as handle:
            handle.write(b'{')
    else:
        (branches / 'writer.lock').write_bytes(b'existing lock evidence')
    before = tree(tmp_path / 'source'), tree(branches)
    monkeypatch.setattr(scoring, 'writer', forbidden)
    monkeypatch.setattr(scoring, 'expected_score', forbidden)
    import src.pilot
    monkeypatch.setattr(src.pilot, 'append_jsonl', forbidden)
    with pytest.raises(ValueError, match='Scoring plan binding differs'):
        scoring.score_pairs(branches, expected_collection=other)
    assert (tree(tmp_path / 'source'), tree(branches)) == before


@pytest.mark.parametrize('tamper', ['design', 'config', 'prefix_hash', 'copied_id', 'stored'])
def test_tampered_binding_rejected_without_writes(collection, branches, tmp_path, monkeypatch, tamper):
    value = copy.deepcopy(collection)
    if tamper == 'design':
        value['design']['pairs'][0]['edge'] = [0, 0]
    elif tamper == 'config':
        value['prefix_plan']['config']['temperature'] = 0.123
    elif tamper == 'prefix_hash':
        value['prefix_plan_sha256'] = '0' * 64
    elif tamper == 'copied_id':
        value = alternate(tmp_path, collection, 'seed')
        value['collection_id'] = collection['collection_id']
    else:
        stored = copy.deepcopy(value)
        stored['collection_id'] = '0' * 64
        (branches / 'collection.json').write_text(json.dumps(stored))
    path = tmp_path / 'tampered.json'
    publish(path, value)
    before = tree(tmp_path / 'source'), tree(branches)
    monkeypatch.setattr(scoring, 'writer', forbidden)
    for action in (lambda: scoring.score_pairs(branches, expected_collection=value),
                   lambda: cli(monkeypatch, path, branches)):
        with pytest.raises(ValueError):
            action()
        assert (tree(tmp_path / 'source'), tree(branches)) == before


@pytest.mark.parametrize('raw', ['{', '{"collection_id": "a", "collection_id": "b"}', '{"schema_version": NaN}'])
def test_invalid_plan_json_rejected_before_writes(branches, tmp_path, monkeypatch, raw):
    path = tmp_path / 'malformed.json'
    path.write_text(raw)
    before = tree(branches)
    monkeypatch.setattr(scoring, 'writer', forbidden)
    with pytest.raises(ValueError):
        cli(monkeypatch, path, branches)
    assert tree(branches) == before


@pytest.mark.parametrize('stale', ['source', 'data'])
def test_stale_plan_rejected_before_writes(collection, branches, tmp_path, monkeypatch, stale):
    import src.experiment_plan as plans
    if stale == 'source':
        monkeypatch.setattr(plans, 'code_digest', lambda: 'changed-source')
    else:
        manifest = tmp_path / 'prepared' / 'manifest.json'
        manifest.write_text(manifest.read_text() + '\n')
    before = tree(tmp_path / 'source'), tree(branches)
    monkeypatch.setattr(scoring, 'writer', forbidden)
    with pytest.raises(ValueError):
        scoring.score_pairs(branches, expected_collection=collection)
    assert (tree(tmp_path / 'source'), tree(branches)) == before


def test_missing_output_stays_absent(collection, tmp_path):
    root = tmp_path / 'absent' / 'branches'
    with pytest.raises(FileNotFoundError):
        scoring.score_pairs(root, expected_collection=collection)
    assert not root.parent.exists()


def test_relocated_plan_and_output_keep_original_evidence(collection, branches, tmp_path):
    moved_data = tmp_path / 'moved-prepared'
    shutil.copytree(tmp_path / 'prepared', moved_data)
    prefix = tmp_path / 'relocated-prefix.json'
    write_plan(prefix, moved_data, collection['prefix_plan']['config'], limit=1, topologies=('empty',))
    moved = prepare(prefix, candidates=1, replicates=1)
    validate_current(moved)
    assert moved['collection_id'] == collection['collection_id']
    assert moved['prefix_plan_sha256'] != collection['prefix_plan_sha256']
    moved_root = tmp_path / 'moved-branches'
    branches.rename(moved_root)
    original_source = tree(tmp_path / 'source')
    stored_bytes = (moved_root / 'collection.json').read_bytes()
    pairs = scoring.score_pairs(moved_root, expected_collection=moved)
    assert len(pairs) == 2
    assert (moved_root / 'collection.json').read_bytes() == stored_bytes
    assert tree(tmp_path / 'source') == original_source
    assert scoring.score_pairs(moved_root) == pairs


def test_locked_recheck_catches_binding_change(collection, branches, tmp_path, monkeypatch):
    other = alternate(tmp_path, collection, 'seed')
    writer = scoring.writer
    before = tree(branches)
    original = (branches / 'collection.json').read_bytes()
    @contextmanager
    def changed_before_lock(root):
        (root / 'collection.json').write_text(json.dumps(other))
        try:
            with writer(root):
                yield
        finally:
            (root / 'collection.json').write_bytes(original)
    monkeypatch.setattr(scoring, 'writer', changed_before_lock)
    monkeypatch.setattr(scoring, 'verified_branches', forbidden)
    monkeypatch.setattr(scoring, 'expected_score', forbidden)
    monkeypatch.setattr(scoring, 'publish', forbidden)
    with pytest.raises(ValueError, match='Scoring plan binding differs'):
        scoring.score_pairs(branches, expected_collection=collection)
    assert tree(branches) == before


def test_completed_collect_passes_expected_plan(collection, branches, tmp_path, monkeypatch):
    original = scoring.score_pairs
    expectations = []
    def score(root, *, expected_collection):
        expectations.append(expected_collection)
        return original(root, expected_collection=expected_collection)
    monkeypatch.setattr(run_paired, 'score_pairs', score)
    monkeypatch.setattr(run_paired, 'backend_factory', lambda config: forbidden)
    monkeypatch.setattr(sys, 'argv', ['run_paired', 'collect', '--plan', str(tmp_path / 'design.json'),
        '--output', str(branches), '--inventory', str(tmp_path / 'source' / 'inventory.json'), '--resume'])
    run_paired.main()
    assert expectations == [collection]


def test_partial_collection_only_labels_completed_pairs(collection, tmp_path):
    source, root = setup_collection(tmp_path, collection)
    with pytest.raises(RuntimeError):
        scoring.collect(root, source, collection, lambda: Backend(fail=9))
    pairs = scoring.score_pairs(root, expected_collection=collection)
    assert len(pairs) == 1
    before = tree(root)
    assert scoring.score_pairs(root, expected_collection=collection) == pairs
    assert tree(root) == before


def test_bound_scoring_retry_preserves_error_and_completed_scores(collection, branches, monkeypatch):
    original = scoring.expected_score
    count = 0
    def fail_second(*args):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError('private evaluator detail')
        return original(*args)
    with monkeypatch.context() as patch:
        patch.setattr(scoring, 'expected_score', fail_second)
        with pytest.raises(RuntimeError):
            scoring.score_pairs(branches, expected_collection=collection)
    error = (branches / 'evaluation_errors.jsonl').read_bytes()
    assert b'private' not in error
    saved = {p: p.read_bytes() for p in (branches / 'scores').glob('*.json')}
    assert len(saved) == 1
    monkeypatch.setattr(Backend, 'generate', forbidden)
    assert len(scoring.score_pairs(branches, expected_collection=collection)) == 2
    assert (branches / 'evaluation_errors.jsonl').read_bytes() == error
    assert all(p.read_bytes() == raw for p, raw in saved.items())
