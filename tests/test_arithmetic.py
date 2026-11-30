"""Published membership, leakage guards and frozen arithmetic experiment integration."""
import copy
import json
from pathlib import Path
import sys

import pytest
import yaml

from src.arithmetic_data import (digest, canonical_reference, question_group, source_items,
                                  partition_source, prepare_data, check_preparation, prepared_items,
                                  fetch_sources)
from src.arithmetic_plan import build_plan, write_plan, check_plan
from src.benchmarks import MultiArith, SVAMP, make_benchmark
from src.llm_client import Completion
from experiments import prepare_arithmetic, run_baseline


@pytest.fixture
def sources(tmp_path):
    cache = tmp_path / 'cache'
    lock = {'schema_version': 1, 'sources': {}}
    for name, repo in (('multi_arith', 'ChilleD/MultiArith'), ('svamp', 'ChilleD/SVAMP')):
        spec = {'repository': repo, 'configuration': 'default', 'revision': 'a' * 40,
                'formatting_version': 1, 'files': {}}
        for split, count in (('train', 20), ('test', 5)):
            rows = []
            for i in range(count):
                if name == 'multi_arith':
                    rows.append({'question': f'  Arithmetic {split} problem {i}?  ', 'final_ans': '6'})
                else:
                    rows.append({'ID': f'{split}-{i}', 'Body': f'  SVAMP {split} problem {i}. ',
                                 'Question': ' How many remain? ', 'Answer': 6.0,
                                 'Equation': 'SECRET_EQUATION_999999', 'Type': 'Addition',
                                 'question_concat': 'DO_NOT_USE_CONCAT'})
            path = cache / name / f'{split}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows))
            spec['files'][split] = {'path': f'{split}.json', 'count': count, 'sha256': digest(path)}
        lock['sources'][name] = spec
    lock_path = tmp_path / 'sources.yaml'
    lock_path.write_text(yaml.safe_dump(lock))
    return cache, lock_path


def change_source(sources, name, split, change):
    cache, lock_path = sources
    path = cache / name / f'{split}.json'
    rows = json.loads(path.read_text())
    change(rows)
    path.write_text(json.dumps(rows))
    lock = yaml.safe_load(lock_path.read_text())
    lock['sources'][name]['files'][split].update(count=len(rows), sha256=digest(path))
    lock_path.write_text(yaml.safe_dump(lock))


@pytest.fixture
def prepared(sources, tmp_path):
    output = tmp_path / 'prepared'
    prepare_data(output, *sources)
    return output


def config(name='multi_arith'):
    cfg = yaml.safe_load((run_baseline.ROOT / 'configs/baseline.yaml').read_text())
    cfg.update(backend='gemini', model='fixture-model', benchmark=name, split='validation',
               agents=4, rounds=2)
    return cfg


@pytest.mark.parametrize('value,expected', [('6.00', '6'), ('-2.50', '-2.5'), (0, '0'),
                                           ('1e2', '100'), ('.5', '0.5'), ('-0', '0')])
def test_canonical_reference(value, expected):
    assert canonical_reference(value) == expected


@pytest.mark.parametrize('value', [True, None, '#### 6', 'reason 6', '1/2', 'NaN', float('inf'), {}, '1e999999'])
def test_bad_reference(value):
    with pytest.raises(ValueError):
        canonical_reference(value)


def test_source_mapping_and_checksum(sources):
    cache, lock = sources
    rows = source_items('svamp', cache, lock)
    first = rows['train'][0]
    assert first.question == 'SVAMP train problem 0.\nHow many remain?'
    assert first.reference == '6'
    assert 'SECRET' not in json.dumps(first.provenance)
    assert 'DO_NOT_USE_CONCAT' not in first.question
    assert first.provenance['source_id'] == 'train-0'
    assert first.item_id == f"svamp:{'a' * 40}:train:train-0"
    path = cache / 'svamp/train.json'
    path.write_text('[]')
    with pytest.raises(ValueError, match='Checksum'):
        source_items('svamp', cache, lock)


@pytest.mark.parametrize('mutation', [
    lambda r: r[0].update(Body=''),
    lambda r: r[0].update(Question=None),
    lambda r: r[0].update(Answer='six'),
    lambda r: r[1].update(ID=r[0]['ID']),
])
def test_invalid_svamp_records(sources, mutation):
    change_source(sources, 'svamp', 'train', mutation)
    with pytest.raises(ValueError):
        source_items('svamp', *sources)


def test_multi_arith_reference_is_not_permissively_extracted(sources):
    change_source(sources, 'multi_arith', 'train', lambda r: r[0].update(final_ans='work then 6'))
    with pytest.raises(ValueError):
        source_items('multi_arith', *sources)


def test_grouping_exclusion_and_preserved_test(sources):
    change_source(sources, 'multi_arith', 'train', lambda r: r[0].update(question='ARITHMETIC   test problem 0?'))
    change_source(sources, 'multi_arith', 'train', lambda r: r[2].update(question=r[1]['question'].swapcase()))
    raw = source_items('multi_arith', *sources)
    parts, audit = partition_source(raw)
    assert parts['test'] == raw['test']
    assert len(audit['excluded_train_test_overlaps']) == 1
    assert audit['eligible_training_records'] == 19
    group_sets = {s: {question_group(i.question) for i in row} for s, row in parts.items()}
    assert not group_sets['train'] & group_sets['validation']
    assert not (group_sets['train'] | group_sets['validation']) & group_sets['test']
    assert sum(map(len, parts.values())) + 1 == 25
    assert parts == partition_source(raw)[0]


def test_reference_changes_do_not_change_membership_or_questions(sources):
    before, _ = partition_source(source_items('svamp', *sources))
    change_source(sources, 'svamp', 'train', lambda r: r[0].update(Answer=-999999, Equation='changed'))
    after, _ = partition_source(source_items('svamp', *sources))
    for split in before:
        assert [(i.item_id, i.question) for i in before[split]] == [(i.item_id, i.question) for i in after[split]]


def test_prepared_adapters_and_nested_selection(prepared):
    assert check_preparation(prepared)['counts']['multi_arith'] == {'train': 16, 'validation': 4, 'test': 5}
    for cls in (MultiArith, SVAMP):
        adapter = cls(prepared)
        small = adapter.load('train', 3, 7)
        larger = adapter.load('train', 8, 7)
        assert small == larger[:3]
        assert len(adapter.load_all('test')) == 5
        assert all(i.provenance['source_split'] == 'train' for i in adapter.load_all('validation'))
        assert {i.item_id for i in adapter.load_all('train', 1)} == {i.item_id for i in adapter.load_all('train', 99)}
        assert adapter.evaluate('6', '6.00')
        for split, limit in (('unknown', 2), ('test', 0), ('test', 6), ('test', True)):
            with pytest.raises(ValueError):
                adapter.load(split, limit)
    assert isinstance(make_benchmark({'benchmark': 'svamp', 'prepared_data': prepared}), SVAMP)


def test_frozen_artifacts_are_exact_mapping_even_if_hash_is_updated(prepared):
    path = prepared / 'multi_arith_train_questions.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['reference'] = '6'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    manifest_path = prepared / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files'][path.name] = digest(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='locked source mapping'):
        check_preparation(prepared)


@pytest.mark.parametrize('filename', ['svamp_test_references.jsonl', 'splits.json', 'multi_arith_train_questions.jsonl'])
def test_tampered_artifact_fails(prepared, filename):
    with (prepared / filename).open('a') as handle:
        handle.write(' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        check_preparation(prepared)


def test_overwrite_and_incomplete_output_rejected(prepared, sources, tmp_path):
    with pytest.raises(ValueError, match='already exists'):
        prepare_data(prepared, *sources)
    incomplete = tmp_path / 'incomplete'
    incomplete.mkdir()
    with pytest.raises(FileNotFoundError):
        check_preparation(incomplete)


def test_cached_fetch_and_missing_sources(sources, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail('Network attempted')
    monkeypatch.setattr('src.arithmetic_data.urlopen', forbidden)
    assert set(fetch_sources(*sources).values()) == {'verified_cached'}
    (sources[0] / 'svamp/train.json').unlink()
    with pytest.raises(ValueError, match='prepare_arithmetic fetch'):
        source_items('svamp', *sources)


def test_bad_download_never_replaces_cache(sources, monkeypatch):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b'corrupt download'
    target = sources[0] / 'svamp/train.json'
    target.write_bytes(b'existing corrupt cache')
    monkeypatch.setattr('src.arithmetic_data.urlopen', lambda *a, **k: Response())
    with pytest.raises(ValueError, match='cache not replaced'):
        fetch_sources(*sources, names=('svamp',))
    assert target.read_bytes() == b'existing corrupt cache'


def test_cross_benchmark_overlap_is_reported(sources, tmp_path):
    question = 'SVAMP train problem 0.\nHow many remain?'
    change_source(sources, 'multi_arith', 'train', lambda r: r[0].update(question=question))
    output = tmp_path / 'shared'
    prepare_data(output, *sources)
    check_preparation(output)
    audit = json.loads((output / 'splits.json').read_text())
    assert len(audit['cross_benchmark_overlap']) == 1


def test_plan_requests_integrity_and_selection(prepared, tmp_path):
    path = tmp_path / 'plan.json'
    plan = write_plan(path, prepared, config(), limit=None, topologies=('ring', 'fully_connected'))
    assert plan['selected_count'] == 4
    assert plan['generation_requests'] == 4 * 4 * 2 * 2
    assert plan['maximum_output_tokens'] == plan['generation_requests'] * 512
    assert check_plan(path)[0] == plan
    with pytest.raises(ValueError, match='already exists'):
        write_plan(path, prepared, config())
    changed = copy.deepcopy(plan)
    changed['item_ids'].reverse()
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Plan differs'):
        check_plan(path)


@pytest.mark.parametrize('argv', [['--agents', '3'], ['--model', 'different'], ['--split', 'test'],
                                  ['--limit', '1'], ['--all'], ['--topology', 'empty']])
def test_plan_overrides_fail_before_credentials(prepared, tmp_path, monkeypatch, argv):
    plan = tmp_path / 'plan.json'
    write_plan(plan, prepared, config(), limit=2, topologies=('ring',))
    def forbidden(*a, **k): pytest.fail('Reached credentials/provider')
    monkeypatch.setattr(run_baseline, 'load_dotenv', forbidden)
    monkeypatch.setattr(sys, 'argv', ['test', '--prepared-plan', str(plan), '--topology', 'ring',
                                    '--output', str(tmp_path / 'run.jsonl'), *argv])
    with pytest.raises(SystemExit):
        run_baseline.main()


@pytest.mark.parametrize('name', ['multi_arith', 'svamp'])
@pytest.mark.parametrize('topology,edges', [('empty', 0), ('ring', 4), ('fully_connected', 12)])
def test_prepared_runner_integration(prepared, tmp_path, monkeypatch, capsys, name, topology, edges):
    plan_path = tmp_path / 'plan.json'
    plan = write_plan(plan_path, prepared, config(name), limit=2, topologies=(topology,))
    prompts = []
    class Backend:
        model, simulated = 'fixture-model', False
        def __init__(self): self.usage_records = []
        def validate_free_access(self): pass
        def close(self): pass
        def generate(self, prompt):
            prompts.append(prompt)
            self.usage_records.append({'prompt_token_count': 10, 'candidates_token_count': 2})
            return Completion('Checked calculation.\n#### 6', 10, 2, .01)
    import src.gemini_client as gemini
    monkeypatch.setattr(gemini, 'GeminiLLM', lambda *a, **k: Backend())
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr(run_baseline, 'dotenv_values', lambda *a: {})
    output = tmp_path / 'run.jsonl'
    monkeypatch.setattr(sys, 'argv', ['test', '--prepared-plan', str(plan_path),
                                    '--topology', topology, '--output', str(output)])
    run_baseline.main()
    capsys.readouterr()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert [r['item_id'] for r in rows] == plan['item_ids']
    assert all(r['correct'] and r['trace'][1]['active_edges'] == edges for r in rows)
    assert all(r['cohort_sha256'] == plan['cohort_sha256'] and r['plan_sha256'] == digest(plan_path) for r in rows)
    assert all('SECRET_EQUATION' not in p and 'DO_NOT_USE_CONCAT' not in p for p in prompts)
    with pytest.raises(SystemExit):
        run_baseline.main()


def test_preparation_cli_has_no_credential_access(sources, tmp_path, monkeypatch, capsys):
    def forbidden(*a, **k): pytest.fail('Credential access attempted')
    monkeypatch.setattr(run_baseline, 'load_dotenv', forbidden)
    monkeypatch.setattr(run_baseline, 'dotenv_values', forbidden)
    output = tmp_path / 'cli'
    monkeypatch.setattr(sys, 'argv', ['test', 'prepare', '--cache', str(sources[0]),
                                    '--source-lock', str(sources[1]), '--output', str(output)])
    prepare_arithmetic.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, 'argv', ['test', 'check', '--prepared-data', str(output)])
    prepare_arithmetic.main()
    assert json.loads(capsys.readouterr().out)['valid']


def test_plan_cli_and_tamper_guard(prepared, tmp_path, monkeypatch, capsys):
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(config()))
    plan_path = tmp_path / 'cli_plan.json'
    monkeypatch.setattr(sys, 'argv', ['test', 'plan', '--prepared-data', str(prepared),
                                    '--config', str(cfg_path), '--split', 'test', '--all',
                                    '--output', str(plan_path)])
    prepare_arithmetic.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan['selected_count'] == 5
    assert plan['generation_requests'] == 5 * 4 * 2 * 3
    assert plan['config']['split'] == 'test'
    path = prepared / 'multi_arith_test_references.jsonl'
    path.write_text(path.read_text().replace('"6"', '"7"'))
    def forbidden(*a, **k): pytest.fail('Reached credentials after tampering')
    monkeypatch.setattr(run_baseline, 'load_dotenv', forbidden)
    monkeypatch.setattr(sys, 'argv', ['test', '--prepared-plan', str(plan_path), '--topology', 'ring',
                                    '--output', str(tmp_path / 'blocked.jsonl')])
    with pytest.raises(ValueError, match='hash mismatch'):
        run_baseline.main()
    assert not (tmp_path / 'blocked.jsonl').exists()


def test_direct_all_cli_loads_complete_partition(prepared, tmp_path, monkeypatch, capsys):
    import src.gemini_client as gemini
    class Backend:
        model, simulated = 'fixture-model', False
        def __init__(self): self.usage_records = []
        def validate_free_access(self): pass
        def close(self): pass
        def generate(self, prompt):
            self.usage_records.append({})
            return Completion('#### 6', 10, 2, 0.)
    monkeypatch.setattr(gemini, 'GeminiLLM', lambda *a, **k: Backend())
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr(run_baseline, 'dotenv_values', lambda *a: {})
    cfg = config('svamp')
    cfg['prepared_data'] = str(prepared)
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    output = tmp_path / 'all.jsonl'
    monkeypatch.setattr(sys, 'argv', ['test', '--config', str(cfg_path), '--split', 'test',
                                    '--all', '--selection-seed', '77', '--output', str(output)])
    run_baseline.main()
    capsys.readouterr()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 5
    assert all(r['correct'] and r['config']['selection_mode'] == 'all' for r in rows)
    assert [r['item_id'] for r in rows] == [i.item_id for i in SVAMP(prepared).load_all('test', 77)]


def test_duplicate_group_boundary_and_bad_partition_settings(sources):
    change_source(sources, 'multi_arith', 'train', lambda r: [r[i].update(question=r[0]['question']) for i in range(1, 5)])
    raw = source_items('multi_arith', *sources)
    for seed in (0, 42, 99):
        parts, _ = partition_source(raw, seed)
        for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
            assert not {question_group(i.question) for i in parts[a]} & {question_group(i.question) for i in parts[b]}
    for seed, fraction in ((-1, .2), (True, .2), (42, 0), (42, 1), (42, float('nan'))):
        with pytest.raises(ValueError):
            partition_source(raw, seed, fraction)


def test_prepared_cli_recovery_and_offline_rejection(prepared, tmp_path, monkeypatch, capsys):
    from src.execution import inspect_execution, paths
    plan_path, output = tmp_path / 'plan.json', tmp_path / 'recover.jsonl'
    plan = write_plan(plan_path, prepared, config(), limit=2, topologies=('ring',))
    class Backend:
        model, simulated = 'fixture-model', False
        def __init__(self, fail=False):
            self.usage_records, self.calls, self.closed, self.fail = [], 0, False, fail
        def validate_free_access(self): pass
        def close(self): self.closed = True
        def generate(self, prompt):
            self.calls += 1
            if self.fail and self.calls == 10:
                raise RuntimeError('injected failure')
            self.usage_records.append({'prompt_token_count': 10, 'candidates_token_count': 2})
            return Completion('#### 6', 10, 2, .01)
    first, second = Backend(True), Backend()
    monkeypatch.setattr('src.gemini_client.GeminiLLM', lambda *a, **k: first)
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr(run_baseline, 'dotenv_values', lambda *a: {})
    argv = ['test', '--prepared-plan', str(plan_path), '--topology', 'ring', '--output', str(output)]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(RuntimeError, match='injected'):
        run_baseline.main()
    assert first.closed and not paths(output)['lock'].exists()
    report = inspect_execution(output)
    assert report['completed_questions'] == 1 and report['attempted_calls'] == 10
    failed_item = plan['item_ids'][1]
    def forbidden(*a, **k): pytest.fail('Credentials/provider reached during rejected or completed resume')
    monkeypatch.setattr(run_baseline, 'load_dotenv', forbidden)
    monkeypatch.setattr('src.gemini_client.GeminiLLM', forbidden)
    monkeypatch.setattr(sys, 'argv', argv + ['--resume'])
    with pytest.raises(ValueError, match='restart-item'):
        run_baseline.main()
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr('src.gemini_client.GeminiLLM', lambda *a, **k: second)
    monkeypatch.setattr(sys, 'argv', argv + ['--resume', '--restart-item', failed_item])
    run_baseline.main()
    assert second.calls == 8 and second.closed
    report = inspect_execution(output)
    assert report['completed_questions'] == 2 and report['attempted_calls'] == 18
    assert report['known_tokens']['total_tokens'] == 17 * 12
    assert report['unknown_usage_attempts'] == 1
    assert len(output.read_text().splitlines()) == 2
    monkeypatch.setattr(run_baseline, 'load_dotenv', forbidden)
    monkeypatch.setattr('src.gemini_client.GeminiLLM', forbidden)
    monkeypatch.setattr(sys, 'argv', argv + ['--resume'])
    run_baseline.main()
    capsys.readouterr()
