"""MMLU source roles, ABCD constraints, preparation, planning, and subject reporting."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from experiments import prepare_mmlu, run_baseline, summarize_mmlu
from src.agents import Agent, Response
from src.arithmetic_data import digest
from src.benchmarks import MMLU, make_benchmark
from src.evaluation import extract_option_answer, extract_for_format, majority_vote_options, option_exact_match
from src.experiment_plan import build_plan, write_plan, check_plan
from src.features import FeatureExtractor, FEATURE_NAMES, FEATURE_VERSION
from src.llm_client import Completion
from src.controllers.heuristic import HeuristicController
from src.mmlu_data import (SOURCE_SPLITS, source_records, partition_records, prepare_data,
                           check_preparation, fetch_sources)
from src.mmlu_reporting import summarize_records
from src.runner import run_question


@pytest.fixture
def sources(tmp_path):
    cache = tmp_path / 'cache'
    cache.mkdir()
    lock = {'schema_version': 1, 'repository': 'cais/mmlu', 'configuration': 'all',
            'revision': 'b' * 40, 'formatting_version': 1, 'subjects': ['algebra', 'biology'], 'files': {}}
    for split, count in (('auxiliary_train', 60), ('dev', 4), ('validation', 6), ('test', 8)):
        rows = [{'question': f' {split} question {i}? ', 'choices': [' first ', ' second ', ' third ', ' fourth '],
                 'answer': i % 4, 'subject': '' if split == 'auxiliary_train' else lock['subjects'][i % 2]} for i in range(count)]
        path = cache / f'{split}.parquet'
        pq.write_table(pa.Table.from_pylist(rows), path)
        lock['files'][split] = {'path': f'all/{split}-00000-of-00001.parquet', 'count': count, 'sha256': digest(path)}
    lock_path = tmp_path / 'sources.yaml'
    lock_path.write_text(yaml.safe_dump(lock))
    return cache, lock_path


def change_source(sources, split, mutation):
    cache, lock_path = sources
    path = cache / f'{split}.parquet'
    rows = pq.read_table(path).to_pylist()
    mutation(rows)
    pq.write_table(pa.Table.from_pylist(rows), path)
    lock = yaml.safe_load(lock_path.read_text())
    lock['files'][split].update(count=len(rows), sha256=digest(path))
    lock_path.write_text(yaml.safe_dump(lock))


@pytest.fixture
def prepared(sources, tmp_path):
    output = tmp_path / 'prepared'
    prepare_data(output, *sources)
    return output


def config():
    cfg = yaml.safe_load((run_baseline.ROOT / 'configs/mmlu.yaml').read_text())
    cfg.update(model='fixture-model', agents=4, rounds=2)
    return cfg


class ScriptedBackend:
    model, simulated = 'fixture-model', False
    def __init__(self, responses=None):
        self.responses = iter(responses) if responses is not None else None
        self.prompts, self.usage_records = [], []
    def validate_free_access(self): pass
    def close(self): pass
    def generate(self, prompt):
        self.prompts.append(prompt)
        self.usage_records.append({'prompt_token_count': 10, 'candidates_token_count': 2})
        return Completion(next(self.responses) if self.responses is not None else '#### A', 10, 2, .01)


@pytest.mark.parametrize('text,expected', [('#### A', 'A'), ('#### d', 'D'), ('Final answer: B', 'B'),
                                           ('#### E', None), ('#### A/B', None), ('I think A or B', None)])
def test_four_choice_extraction(text, expected):
    assert extract_option_answer(text, option_labels='ABCD') == expected


def test_aqua_defaults_and_strict_option_style():
    assert extract_option_answer('#### E') == 'E'
    assert majority_vote_options(['E', 'E', 'A']) == 'E'
    assert majority_vote_options(['E', 'E', 'A'], option_labels='ABCD') == 'A'
    assert majority_vote_options([None, 'E'], option_labels='ABCD') is None
    assert majority_vote_options(['B', 'A'], option_labels='ABCD') == 'A'
    assert not option_exact_match('E', 'E', option_labels='ABCD')
    assert option_exact_match('E', 'E')
    assert extract_for_format('Final answer: E', 'option', prompt_style='concise_option_v2', option_labels='ABCD') is None
    assert extract_for_format('Final answer: D', 'option', prompt_style='concise_option_v2', option_labels='ABCD') == 'D'
    for invalid in ('ABC', '', 'DCBA', None):
        with pytest.raises(ValueError):
            run_question('q', ScriptedBackend(), option_labels=invalid)


def test_agent_prompt_and_dynamic_features_reject_e():
    agent = Agent(0, ScriptedBackend(), answer_format='option', option_labels='ABCD')
    assert 'letter A-D' in agent.build_prompt('Question', ())
    concise = replace(agent, prompt_style='concise_option_v2').build_prompt('Question', ())
    assert 'A, B, C, or D' in concise and 'A/B/C/D/E' not in concise
    row = tuple(Response(i, 1, f'Response {i}', a, 10, 2, .01) for i, a in enumerate(('E', 'E', 'A', 'B')))
    features = FeatureExtractor().extract((row,), answer_format='option', option_labels='ABCD')
    edge = features.edges.index((0, 1))
    assert features.values[edge, 0] == 0 and features.values[edge, 1] == 0
    assert features.values[edge, 2] == 0
    assert features.values.shape[1] == len(FEATURE_NAMES) == 12 and FEATURE_VERSION == 1
    default = FeatureExtractor().extract((row,), answer_format='option')
    assert default.values[edge, 0] == 1 and default.values[edge, 2] == 1


def test_source_mapping_native_roles_and_reserved_dev(sources):
    records = source_records(*sources)
    parts, audit = partition_records(records)
    train = parts['train'][0]
    assert train.provenance['source_split'] == 'auxiliary_train' and train.provenance['subject'] is None
    assert train.question == 'auxiliary_train question 0?\n\nOptions:\nA. first\nB. second\nC. third\nD. fourth'
    assert train.reference == 'A'
    assert all(i.provenance['source_split'] == 'dev' for i in parts['reserved_dev'])
    assert audit['missing_subject_counts']['train'] == 60
    assert {i.item_id for i in parts['train']}.isdisjoint(i.item_id for i in parts['reserved_dev'])
    assert audit['counts'] == {'test': 8, 'validation': 6, 'reserved_dev': 4, 'train': 60}


@pytest.mark.parametrize('split,mutation', [
    ('test', lambda r: r[0].update(question='')),
    ('test', lambda r: r[0].update(choices=['one', 'two', 'three'])),
    ('test', lambda r: [row.update(answer=True) for row in r]),
    ('test', lambda r: r[0].update(answer=4)),
    ('test', lambda r: r[0].update(subject='unknown')),
    ('test', lambda r: r[0].update(subject=None)),
])
def test_invalid_source_records(sources, split, mutation):
    change_source(sources, split, mutation)
    with pytest.raises(ValueError):
        source_records(*sources)


def test_option_reordering_exclusions_and_conflicts(sources):
    # Same test task with reordered choices; reference label changes but the
    # correct choice text is identical, so this is not a reference conflict.
    change_source(sources, 'validation', lambda r: r[0].update(question='TEST  question 0?',
                  choices=['fourth', 'third', 'second', 'first'], answer=3))
    change_source(sources, 'dev', lambda r: r[0].update(question='validation question 1?', answer=1))
    change_source(sources, 'auxiliary_train', lambda r: r[0].update(question='dev question 1?', answer=1))
    # A retained within-test duplicate intentionally has a conflicting key.
    change_source(sources, 'test', lambda r: r[2].update(question=r[0]['question'], answer=1))
    raw = source_records(*sources)
    parts, audit = partition_records(raw)
    assert len(parts['test']) == 8
    assert len(parts['validation']) == 5 and len(parts['reserved_dev']) == 3 and len(parts['train']) == 59
    assert len(audit['conflicting_reference_tasks']) == 1
    assert len(audit['duplicate_groups']['test']) == 1


def test_prepared_integrity_subsets_and_factory(prepared):
    manifest = check_preparation(prepared)
    assert manifest['counts']['mmlu']['train'] == 60
    adapter = MMLU(prepared)
    assert isinstance(make_benchmark({'benchmark': 'mmlu', 'prepared_data': prepared}), MMLU)
    assert adapter.load('train', 3, 9) == adapter.load('train', 8, 9)[:3]
    assert len(adapter.load_all('train')) == 60
    assert {i.item_id for i in adapter.load_all('test', 1)} == {i.item_id for i in adapter.load_all('test', 9)}
    for split in ('dev', 'reserved_dev', 'auxiliary_train'):
        with pytest.raises(ValueError): adapter.load_all(split)
    for limit in (0, True, 9):
        with pytest.raises(ValueError): adapter.load('test', limit)
    assert not adapter.evaluate('E', 'E')
    with pytest.raises(ValueError, match='already exists'): prepare_data(prepared)


def test_artifact_tampering_even_with_rewritten_hash(prepared):
    path = prepared / 'mmlu_train_questions.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['reference'] = 'A'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='hash mismatch'): check_preparation(prepared)
    manifest_path = prepared / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files'][path.name] = digest(path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='locked source mapping'): check_preparation(prepared)


def test_references_do_not_change_questions_membership_or_prompts(sources):
    before, _ = partition_records(source_records(*sources))
    change_source(sources, 'auxiliary_train', lambda r: r[0].update(answer=3))
    after, _ = partition_records(source_records(*sources))
    for split in before:
        assert [(i.item_id, i.question) for i in before[split]] == [(i.item_id, i.question) for i in after[split]]
    b1, b2 = ScriptedBackend(), ScriptedBackend()
    for item, backend in ((before['train'][0], b1), (after['train'][0], b2)):
        run_question(item.question, backend, answer_format='option', option_labels='ABCD')
    assert b1.prompts == b2.prompts


def test_cached_fetch_missing_and_bad_checksums(sources, monkeypatch):
    def forbidden(*a, **k): pytest.fail('Unexpected network')
    monkeypatch.setattr('src.mmlu_data.urlopen', forbidden)
    assert set(fetch_sources(*sources).values()) == {'verified_cached'}
    (sources[0] / 'test.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='checksum mismatch'): source_records(*sources)
    (sources[0] / 'test.parquet').unlink()
    with pytest.raises(ValueError, match='prepare_mmlu fetch'): source_records(*sources)


def test_full_default_plan_and_no_dev_alias(prepared, tmp_path):
    cfg = config()
    cfg.update(split='train', limit=40)  # Even inherited config must not silently impose a budget.
    plan = build_plan(prepared, cfg)
    assert plan['selected_count'] == 60 and plan['limit'] is None
    assert plan['missing_subject_count'] == 60 and plan['subject_counts'] == {}
    assert plan['generation_requests'] == 60 * 4 * 2 * 3
    assert plan['option_labels'] == 'ABCD'
    cfg['split'] = 'dev'
    with pytest.raises(ValueError, match='dev is reserved'): build_plan(prepared, cfg)
    cfg.update(split='train', few_shot_demonstrations=True)
    with pytest.raises(ValueError, match='no few-shot'): build_plan(prepared, cfg)


@pytest.mark.parametrize('topology', ['empty', 'ring', 'fully_connected', 'heuristic'])
def test_prepared_runner_and_summary(prepared, tmp_path, monkeypatch, capsys, topology):
    cfg = config()
    cfg['split'] = 'test'
    plan_path, output = tmp_path / 'plan.json', tmp_path / 'result.jsonl'
    plan = write_plan(plan_path, prepared, cfg, limit=3, topologies=(topology,))
    backend = ScriptedBackend()
    import src.gemini_client as gemini
    monkeypatch.setattr(gemini, 'GeminiLLM', lambda *a, **k: backend)
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr(run_baseline, 'dotenv_values', lambda *a: {})
    monkeypatch.setattr(sys, 'argv', ['test', '--prepared-plan', str(plan_path), '--topology', topology, '--output', str(output)])
    run_baseline.main()
    capsys.readouterr()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r['item_id'] for r in rows] == plan['item_ids']
    assert all(r['option_labels'] == 'ABCD' and r['subject'] in ('algebra', 'biology') for r in rows)
    assert all('letter A-D' in p and '#### A\n' not in p for p in backend.prompts[:4])
    summary = summarize_records(rows, plan_path)['groups'][0]
    assert summary['cohort_status'] == 'complete' and not summary['full_published_test_result']
    partial = summarize_records(rows[:1], plan_path)['groups'][0]
    assert partial['cohort_status'] == 'partial' and len(partial['missing_item_ids']) == 2
    with pytest.raises(ValueError, match='Duplicate'): summarize_records(rows + rows[:1])
    damaged = copy.deepcopy(rows)
    damaged[0]['correct'] = not damaged[0]['correct']
    with pytest.raises(ValueError, match='recomputed vote'): summarize_records(damaged)
    # CLI summary includes source hashes and refuses overwrites.
    summary_path = tmp_path / 'summary.json'
    monkeypatch.setattr(sys, 'argv', ['test', str(output), '--plan', str(plan_path), '--output', str(summary_path)])
    summarize_mmlu.main()
    capsys.readouterr()
    assert json.loads(summary_path.read_text())['source_files'][str(output.resolve())] == digest(output)


def test_mmlu_cli_default_does_not_inherit_forty(prepared, tmp_path, monkeypatch, capsys):
    import src.gemini_client as gemini
    monkeypatch.setattr(gemini, 'GeminiLLM', lambda *a, **k: ScriptedBackend())
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: None)
    monkeypatch.setattr(run_baseline, 'dotenv_values', lambda *a: {})
    output = tmp_path / 'all.jsonl'
    monkeypatch.setattr(sys, 'argv', ['test', '--benchmark', 'mmlu', '--backend', 'gemini', '--prepared-data', str(prepared),
                                    '--model', 'fixture-model', '--split', 'train', '--output', str(output)])
    run_baseline.main()
    capsys.readouterr()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 60 and all(r['config']['selection_mode'] == 'all' for r in rows)


def test_preparation_cli_never_accesses_provider(sources, tmp_path, monkeypatch, capsys):
    def forbidden(*a, **k): pytest.fail('Credential/provider access')
    monkeypatch.setattr(run_baseline, 'load_dotenv', forbidden)
    output = tmp_path / 'cli'
    monkeypatch.setattr(sys, 'argv', ['test', 'prepare', '--cache', str(sources[0]), '--source-lock', str(sources[1]), '--output', str(output)])
    prepare_mmlu.main()
    capsys.readouterr()
    cfg_path, plan_path = tmp_path / 'cfg.yaml', tmp_path / 'plan.json'
    cfg = config()
    cfg['split'] = 'train'
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, 'argv', ['test', 'plan', '--prepared-data', str(output), '--config', str(cfg_path), '--output', str(plan_path)])
    prepare_mmlu.main()
    assert json.loads(capsys.readouterr().out)['selected_count'] == 60
    monkeypatch.setattr(sys, 'argv', ['test', 'check', '--plan', str(plan_path)])
    prepare_mmlu.main()
    assert json.loads(capsys.readouterr().out)['valid']


def test_plan_tampering_fails_before_provider(prepared, tmp_path, monkeypatch):
    path = tmp_path / 'plan.json'
    write_plan(path, prepared, config(), limit=2)
    raw = json.loads(path.read_text())
    raw['option_labels'] = 'ABCDE'
    path.write_text(json.dumps(raw))
    monkeypatch.setattr(run_baseline, 'load_dotenv', lambda *a: pytest.fail('Reached credentials'))
    monkeypatch.setattr(sys, 'argv', ['test', '--prepared-plan', str(path), '--topology', 'ring', '--output', str(tmp_path / 'blocked.jsonl')])
    with pytest.raises(ValueError, match='Plan differs'): run_baseline.main()


def result(subject, correct, index):
    cfg = config()
    cfg.update(split='test', topology='ring')
    backend = ScriptedBackend()
    row = run_question(f'Question {index}', backend, count=4, rounds=2, topology='ring', answer_format='option', option_labels='ABCD')
    row.update(benchmark='mmlu', item_id=f'q-{index}', split='test', subject=subject, dataset_provenance={'subject': subject},
               config=cfg, ground_truth='A' if correct else 'B', correct=correct)
    return row


def test_subject_weighting_and_separate_setting_groups():
    rows = [result('algebra', True, 0), result('algebra', True, 1), result('biology', False, 2)]
    group = summarize_records(rows)['groups'][0]
    assert group['question_weighted_accuracy'] == pytest.approx(2 / 3)
    assert group['unweighted_represented_subject_accuracy'] == .5
    assert group['cohort_status'] == 'unverified_without_plan'
    different = result('algebra', True, 3)
    different['config']['seed'] = 99
    assert len(summarize_records(rows + [different])['groups']) == 2
    rows[0]['option_labels'] = 'ABCDE'
    with pytest.raises(ValueError, match='ABCD'): summarize_records(rows)


def test_invalid_outputs_are_abstentions_in_engine_features_and_report():
    backend = ScriptedBackend(['#### E', '#### E', '#### A', '#### B',
                               '#### E', '#### A', '#### A', '#### A'])
    row = run_question('Question', backend, count=4, rounds=2, topology='dynamic',
                       controller=HeuristicController(), answer_format='option', option_labels='ABCD')
    assert [r['answer'] for r in row['trace'][0]['responses']] == [None, None, 'A', 'B']
    assert row['final_answers'] == [None, 'A', 'A', 'A'] and row['prediction'] == 'A'
    feature = row['trace'][1]['candidate_features']
    index = feature['edges'].index((0, 1))
    assert feature['values'][index][0:2] == [0., 0.]
    cfg = config()
    cfg.update(topology='heuristic', split='test')
    row.update(config=cfg, benchmark='mmlu', split='test', subject='algebra',
               dataset_provenance={'subject': 'algebra'}, item_id='invalid-example', ground_truth='A', correct=True)
    report = summarize_records([row])['groups'][0]
    assert report['final_invalid_agent_answers'] == 1 and report['all_round_invalid_agent_answers'] == 3


def test_fetch_installs_only_verified_streamed_bytes(sources, monkeypatch):
    path = sources[0] / 'test.parquet'
    original = path.read_bytes()
    path.write_bytes(b'bad cache')
    import io
    def download(url, **kwargs):
        assert '/resolve/' + 'b' * 40 + '/all/test-' in url
        assert kwargs['timeout'] > 0 and kwargs['context'].check_hostname
        return io.BytesIO(original)
    monkeypatch.setattr('src.mmlu_data.urlopen', download)
    report = fetch_sources(*sources)
    assert report['test'] == 'downloaded_verified' and path.read_bytes() == original
    path.write_bytes(b'bad cache')
    monkeypatch.setattr('src.mmlu_data.urlopen', lambda *a, **k: io.BytesIO(b'invalid download'))
    with pytest.raises(ValueError, match='cache not replaced'): fetch_sources(*sources)
    assert path.read_bytes() == b'bad cache' and not path.with_suffix('.parquet.tmp').exists()
