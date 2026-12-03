"""Frozen-profile provenance and partition checks without model/API calls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from src import single_agent_poc as poc
from src.arithmetic_data import object_hash, digest
from src.method_cohort import load_frozen_cohort
from src.methods.st_evo import planning, artifacts
from src.methods.st_evo.prompts import VERSION


def public():
    return [dict(key=f'gsm8k/train{i}',benchmark='gsm8k',item_id=f'train{i}',question=f'Fixture training {i}',split='train',
                 answer_format='numeric',option_labels='ABCDE',prompt_style='default',provenance={}) for i in range(4)]


def embedding(items):
    return dict(schema_version=1,model='sentence-transformers/all-MiniLM-L6-v2',revision='a'*40,
                prompt_version=VERSION,fixture=True,model_files={'fixture':'b'*64},
                vectors={artifacts.text_key(t):[.1]*384 for t in artifacts.embedding_texts(items)})


def test_embedding_exact_text_binding_fixture_and_nonfinite_rejection():
    items=public(); value=embedding(items)
    with pytest.raises(ValueError,match='provenance'): artifacts.validate_embeddings(value,items)
    artifacts.validate_embeddings(value,items,allow_fixture=True)
    changed=deepcopy(items);changed[0]['question']='different prompt bytes'
    with pytest.raises(ValueError,match='exact-text'): artifacts.validate_embeddings(value,changed,allow_fixture=True)
    value['vectors'][artifacts.text_key(items[0]['question'])][0]=float('nan')
    with pytest.raises(ValueError): artifacts.validate_embeddings(value,items,allow_fixture=True)


@pytest.fixture
def synthetic_plan(tmp_path,monkeypatch):
    items=public();refs={i['key']:'6' for i in items};audit={'fixture':'partition audit'}
    original=tmp_path/'cohort';original.mkdir()
    for file in ('manifest.json','questions.jsonl','references.jsonl','prompts.jsonl'):
        (original/file).write_text('{}\n')
    cfg=poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')
    cohort=dict(config=cfg,evaluator={},evaluator_source_sha256='fixture',smoke_keys=[])
    monkeypatch.setattr(planning,'load_frozen_cohort',lambda *a,**kw:(cohort,[],{}))
    monkeypatch.setattr(planning,'training_selection',lambda *a,**kw:(deepcopy(items),dict(refs),dict(audit)))
    monkeypatch.setattr(planning,'code_digest',lambda:'synthetic-source')
    monkeypatch.setattr(planning,'validate_embeddings',lambda a,i:artifacts.validate_embeddings(a,i,allow_fixture=True))
    vec=tmp_path/'embeddings.json';vec.write_text(json.dumps(embedding(items)))
    root=tmp_path/'plan'
    summary=planning.prepare(original,vec,root,budget_usd='10',benchmark='gsm8k',count=4)
    return root,summary


def test_offline_prepare_check_and_hash_inventory(synthetic_plan):
    root,summary=synthetic_plan
    plan,items,refs,_=planning.check(root)
    assert plan['selected_count']==4 and plan['nominal_calls']==52
    assert summary['live_calls_authorized'] is False
    assert len(plan['files'])==7 and len(refs)==4
    (root/'items.json').write_text('[]')
    with pytest.raises(ValueError,match='hash mismatch'): planning.check(root)


@pytest.mark.parametrize('change',['labels','split','profile','missing_file'])
def test_semantic_tamper_cannot_pass_by_rehashing_manifest(synthetic_plan,change):
    root,_=synthetic_plan; path=root/'manifest.json';plan=json.loads(path.read_text())
    if change in {'labels','split'}:
        target=root/('references.json' if change=='labels' else 'items.json')
        value=json.loads(target.read_text())
        if change=='labels': value[next(iter(value))]='SECRET WRONG LABEL'
        else: value[0]['split']='validation'
        target.write_text(json.dumps(value));plan['files'][target.name]=digest(target)
    elif change=='profile': plan['config']['temperature']=.1
    else: plan['files'].pop('embeddings.json')
    plan['plan_id']=object_hash({k:v for k,v in plan.items() if k!='plan_id'})
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError): planning.check(root)


def test_checkpoint_membership_and_training_update_count_are_rebuilt(monkeypatch):
    items=public();audit={'fixture':'audit'}
    monkeypatch.setattr(planning,'training_selection',lambda *a,**k:(items,{},audit))
    def json_hash(value):
        return hashlib.sha256((json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest()
    cfg=poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')
    cohort=dict(config=cfg)
    manifest=dict(profile=planning.PROFILE,upstream_commit=planning.UPSTREAM_COMMIT,prompt_version=VERSION,
                  phase='training',benchmark='gsm8k',selection=dict(count=4,seed=42,development=8),
                  audit=audit,encoder_identity='encoder',config=planning.configuration(cohort,'10'),
                  files={'items.json':json_hash(items),'references.json':json_hash({})})
    manifest['plan_id']=object_hash(manifest)
    provenance=dict(selection=dict(count=4,seed=42,development=8),cohort_manifest_sha256=planning.EXPECTED_MANIFEST,
                    encoder_identity='encoder',training_keys=[i['key'] for i in items],audit=audit,
                    training_manifest=manifest,training_plan_id=manifest['plan_id'])
    payload=dict(provenance=provenance,updates=1)
    planning.verify_training_checkpoint(payload,cohort,'gsm8k','encoder')
    payload['updates']=2
    with pytest.raises(ValueError):planning.verify_training_checkpoint(payload,cohort,'gsm8k','encoder')
    payload['updates']=1;provenance['training_keys'][0]='gsm8k/heldout'
    with pytest.raises(ValueError):planning.verify_training_checkpoint(payload,cohort,'gsm8k','encoder')


def test_frozen_cohort_rejects_replaced_manifest_before_loading_provider(tmp_path):
    (tmp_path/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='original frozen'):load_frozen_cohort(tmp_path)


def test_pinned_snapshot_rejects_claimed_revision_and_changed_bytes(tmp_path, monkeypatch):
    model = tmp_path/'model'; model.mkdir()
    (model/'weights').write_bytes(b'pinned model')
    lock = tmp_path/'encoder.json'
    lock.write_text(json.dumps(dict(revision='a'*40, files={'weights':dict(sha256=digest(model/'weights'), size=12)})))
    monkeypatch.setattr(artifacts, 'ENCODER_LOCK', lock)
    assert artifacts.verify_snapshot(model, 'a'*40) == {'weights':digest(model/'weights')}
    with pytest.raises(ValueError, match='revision'):
        artifacts.verify_snapshot(model, 'b'*40)
    (model/'weights').write_bytes(b'changed byte')
    with pytest.raises(ValueError, match='inventory'):
        artifacts.verify_snapshot(model, 'a'*40)


def test_holdout_plan_binds_checkpoint_selection_and_rejects_changed_membership(synthetic_plan, monkeypatch, tmp_path):
    root, _ = synthetic_plan
    train_plan, items, _, _ = planning.check(root)
    holdout = [dict(items[0], key='gsm8k/reserved', item_id='reserved', data_role='internal_holdout')]
    vec = tmp_path/'holdout_embeddings.json'; vec.write_text(json.dumps(embedding(items+holdout)))
    payload = dict(provenance=dict(selection=train_plan['selection'], training_accounting={}))
    monkeypatch.setattr(planning, 'load_checkpoint', lambda *a, **kw:(None, None, payload))
    monkeypatch.setattr(planning, 'verify_training_checkpoint', lambda *a:None)
    monkeypatch.setattr(planning, 'training_selection', lambda *a, **kw:(deepcopy(holdout), {'gsm8k/reserved':'6'}, {'fixture':'audit'}))
    checkpoint = tmp_path/'checkpoint.pt'; checkpoint.write_bytes(b'synthetic checkpoint')
    destination = tmp_path/'holdout_plan'
    result = planning.prepare(root/'cohort', vec, destination, benchmark='gsm8k', budget_usd='3', holdout_checkpoint=checkpoint)
    checked = planning.check(destination)[0]
    assert result['phase'] == 'internal_holdout' and checked['nominal_calls'] == 13
    assert checked['selection'] == train_plan['selection'] and not checked['smoke_keys']
    holdout[0]['question'] = 'Changed membership'
    with pytest.raises(ValueError, match='membership'):
        planning.check(destination)


def test_active_humaneval_training_excludes_new_test_and_historical_exposure(monkeypatch, tmp_path):
    from src import arithmetic_data, humaneval_data, mmlu_data
    from src.benchmarks import BenchmarkItem
    historical = tmp_path/'historical'
    active = tmp_path/'active'
    monkeypatch.setattr(planning, 'ACTIVE_HUMANEVAL', active)
    def item(task, question, split):
        return BenchmarkItem(task, question, task, split, {})
    def human_items(root, name='humaneval', split='test', *a, **kw):
        if root == historical:
            return [item('exposed', 'historically exposed', split)] if split == 'validation' else []
        assert root == active
        if split == 'train':
            return [item('allowed', 'permitted training task', split),
                    item('exposed', 'historically exposed', split),
                    item('new_test', 'active test task', split)]
        return [item('new_test', 'active test task', split)] if split == 'test' else []
    for api in (humaneval_data, arithmetic_data, mmlu_data):
        monkeypatch.setattr(api, 'check_preparation', lambda *a:None)
    monkeypatch.setattr(humaneval_data, 'prepared_items', human_items)
    for api in (arithmetic_data, mmlu_data):
        monkeypatch.setattr(api, 'prepared_items', lambda *a, **kw:[])
    monkeypatch.setattr(planning, 'read_rows', lambda *a:[])
    monkeypatch.setattr(planning, 'digest', lambda path:'synthetic-source-hash')
    monkeypatch.setattr(planning.poc, 'native_source', lambda cfg, name, **kw:
                        ({'train':[], 'validation':[], 'test':[]}, {'native':'source-hash'}))
    cfg = dict(humaneval_prepared=str(historical), arithmetic_prepared=str(tmp_path),
               mmlu_prepared=str(tmp_path), gsm8k_revision='g', aqua_revision='a')
    _, eligible, inventory = planning._training_partitions(dict(config=cfg), 42)
    assert [x.item_id for x in eligible['humaneval']] == ['allowed']
    assert inventory['humaneval'] == 'synthetic-source-hash'
    assert inventory['gsm8k'] == {'native':'source-hash'}


def test_frozen_source_alias_to_same_active_preparation_is_compatible(synthetic_plan, monkeypatch, tmp_path):
    root, _ = synthetic_plan
    target = planning.ACTIVE_HUMANEVAL
    alias = tmp_path/'active_preparation_alias'
    alias.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(planning, 'ACTIVE_HUMANEVAL', alias)
    planning.check(root)
    monkeypatch.setattr(planning, 'ACTIVE_HUMANEVAL', tmp_path/'different_preparation')
    with pytest.raises(ValueError, match='Active HumanEval'):
        planning.check(root)
