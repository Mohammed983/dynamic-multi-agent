"""Final cohort separation, all-domain exclusions, scoring and funding boundary."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.arithmetic_data import object_hash
from src.methods.g_designer import final, study
from src.methods.g_designer.policy import Policy
from src.methods.g_designer.training import question_hash
from src.openai_client import MODEL
from src.paired_execution import publish

PRICE=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600)


@pytest.fixture
def deployment(tmp_path,monkeypatch):
    items=[dict(key=f'{b}/test/{j}',benchmark=b,question=f'Public {b} {j}',split='test',
                answer_format='code' if b=='humaneval' else 'numeric',option_labels='ABCDE')
           for b,n in final.final_cohort.COUNTS.items() for j in range(n)]
    refs={i['key']:i['key'] if i['benchmark']=='humaneval' else '6' for i in items}
    cohort=dict(cohort_id='cohort',humaneval_prepared='test-assets')
    monkeypatch.setattr(final.final_cohort,'build',lambda p:(cohort,items,refs))
    monkeypatch.setattr(final.final_cohort,'check',lambda *a,**kw:(cohort,items,refs))
    def prepare(config,output):
        output.mkdir()
        for name in ('manifest.json',*final.final_cohort.FILES):(output/name).write_text('{}')
    monkeypatch.setattr(final.final_cohort,'prepare',prepare)
    monkeypatch.setattr(final,'Source',lambda p:type('Source',(),{'audit':lambda self:{'upstream':'bytes'}})())
    monkeypatch.setattr(final,'code_digest',lambda:'executable')
    monkeypatch.setattr(final,'evaluator_source_hash',lambda:'evaluator')
    monkeypatch.setattr(final,'settings',lambda x:x)
    monkeypatch.setattr(study,'validate_bindings',lambda p,i:study.checkpoint_bindings(p))
    bindings,artifacts={},{}
    for b in Policy().support():
        p=tmp_path/b;p.mkdir();bindings[b]=str(p)
        for name in ('training_rows.jsonl','training_manifest.json','training_events.jsonl'):
            (p/name).write_text(json.dumps(dict(benchmark=b))+'\n')
        artifacts[str(p)]=dict(checkpoint_id=b,provenance=dict(training_keys=[b+'/train'],
            training_question_hashes=[question_hash('Training '+b)]))
    monkeypatch.setattr(final.checkpoint,'inspect',lambda p:artifacts[str(p)])
    monkeypatch.setattr('src.openai_client.OpenAILLM',lambda **kw:pytest.fail('provider created in offline preparation'))
    kwargs=dict(checkpoints=bindings,upstream_path=tmp_path,embedding_path=tmp_path,tool_context='local',
                tool_image='image',evaluator={},generation=dict(model=MODEL,temperature=1,max_output_tokens=2048,
                timeout=60,minimum_request_interval_seconds=5,pricing=PRICE),budget_usd='15')
    return kwargs,items,artifacts


def test_prepare_exact_final_membership_and_all_domain_exclusions(tmp_path,deployment):
    kwargs,items,artifacts=deployment
    path=tmp_path/'plan'
    result=final.prepare(path,**kwargs)
    assert result['counts']==final.final_cohort.COUNTS and result['nominal_calls']==29718
    assert result['humaneval_split']=='test' and not result['authorized']
    plan,loaded,refs=study.check(path)
    assert loaded==items and len(loaded)==2286 and len(refs)==2286
    audit=json.loads((path/'checkpoint_exclusions.json').read_text())
    assert len(audit['benchmarks'])==6
    assert all(v['compared_test_questions']==2286 and not v['key_overlap'] and not v['question_overlap']
               for v in audit['benchmarks'].values())
    assert 'reference' not in loaded[0]
    assert plan['humaneval_split']=='test' and plan['smoke_keys']==[]
    with pytest.raises(ValueError,match='fresh'):final.prepare(path,**kwargs)


@pytest.mark.parametrize('kind',['key','question'])
def test_cross_benchmark_training_exposure_rejected(tmp_path,deployment,kind):
    kwargs,items,artifacts=deployment
    # A GSM checkpoint overlapping a HumanEval test item must also fail.
    target=next(i for i in items if i['benchmark']=='humaneval')
    p=artifacts[kwargs['checkpoints']['gsm8k']]['provenance']
    if kind=='key':p['training_keys']=[target['key']]
    else:p['training_question_hashes']=[question_hash('  '+target['question']+'  ')]
    with pytest.raises(ValueError,match='overlaps final-test'):
        final.prepare(tmp_path/'plan',**kwargs)
    assert not (tmp_path/'plan').exists()


def test_final_split_and_source_and_exclusion_tampering_rejected(tmp_path,deployment,monkeypatch):
    kwargs,_,_=deployment
    path=tmp_path/'plan';final.prepare(path,**kwargs)
    m=json.loads((path/'manifest.json').read_text())
    changed=deepcopy(m);changed['humaneval_split']='validation'
    changed['plan_id']=object_hash({k:v for k,v in changed.items() if k!='plan_id'})
    (path/'manifest.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='split'):final.check(path)
    (path/'manifest.json').write_text(json.dumps(m))
    monkeypatch.setattr(final,'code_digest',lambda:'changed')
    with pytest.raises(ValueError,match='source changed'):final.check(path)
    monkeypatch.setattr(final,'code_digest',lambda:'executable')
    (path/'checkpoint_exclusions.json').write_text('{}')
    with pytest.raises(ValueError,match='audit changed'):final.check(path)


def test_development_authorization_and_execution_reject_final_plan(tmp_path,deployment):
    kwargs,_,_=deployment
    path=tmp_path/'plan';final.prepare(path,**kwargs)
    for stage in ('smoke','remaining'):
        with pytest.raises(ValueError,match='separate final execution'):
            study.authorize(path,tmp_path/'evaluation_approval.json',funding_confirmed=True,stage=stage,smoke_reviewed=True)
        with pytest.raises(ValueError,match='separate final execution'):
            study.run(path,tmp_path/'run',authorization_file=tmp_path/'missing.json',stage=stage)
    assert not (tmp_path/'run').exists()


def test_scoring_final_humaneval_selects_test_tasks_and_never_validation(tmp_path,monkeypatch):
    item=dict(key='humaneval/test',benchmark='humaneval',question='def add(a, b):\n',answer_format='code')
    plan=dict(schema=3,plan_id='final',budget_nano_usd=100000000,generation=dict(pricing=PRICE,
        max_output_tokens=2048,minimum_request_interval_seconds=0),nominal_calls=13,
        evaluator={},evaluator_source_sha256='evaluator',humaneval_prepared='test-assets')
    monkeypatch.setattr(study,'check',lambda *a,**kw:(plan,[item],{item['key']:'HumanEval/heldout'}))
    journal=study.ledger(tmp_path,plan)
    journal.memo(item['key']+'/result',{},lambda:dict(invalid=False,text='    return a + b\n'))
    monkeypatch.setattr('src.code_evaluator.evaluator_source_hash',lambda:'evaluator')
    monkeypatch.setattr(study,'parse_continuation',lambda *a:type('Parsed',(),dict(extraction_status='extracted',continuation='    return a + b\n'))())
    splits=[]
    def tasks(path,split):
        splits.append(split);assert split=='test'
        return {'HumanEval/heldout':{'task_id':'HumanEval/heldout'}}
    monkeypatch.setattr('src.humaneval_data.evaluator_tasks',tasks)
    class Evaluator:
        def __init__(self,config):pass
        def evaluate(self,task,body):
            assert task['task_id']=='HumanEval/heldout'
            return dict(passed=True,status='passed')
    monkeypatch.setattr('src.code_evaluator.ContainerEvaluator',Evaluator)
    monkeypatch.setattr(study,'report',lambda root:{})
    study.score(tmp_path)
    before=journal.path.read_bytes();study.score(tmp_path)
    assert journal.path.read_bytes()==before and splits==['test']
    assert study.ledger(tmp_path,plan).artifacts[item['key']+'/score']['value']['correct']


@pytest.mark.parametrize('wrong_membership',[False,True])
def test_local_preflight_binds_test80_and_executes_only_toy(tmp_path,deployment,monkeypatch,wrong_membership):
    kwargs,items,_=deployment
    path=tmp_path/'plan';final.prepare(path,**kwargs)
    monkeypatch.setattr(final.checkpoint,'load',lambda p:None)
    monkeypatch.setattr('src.methods.g_designer.tools.PublicTools',lambda *a:None)
    wanted={i['key'] for i in items if i['benchmark']=='humaneval'}
    def tasks(root,split):
        assert split=='test'
        return {k:{} for k in (wanted- {next(iter(wanted))} if wrong_membership else wanted)}
    monkeypatch.setattr('src.humaneval_data.evaluator_tasks',tasks)
    calls=[]
    class Evaluator:
        def __init__(self,config):pass
        def evaluate(self,task,body):
            calls.append(task['task_id']);assert task['task_id']=='GDesignerPreflight/add'
            from src.code_support import parse_continuation
            parsed=parse_continuation(task['prompt'],body)
            assert parsed.extraction_status=='extracted' and parsed.syntax_status=='valid'
            return dict(passed=True)
    monkeypatch.setattr('src.code_evaluator.ContainerEvaluator',Evaluator)
    if wrong_membership:
        with pytest.raises(ValueError,match='test-80'):final.preflight(path)
        assert calls==[]
    else:
        result=final.preflight(path)
        assert result['evaluator_tasks']==80 and result['provider_calls_made']==0
        assert calls==['GDesignerPreflight/add']


def test_frozen_pricing_metadata_is_preserved_and_wrong_rates_rejected(tmp_path,deployment):
    kwargs,_,_=deployment
    kwargs=deepcopy(kwargs)
    kwargs['generation']['pricing'].update(checked_on='2026-11-30',source='https://developers.openai.com/api/docs/models/gpt-4o-mini')
    final.prepare(tmp_path/'valid',**kwargs)
    m=json.loads((tmp_path/'valid/manifest.json').read_text())
    assert m['generation']['pricing']==kwargs['generation']['pricing']
    kwargs['generation']['pricing']['input_nano_usd_per_token']=0
    with pytest.raises(ValueError,match='reviewed'):final.prepare(tmp_path/'wrong',**kwargs)
