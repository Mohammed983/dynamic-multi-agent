"""Held-out membership, funding separation and six-adapter offline lifecycle."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil

import pytest
import yaml

from src import final_cohort, single_agent_poc as poc
from src.methods.dytopo import final, plan, study
from src.method_protocol import TaskView
from src.paired_execution import read_json, publish
from test_dytopo_execution import Backend
from test_dytopo_protocol import Encoder


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    if not (plan.ROOT/'data/prepared/humaneval_v2/manifest.json').exists():
        pytest.skip('Explicit local locked benchmark preparation required.')
    output=tmp_path_factory.mktemp('final-plan')/'plan'
    final.prepare(plan.ROOT/'configs/dytopo_final.yaml',output)
    return output


def test_exact_2286_membership_and_development_exclusion(prepared):
    p,items,refs=final.check(prepared)
    assert p['counts']==final_cohort.COUNTS and len(items)==len(refs)==2286
    assert all(i['split']=='test' and 'reference' not in i for i in items)
    mm=yaml.safe_load((plan.ROOT/'configs/mmlu_test_153.yaml').read_text())
    he=yaml.safe_load((plan.ROOT/'configs/humaneval_sources_v2.yaml').read_text())
    assert [i['item_id'] for i in items if i['benchmark']=='mmlu']==mm['question_ids']
    assert [i['item_id'] for i in items if i['benchmark']=='humaneval']==he['split_membership']['test']
    assert p['nominal_call_cap']==92240 and p['bounds']['minimum_complete_call_count']==9224
    assert p['bounds']['context_envelope_nano_usd']>p['budget_nano_usd']
    assert final_cohort.check(prepared/'cohort')[0]['historical_development_overlap']==[]


def test_all_2286_initial_prompts_are_public_and_within_dispatch_bounds(prepared):
    p,items,_=final.check(prepared)
    from src.methods.dytopo import prompts
    from src.methods.dytopo.schemas import roles
    for item in items:
        task=TaskView.from_item({**item,'reference':'PRIVATE_REFERENCE_CANARY','test':'HIDDEN_TEST_CANARY','canonical_solution':'CANONICAL_CANARY'})
        for role in roles(task):
            system,user=prompts.worker(task,role,prompts.INITIAL_GOAL,[],0)
            assert 'CANARY' not in system+user
            bound=len(system.encode())+len(user.encode())+len('systemuser')+1024
            assert bound+2048<=p['max_context_tokens']


def test_tampered_membership_and_stale_source_are_rejected(prepared,tmp_path,monkeypatch):
    copied=tmp_path/'plan'
    shutil.copytree(prepared,copied)
    with (copied/'cohort/questions.jsonl').open('a') as f:
        f.write('{}\n')
    with pytest.raises(ValueError,match='cohort changed'):
        final.check(copied)
    monkeypatch.setattr(final,'source_identity',lambda:'different')
    with pytest.raises(ValueError,match='source/dependencies changed'):
        final.check(prepared)


def test_final_funding_is_separate_and_precedes_provider(prepared,tmp_path):
    def forbidden(*a,**k):
        pytest.fail('Unapproved provider/encoder construction')
    with pytest.raises(ValueError,match='authorization'):
        final.run(prepared,tmp_path/'run',backend_factory=forbidden,encoder_factory=forbidden)
    with pytest.raises(ValueError,match='separate dytopo_final'):
        study.authorize(prepared,tmp_path/'wrong_approval.json',funding_confirmed=True)
    with pytest.raises(ValueError,match='funding'):
        final.authorize(prepared,tmp_path/'test_approval.json')
    p=final.check(prepared)[0]
    receipt=tmp_path/'development_approval.json'
    publish(receipt,dict(schema_version=1,method='dytopo',stage='remaining',plan_id=p['plan_id'],model=poc.MODEL,
                         budget_nano_usd=p['budget_nano_usd'],approved=True,funding_confirmed=True))
    with pytest.raises(ValueError,match='receipt mismatch'):
        final.run(prepared,tmp_path/'run',authorization_file=receipt,backend_factory=forbidden,encoder_factory=forbidden)


def test_six_adapters_final_score_test_split_and_completed_resume(prepared,tmp_path,monkeypatch):
    p,items,refs=final.check(prepared)
    chosen=[next(i for i in items if i['benchmark']==name) for name in poc.NAMES]
    # Representative six-item execution fixture; membership tests above check all 2,286.
    monkeypatch.setattr(final,'check',lambda *a,**k:(deepcopy(p),chosen,refs))
    monkeypatch.setattr(final,'preflight',lambda _:None)
    monkeypatch.setattr('src.method_execution.time.sleep',lambda _:None)
    output=tmp_path/'run'
    approval=tmp_path/'final_approval.json'
    final.authorize(prepared,approval,funding_confirmed=True)
    class InvalidFirst(Backend):
        def generate_request(self,request):
            completion=super().generate_request(request)
            assert 'HIDDEN_TEST_CANARY' not in str(request.messages)
            if len(self.calls)==1:
                from dataclasses import replace
                return replace(completion,text='invalid JSON')
            return completion
    backend=InvalidFirst()
    r=final.run(prepared,output,authorization_file=approval,backend_factory=lambda **_:backend,encoder_factory=lambda *_:Encoder())
    assert r['physical_calls']==len(backend.calls)==211
    assert r['benchmarks']['gsm8k']['statuses']=={'invalid_protocol':1}
    assert sum(b['completed'] for b in r['benchmarks'].values())==6
    assert r['evaluation_split']=='test' and not r['complete']
    called=[]
    code=next(i for i in chosen if i['benchmark']=='humaneval')
    def tasks(root,split):
        called.append((str(root),split))
        assert split=='test' and 'humaneval_v2' in str(root)
        return {refs[code['key']]:dict(task_id=refs[code['key']],prompt=code['question'],test='HIDDEN_TEST_CANARY')}
    class Evaluator:
        def __init__(self,cfg):self.cfg=cfg
        def evaluate(self,task,prediction):
            return dict(passed=True,status='passed',task_id=task['task_id'],
                        program_sha256=hashlib.sha256((task['prompt']+prediction).encode()).hexdigest(),
                        environment=dict(settings=self.cfg,evaluator_source_sha256=p['evaluator_source_sha256']))
    monkeypatch.setattr(study,'evaluator_tasks',tasks)
    monkeypatch.setattr(study,'ContainerEvaluator',Evaluator)
    scored=study.score(prepared,output)
    assert called and scored['complete'] and sum(b['scored'] for b in scored['benchmarks'].values())==6
    def forbidden(*a,**k):pytest.fail('Completed resume regenerated')
    replay=final.run(prepared,output,authorization_file=approval,resume=True,backend_factory=forbidden,encoder_factory=forbidden)
    assert replay['physical_calls']==211
    assert study.score(prepared,output)==scored
    assert all(0<=b['accuracy_lower_bound']<=b['accuracy_upper_bound']<=1 for b in scored['benchmarks'].values())


def test_unknown_usage_blocks_resume_before_provider_construction(prepared,tmp_path,monkeypatch):
    p,items,refs=final.check(prepared)
    monkeypatch.setattr(final,'check',lambda *a,**k:(deepcopy(p),items[:1],refs))
    monkeypatch.setattr('src.method_execution.time.sleep',lambda _:None)
    approval=tmp_path/'final_approval.json'
    final.authorize(prepared,approval,funding_confirmed=True)
    backend=Backend()
    backend.unknown=True
    output=tmp_path/'run'
    with pytest.raises(RuntimeError,match='Missing usage'):
        final.run(prepared,output,authorization_file=approval,backend_factory=lambda **_:backend,encoder_factory=lambda *_:Encoder())
    assert len(backend.calls)==1
    def forbidden(*a,**k):pytest.fail('Ambiguous request retried')
    with pytest.raises(RuntimeError,match='Unresolved final-test call'):
        final.run(prepared,output,authorization_file=approval,resume=True,backend_factory=forbidden,encoder_factory=forbidden)


def test_historical_evidence_remains_readable():
    root=plan.ROOT/'results/dytopo_minimum_validation_20261201/run'
    if not root.exists():
        pytest.skip('Local historical live evidence not installed.')
    report=study.report(root,current=False)
    assert report['physical_calls']==212
    assert sum(b['scored'] for b in report['benchmarks'].values())==27


def test_local_preflight_uses_valid_public_toy_scaffold(prepared,monkeypatch):
    from src.code_support import parse_continuation
    import src.code_evaluator as evaluator
    class LocalEncoder:
        def __init__(self,*a):pass
        def encode(self,texts):
            import numpy as np
            return np.ones((len(texts),384),dtype=np.float32)
    class ToyEvaluator:
        def __init__(self,cfg):self.environment={'settings':cfg}
        def evaluate(self,task,body):
            assert task['task_id']=='DyTopoPreflight/sum'
            assert parse_continuation(task['prompt'],body).syntax_status=='valid'
            return dict(passed=True)
    monkeypatch.setattr(final,'MiniLMEncoder',LocalEncoder)
    monkeypatch.setattr(evaluator,'ContainerEvaluator',ToyEvaluator)
    result=final.local_preflight(prepared)
    assert result['provider_calls_made']==0 and result['final_test_outputs_generated']==0
