"""Final membership/contract boundaries and synthetic no-paid-call lifecycle."""
from pathlib import Path
from types import SimpleNamespace
import json,math
import pytest
import torch

from src import single_agent_poc as poc
from src.arithmetic_data import digest
from src.method_protocol import MethodCompletion
from src.methods.st_evo import final,final_plan,final_contract,planning,artifacts,study
from src.code_support import parse_continuation


def public(key='toy/a'):
    return dict(key=key,item_id=key,benchmark='humaneval',question='def add(a, b):\n    """Return the sum."""\n',
                split='test',provenance={},answer_format='code',option_labels='ABCDE')


@pytest.mark.parametrize('text', ['    return a + b\n','```python\n    return a + b\n```',
                                 'Explanation\n```python\n    return a + b\n```',
                                 '```python\n    return a + b\n```\n```python\n    return 0\n```',
                                 'def add(a,b):\n    return a+b', '    return ('])
def test_final_parser_matches_original_single_agent(text):
    item=public();expected=poc._parsed(item,text)
    actual=final_contract.parse_final(item,text,False,'stop')
    assert {k:v for k,v in actual.items() if k!='extractor_version'}==expected


@pytest.mark.parametrize('refusal,reason',[(True,'stop'),(False,'length'),(False,'content_filter')])
def test_final_parser_does_not_salvage_refusal_or_truncation(refusal,reason):
    assert final_contract.parse_final(public(),'    return a+b',refusal,reason)['invalid']


def test_self_contained_contract_applies_to_peers_and_final_without_private_inputs():
    item=public()
    for last in (False,True):
        request=final_contract.build_request(item,2,0,[(1,'A peer proposal')],[],final=last)
        assert 'every required import and helper function inside' in request.messages[0]['content']
        assert 'peer messages are not available' in request.messages[0]['content']
        assert 'public examples' in request.messages[0]['content']
    with pytest.raises(ValueError,match='private fields'):
        final_contract.build_request(item|{'test':'PRIVATE'},0,0,[],[])
    code='    import math\n    def helper(x):\n        return math.floor(x)\n    return helper(a+b)\n'
    assert parse_continuation(item['question'],code).syntax_status=='valid'
    over='\n'.join('    '+line if line.strip() else line for line in code.splitlines())
    aligned=parse_continuation(item['question'], over)
    assert aligned.syntax_status=='valid' and aligned.continuation==code.rstrip('\n')


def test_final_evaluator_uses_test_partition_only(monkeypatch):
    seen=[]
    monkeypatch.setattr(study,'ContainerEvaluator',lambda cfg:SimpleNamespace(environment={'evaluator_source_sha256':'e'}))
    monkeypatch.setattr(study,'evaluator_tasks',lambda root,split:seen.append(split) or {})
    plan=dict(phase='final_test',evaluation_split='test',evaluator={},evaluator_source_sha256='e',humaneval_prepared='v2')
    study._evaluator(plan,[public()]);assert seen==['test']
    with pytest.raises(ValueError,match='test partition'):
        study._evaluator(plan|{'evaluation_split':'validation'},[public()])


def test_frozen_smoke_and_config():
    cfg=final_plan.configuration();assert cfg['tools']=='disabled' and cfg['recovery_call_allowance']==0
    items=[public(f'{name}/{i}')|{'benchmark':name} for name in poc.NAMES for i in range(4)]
    assert len(final_plan.smoke_keys(items))==12
    assert final_plan.smoke_keys(items)==[f'{name}/{i}' for name in poc.NAMES for i in range(2)]


@pytest.fixture
def fixture_final(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    plan_path=tmp_path/'plan';(plan_path/'checkpoints').mkdir(parents=True)
    scheduler=artifacts.new_scheduler(42)
    from src.methods.st_evo.memory import TrajectoryMemory
    artifacts.save_checkpoint(plan_path/'checkpoints/humaneval.pt',scheduler,TrajectoryMemory(),benchmark='humaneval',
                              provenance={'training_keys':[]},seed=42,updates=1,training_complete=True)
    items=[public('humaneval/toy-a'),public('humaneval/toy-b')]
    cfg=planning.configuration({'config':poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')},'10')
    cfg['minimum_request_interval_seconds']=0
    plan=dict(plan_id='fixture-final',profile=final_plan.PROFILE,phase='final_test',evaluation_split='test',
              config=cfg,smoke_keys=[items[0]['key']],nominal_calls=26,recovery_call_allowance=0,seed=42,
              evaluator={},evaluator_source_sha256='fixture',humaneval_prepared='v2',files={},training_accounting={})
    embeddings=dict(vectors={artifacts.text_key(t):torch.randn(384).tolist() for t in artifacts.embedding_texts(items)})
    monkeypatch.setattr(final_plan,'check',lambda *a,**kw:(plan,items,{i['key']:i['item_id'] for i in items},embeddings))
    seen=[]
    class Backend:
        count=0
        unknown=False
        truncated=False
        def generate_request(self,request):
            seen.append(request);self.count+=1
            text='```python\n    return a + b\n```' if 'Final decision maker' in request.messages[0]['content'] else 'Public analysis and proposed code.'
            return MethodCompletion(text, None if self.unknown else dict(input_tokens=10,output_tokens=5,total_tokens=15,cached_input_tokens=0),
                   poc.MODEL,'fixture','length' if self.truncated and self.count==1 else 'stop',False,
                   [dict(top_logprobs=[dict(logprob=math.log(.5)),dict(logprob=math.log(.5))])],.01)
        def close(self):pass
    backend=Backend();monkeypatch.setattr(study,'OpenAIMethodLLM',lambda **kw:backend)
    class Evaluator:
        environment={'evaluator_source_sha256':'fixture'}
        def evaluate(self,task,prediction):
            return dict(passed=prediction is not None,status='passed' if prediction is not None else 'extraction_failure')
    monkeypatch.setattr(study,'ContainerEvaluator',lambda cfg:Evaluator())
    monkeypatch.setattr(study,'evaluator_tasks',lambda root,split:{i['item_id']:{'test':'PRIVATE_TEST_SENTINEL'} for i in items})
    return SimpleNamespace(plan=plan,path=plan_path,items=items,root=tmp_path/'run',backend=backend,seen=seen)


def test_smoke_remaining_shared_parser_frozen_checkpoint_and_keyless_resume(fixture_final,tmp_path):
    s=fixture_final;before=digest(s.path/'checkpoints/humaneval.pt')
    receipt=tmp_path/'smoke_approval.json';final.authorize(s.path,receipt,funding_confirmed=True)
    result=final.run(s.path,s.root,authorization_file=receipt)
    assert result['benchmarks']['humaneval']['correct']==1 and len(s.seen)==13
    assert 'PRIVATE_TEST_SENTINEL' not in str(s.seen)
    assert digest(s.path/'checkpoints/humaneval.pt')==before
    remaining=tmp_path/'remaining_approval.json';final.authorize(s.path,remaining,funding_confirmed=True,stage='remaining',smoke_reviewed=True)
    result=final.run(s.path,s.root,stage='remaining',authorization_file=remaining)
    assert result['benchmarks']['humaneval']['correct']==2 and len(s.seen)==26
    hashes={name:digest(s.root/name) for name in ('calls.jsonl','outcomes.jsonl','scores.jsonl')}
    final.run(s.path,s.root);final.run(s.path,s.root,stage='remaining')
    assert hashes=={name:digest(s.root/name) for name in hashes} and len(s.seen)==26
    assert digest(s.path/'checkpoints/humaneval.pt')==before


def test_receipt_separation_and_no_generation_without_funding(fixture_final,tmp_path):
    s=fixture_final
    with pytest.raises(ValueError,match='funding'):
        final.authorize(s.path,tmp_path/'no_approval.json')
    with pytest.raises(ValueError,match='authorization'):
        final.run(s.path,s.root)
    receipt=tmp_path/'old_approval.json';final.authorize(s.path,receipt,funding_confirmed=True)
    value=json.loads(receipt.read_text());value['phase']='evaluation';receipt.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='incompatible'):
        final.run(s.path,s.root,authorization_file=receipt)
    assert not s.seen


def test_known_invalid_intermediate_is_retained_and_next_question_continues(fixture_final,tmp_path):
    s=fixture_final;s.backend.truncated=True;s.plan['smoke_keys']=[i['key'] for i in s.items]
    receipt=tmp_path/'smoke_approval.json';final.authorize(s.path,receipt,funding_confirmed=True)
    result=final.run(s.path,s.root,authorization_file=receipt)
    assert len(s.seen)==14 and result['benchmarks']['humaneval']['scored']==2
    assert result['benchmarks']['humaneval']['correct']==1 and result['benchmarks']['humaneval']['invalid']==1
    before=digest(s.root/'calls.jsonl');final.run(s.path,s.root)
    assert digest(s.root/'calls.jsonl')==before and len(s.seen)==14


def test_unknown_usage_stops_without_next_question_or_retry(fixture_final,tmp_path):
    s=fixture_final;s.backend.unknown=True;s.plan['smoke_keys']=[i['key'] for i in s.items]
    receipt=tmp_path/'smoke_approval.json';final.authorize(s.path,receipt,funding_confirmed=True)
    with pytest.raises(RuntimeError):final.run(s.path,s.root,authorization_file=receipt)
    assert len(s.seen)==1
    with pytest.raises(RuntimeError):final.run(s.path,s.root,authorization_file=receipt)
    assert len(s.seen)==1


def test_checkpoint_audit_rejects_cross_task_duplicate_test_text(monkeypatch,tmp_path):
    # Distinct IDs and benchmarks still cannot give one question both roles.
    training=public('gsm8k/training')|{'benchmark':'gsm8k','split':'train'}
    test=public('humaneval/held-out')
    payload=dict(provenance={'selection':dict(count=40,seed=42,development=8),
                            'training_keys':[training['key']], 'training_plan_id':'old',
                            'training_manifest':{'prompt_version':'old'},'training_accounting':{}},updates=10)
    monkeypatch.setattr(planning,'_training_partitions',lambda *a:None)
    monkeypatch.setattr(planning,'verify_training_checkpoint',lambda *a,**kw:None)
    monkeypatch.setattr(planning,'_select_training',lambda *a,**kw:([] if kw['internal_holdout'] else [training],{},{}))
    monkeypatch.setattr(artifacts,'load_checkpoint',lambda *a,**kw:(None,None,payload))
    with pytest.raises(ValueError,match='overlaps'):
        final_plan.checkpoint_audit({n:tmp_path/n for n in poc.NAMES},{},[test],'encoder')
