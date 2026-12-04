"""HumanEval adaptation fixtures: no API, no host execution, no test-aware routing."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
import pytest
import torch

from src.method_execution import writer
from src.methods.todycomm import code, code_scoring
from src.methods.todycomm.contracts import shared_completion
from src.methods.todycomm.features import FeatureBuilder, FeatureSpec, FEATURE_SCHEMA
from src.methods.todycomm.fixtures import ScriptedBackend, VectorEncoder
from src.methods.todycomm.policy import PotentialNetwork, RecurrentPolicy, load_checkpoint
from src.methods.todycomm.recovery import Caller, run_episode
from src.methods.todycomm.schemas import Output, Settings, Task, fingerprint

SCAFFOLD = 'def increment(x):\n    """Return x plus one."""\n'
GOOD = '    return x + 1\n'
WRONG = '    return x - 1\n'


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args,**kwargs):
        pytest.fail('HumanEval adaptation attempted networking')
    monkeypatch.setattr(socket.socket,'connect',reject)
    monkeypatch.setattr(socket,'create_connection',reject)
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)


def task():
    return Task('fixture/code','humaneval',SCAFFOLD,'code')


def config():
    return dict(model=ScriptedBackend.model,max_output_tokens=2048,minimum_request_interval_seconds=0,
                context_token_limit=131072,budget_nano_usd=100000000,
                pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))


class Backend(ScriptedBackend):
    def generate_request(self,request):
        return shared_completion(self.generate(request.messages[0]['content']),self.last_response)


def assets(texts=(GOOD,WRONG)):
    encoder=VectorEncoder({t:v for t,v in [(GOOD,[1,0]),(WRONG,[0,1]),
        ('Python continuation:\n'+GOOD,[1,0]),('Python continuation:\n'+WRONG,[0,1])]})
    with torch.random.fork_rng():
        torch.manual_seed(12)
        policy=RecurrentPolicy(PotentialNetwork(17,4),identity='fixture-code',feature_schema=code.FEATURE_SCHEMA)
    return Backend(list(texts)*4),encoder,policy


def episode(root, *, backend=None, encoder=None, policy=None):
    default_backend,default_encoder,default_policy=assets()
    backend,encoder,policy=backend or default_backend,encoder or default_encoder,policy or default_policy
    with writer(root):
        caller=Caller(root,'fixture-code-execution',config(),max_calls=8,simulated=True)
        result=run_episode(task(),backend,policy,encoder,caller,settings=Settings(agents=2,rounds=2),code_adaptation=code.identity())
        return result,backend,caller.ledger.inspect()


def test_strict_public_code_extraction_and_no_host_execution(tmp_path):
    assert code.load_adaptation()['synthesis_calls']==0
    assert code.extract(task(),'```python\n'+GOOD+'```')==GOOD.rstrip('\n')
    for text in ('return x+1','Here is the code:\n'+GOOD,'def increment(x):\n    return x+1\n','    return (\n','',
                 '```python\n'+GOOD+'```\nExtra prose'):
        assert code.extract(task(),text) is None
    marker=tmp_path/'must-not-exist'
    text=f'    open({str(marker)!r}, "w").write("executed")\n    return x\n'
    assert code.extract(task(),text)==text
    assert not marker.exists()
    with pytest.raises(ValueError):
        Task.from_dict(asdict(task()) | {'test':'hidden','canonical_solution':GOOD})


def test_candidate_selection_uses_potentials_not_correctness_or_majority():
    # The deliberately wrong candidate wins; no test-aware correction is allowed.
    final=code.select(task(),[WRONG,GOOD,GOOD],[.9,.8,.8],tau=1)
    assert final['prediction']==WRONG and final['candidate_agent']==0
    assert code.select(task(),[WRONG,GOOD],[.5,.5],tau=.1)['candidate_agent']==0
    assert code.select(task(),['bad syntax',GOOD],[.9,.8],tau=1)['prediction']==GOOD
    assert code.select(task(),[None,GOOD],[.9,.1],tau=.1)['prediction'] is None
    assert code.select(task(),[GOOD,WRONG],[.8,.2],tau=.1,selected=[])['status']=='no_participants'


def test_code_feature_values_are_public_only_and_numeric_schema_is_distinct():
    _,encoder,_=assets()
    spec=FeatureSpec('code','ABCDE',2)
    assert spec.dimension==17 and spec.schema==code.FEATURE_SCHEMA and spec.schema!=FEATURE_SCHEMA
    first=(Output(0,1,GOOD,GOOD),Output(1,1,WRONG,WRONG),Output(2,1,GOOD,GOOD))
    builder=FeatureBuilder(spec,encoder)
    features=builder.build(first,first,[(0,1)],[.9,.8,.1],completed_round=1)
    np.testing.assert_allclose(features[0,:4],[1,0,1,0])
    np.testing.assert_allclose(features[1,4:8],[1,0,1,0])
    changed=first[:2]+(replace(first[2],text=WRONG,answer=WRONG),)
    np.testing.assert_array_equal(features[1],builder.build(changed,first,[(0,1)],[.9,.8,.1],completed_round=1)[1])
    invalid=(replace(first[0],answer=None),)+first[1:]
    np.testing.assert_array_equal(builder.build(invalid,first,[],[.5]*3,completed_round=1)[0,:2],[0,0])


def test_code_runtime_requires_opt_in_and_separate_policy_schema(tmp_path):
    backend,encoder,policy=assets()
    with writer(tmp_path):
        caller=Caller(tmp_path,'guard',config(),max_calls=8,simulated=True)
        with pytest.raises(ValueError,match='unsupported'):
            run_episode(task(),backend,policy,encoder,caller,settings=Settings(agents=2,rounds=2))
        policy.feature_schema=FEATURE_SCHEMA
        with pytest.raises(ValueError,match='separate code-schema policy'):
            run_episode(task(),backend,policy,encoder,caller,settings=Settings(agents=2,rounds=2),code_adaptation=code.identity())
    assert not backend.prompts


@pytest.mark.parametrize('boundary',['response','selection'])
def test_code_interruption_resume_preserves_outputs_candidate_and_spend(tmp_path,monkeypatch,boundary):
    import src.methods.todycomm.recovery as recovery
    backend,encoder,policy=assets()
    original=recovery.publish
    interrupted=[False]
    def interrupt(path,value):
        state=value.get('state',{})
        hit=(len(backend.prompts)==1 and state.get('cursor')==1) if boundary=='response' else state.get('phase')=='vote'
        if hit and not interrupted[0]:
            interrupted[0]=True
            raise KeyboardInterrupt()
        return original(path,value)
    monkeypatch.setattr(recovery,'publish',interrupt)
    with pytest.raises(KeyboardInterrupt):
        episode(tmp_path,backend=backend,encoder=encoder,policy=policy)
    monkeypatch.setattr(recovery,'publish',original)
    result,_,state=episode(tmp_path,backend=backend,encoder=encoder,policy=policy)
    count=len(backend.prompts)
    again,_,resumed=episode(tmp_path,backend=backend,encoder=encoder,policy=policy)
    assert again==result and count==len(backend.prompts)==result['logical_calls']
    assert state['known_cost_nano_usd']==resumed['known_cost_nano_usd']
    assert result['binding']['feature_schema']==code.FEATURE_SCHEMA
    assert all('####' not in p and 'function-body continuation' in p for p in backend.prompts)


def test_inactive_code_candidates_retain_source_round_and_reenter_after_resume(tmp_path,monkeypatch):
    import src.methods.todycomm.recovery as recovery
    backend,encoder,_=assets()
    class Schedule:
        identity='fixture-code-reentry'
        feature_schema=code.FEATURE_SCHEMA
        def initial_state(self,n): return torch.zeros((n,1))
        def step(self,features,hidden):
            return ((.9,.1),(.1,.9),(.5,.5))[int(hidden[0,0])],hidden+1
    settings=Settings(agents=2,rounds=3)
    original=recovery.publish
    def interrupt(path,value):
        original(path,value)
        state=value.get('state',{})
        if state.get('round')==3 and state.get('phase')=='choose': raise KeyboardInterrupt()
    with writer(tmp_path):
        caller=Caller(tmp_path,'reentry',config(),max_calls=6,simulated=True)
        monkeypatch.setattr(recovery,'publish',interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_episode(task(),backend,Schedule(),encoder,caller,settings=settings,code_adaptation=code.identity())
    monkeypatch.setattr(recovery,'publish',original)
    with writer(tmp_path):
        caller=Caller(tmp_path,'reentry',config(),max_calls=6,simulated=True)
        result=run_episode(task(),backend,Schedule(),encoder,caller,settings=settings,code_adaptation=code.identity())
    assert result['trace'][1]['retained_agents']==[1]
    assert result['trace'][1]['outputs'][1]['round']==1
    assert result['trace'][2]['outputs'][1]['round']==3
    assert 'Your previous response (round 1)' in backend.prompts[3]
    assert len(backend.prompts)==result['logical_calls']==4


def test_code_checkpoint_cannot_load_as_same_dim_numeric_checkpoint(tmp_path):
    _,encoder,policy=assets()
    weights=tmp_path/'weights.pt'
    torch.save(policy.model.state_dict(),weights)
    manifest=dict(schema_version=1,feature_schema=code.FEATURE_SCHEMA,encoder_identity=encoder.identity,
                  input_dim=17,hidden_dim=4,weights_file='weights.pt',weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  provenance=dict(kind='fixture',trained=False))
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='identity mismatch'):
        load_checkpoint(path,encoder_identity=encoder.identity,input_dim=17,allow_fixture=True)
    loaded=load_checkpoint(path,encoder_identity=encoder.identity,input_dim=17,allow_fixture=True,feature_schema=code.FEATURE_SCHEMA)
    assert loaded.feature_schema==code.FEATURE_SCHEMA


def scoring_setup(root,monkeypatch, *, passed=False):
    result,backend,state=episode(root)
    from src.code_evaluator import evaluator_source_hash, settings
    cfg=settings(dict(context='fixture',image='sha256:'+'1'*64))
    isolated=dict(task_id='HumanEval/fixture',prompt=SCAFFOLD,test='HIDDEN_TEST_CANARY',entry_point='increment')
    def loader(prepared,task_id,public,**_extra):
        assert task_id==isolated['task_id'] and public.question==SCAFFOLD
        return isolated,dict(prepared_manifest_sha256='fixture-source',source_lock_sha256='fixture-lock')
    monkeypatch.setattr(code_scoring,'evaluator_task',loader)
    class Evaluator:
        environment=dict(settings=cfg,evaluator_source_sha256=evaluator_source_hash())
        calls=[]
        def evaluate(self,task,continuation):
            self.calls.append((dict(task),continuation))
            return dict(task_id=task['task_id'],environment=self.environment,
                        program_sha256=hashlib.sha256((task['prompt']+continuation).encode()).hexdigest(),
                        status='infrastructure_error' if passed is None else 'passed' if passed else 'assertion_failure',passed=passed)
    return result,backend,state,cfg,Evaluator()


def test_isolated_scoring_only_selected_committed_candidate_and_cached_recovery(tmp_path,monkeypatch):
    result,backend,before,cfg,evaluator=scoring_setup(tmp_path,monkeypatch)
    artifact=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator)
    assert artifact['correct'] is False and artifact['benchmark_evidence'] is False
    assert [c[1] for c in evaluator.calls]==[result['final']['prediction']]
    assert all('HIDDEN_TEST_CANARY' not in p for p in backend.prompts)
    snapshots=''.join(p.read_text() for p in (tmp_path/'episodes').rglob('*.json'))
    assert 'HIDDEN_TEST_CANARY' not in snapshots
    monkeypatch.setattr(code_scoring,'ContainerEvaluator',lambda *_:pytest.fail('Cached score attempted evaluator construction'))
    assert code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg)==artifact
    assert len(evaluator.calls)==1 and len(backend.prompts)==result['logical_calls']
    assert 'known_cost_nano_usd' in before


def test_infrastructure_failure_is_unknown_and_scoring_retry_never_generates(tmp_path,monkeypatch):
    result,backend,_,cfg,evaluator=scoring_setup(tmp_path,monkeypatch,passed=None)
    first=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator)
    assert first['correct'] is None and first['status']=='scoring_pending'
    assert not (tmp_path/'code_scores'/(fingerprint(task().key)+'.json')).exists()
    assert len(list((tmp_path/'code_scores/attempts').glob('*.json')))==1
    second=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator)
    assert second['correct'] is None and len(evaluator.calls)==2
    assert len(backend.prompts)==result['logical_calls']


def test_missing_isolated_runtime_records_unknown_without_host_fallback(tmp_path,monkeypatch):
    result,backend,_,cfg,_=scoring_setup(tmp_path,monkeypatch)
    def unavailable(*_): raise RuntimeError('VM is stopped')
    monkeypatch.setattr(code_scoring,'ContainerEvaluator',unavailable)
    artifact=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg)
    assert artifact['correct'] is None and artifact['status']=='scoring_pending'
    assert artifact['evaluation']['reason']=='isolated_evaluator_preflight_failed'
    assert len(backend.prompts)==result['logical_calls']


@pytest.mark.parametrize('failure',['refusal','length'])
def test_refusal_truncation_abstain_and_invalid_selection_never_starts_evaluator(tmp_path,monkeypatch,failure):
    class Invalid(Backend):
        def generate(self,prompt):
            completion=super().generate(prompt)
            self.last_response['refusal']=failure=='refusal'
            self.last_response['finish_reason']='length' if failure=='length' else 'stop'
            return completion
    result,backend,_=episode(tmp_path,backend=Invalid([GOOD]*8))
    assert result['final']['status']=='no_valid_answers'
    assert all(o['answer'] is None for r in result['trace'] for o in r['outputs'])
    monkeypatch.setattr(code_scoring,'evaluator_task',lambda *_a, **_k:(
        dict(task_id='HumanEval/fixture',prompt=SCAFFOLD,test='hidden',entry_point='increment'),
        dict(prepared_manifest_sha256='fixture',source_lock_sha256='fixture')))
    monkeypatch.setattr(code_scoring,'ContainerEvaluator',lambda *_:pytest.fail('Invalid candidate was executed'))
    scored=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',dict(context='fixture',image='sha256:'+'1'*64))
    assert scored['correct'] is False and scored['evaluation']['status']=='no_valid_candidate'


def test_actual_v2_scoring_source_boundary_excludes_canonical_solution():
    prepared=code_scoring.DEFAULT_PREPARED
    if not prepared.exists(): pytest.skip('Pinned HumanEval v2 data is optional in source checkouts.')
    row=json.loads((prepared/'humaneval_train_questions.jsonl').read_text().splitlines()[0])
    public=Task(row['item_id'],'humaneval',row['question'],'code')
    isolated,_=code_scoring.evaluator_task(prepared,row['item_id'],public)
    assert set(isolated)=={'task_id','prompt','test','entry_point'}
    with pytest.raises(ValueError,match='scaffold'):
        code_scoring.evaluator_task(prepared,row['item_id'],replace(public,question=public.question+'# changed'))


def scoring_ledger(root, *, acknowledged=()):
    from src.methods.todycomm.parallel_execution import ConcurrentLedger
    return ConcurrentLedger(root,'fixture-code-execution',config(),max_calls=100,workers=3,
        scheduling=dict(requests_per_minute=500,reserved_tokens_per_minute=1000000,
                        minimum_start_gap_seconds=0),epoch_identity='scoring-fixture',
        acknowledged_failures=acknowledged)


class UnknownUsage:
    last_response=None
    def generate_request(self,request):
        raise RuntimeError('fixture transport failure')


def test_scoring_retains_reviewed_history_but_rejects_new_unknown_failure(tmp_path,monkeypatch):
    from src.method_execution import Ledger
    from src.methods.todycomm.contracts import request
    from src.methods.todycomm.continuation import _failures
    result,backend,_,cfg,evaluator=scoring_setup(tmp_path,monkeypatch)
    raw=Ledger(tmp_path,'fixture-code-execution',config())
    with pytest.raises(RuntimeError):raw.call('earlier/numeric/round/1/agent/0',request('public'),UnknownUsage())
    failures=_failures(raw.inspect())
    book=scoring_ledger(tmp_path,acknowledged=failures)
    before=book.path.read_bytes();held=book.inspect()['reserved_exposure_nano_usd']
    with pytest.raises(ValueError,match='provider-call evidence'):
        code_scoring.committed_episode(tmp_path,task().key)
    scored=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator,ledger=book)
    assert scored['correct'] is False and book.path.read_bytes()==before
    assert book.inspect()['reserved_exposure_nano_usd']==held==failures[0]['retained_reservation_nano_usd']
    assert len(evaluator.calls)==1 and len(backend.prompts)==result['logical_calls']
    with pytest.raises(RuntimeError):book.call('new/round/1/agent/0',request('new public'),UnknownUsage())
    with pytest.raises(ValueError,match='provider-call evidence'):
        code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator,ledger=book)
    assert len(evaluator.calls)==1


@pytest.mark.parametrize('kind',['foreign','own','untracked'])
def test_scoring_only_allows_tracked_foreign_inflight_calls(tmp_path,monkeypatch,kind):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from src.methods.todycomm.contracts import request
    result,backend,_,cfg,evaluator=scoring_setup(tmp_path,monkeypatch)
    book=scoring_ledger(tmp_path);started=threading.Event();release=threading.Event()
    class Waiting:
        def generate_request(self,req):
            started.set();assert release.wait(10)
            other=Backend([GOOD])
            return shared_completion(other.generate('public other task'),other.last_response)
    slot=(task().key if kind=='own' else 'foreign')+'/round/99/agent/0'
    with ThreadPoolExecutor(max_workers=1) as executor:
        future=executor.submit(book.call,slot,request('public other task'),Waiting())
        try:
            assert started.wait(5)
            if kind=='untracked':
                with book.condition:book.inflight.clear()
            if kind=='foreign':
                scored=code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator,ledger=book)
                assert scored['correct'] is False and len(evaluator.calls)==1
            else:
                with pytest.raises(ValueError,match='provider-call evidence'):
                    code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator,ledger=book)
                assert not evaluator.calls
        finally:release.set()
        future.result(timeout=5)


def test_code_scoring_rejects_another_execution_ledger(tmp_path,monkeypatch):
    _,_,_,cfg,evaluator=scoring_setup(tmp_path,monkeypatch)
    wrong=scoring_ledger(tmp_path/'other')
    with pytest.raises(ValueError,match='ledger differs'):
        code_scoring.score_episode(tmp_path,task().key,'HumanEval/fixture',cfg,evaluator=evaluator,ledger=wrong)
    assert not evaluator.calls


def test_reviewed_failed_code_call_can_be_replaced_then_scored_without_charge_reset(tmp_path):
    from src.method_execution import Ledger
    from src.methods.todycomm.contracts import request
    from src.methods.todycomm.continuation import _failures
    from src.methods.todycomm.parallel_execution import ConcurrentLedger
    _,template,_=episode(tmp_path/'template')
    root=tmp_path/'recovered';backend,encoder,policy=assets()
    with writer(root):
        caller=Caller(root,'fixture-code-execution',config(),max_calls=9,simulated=True)
        slot=task().key+'/round/1/agent/0'
        with pytest.raises(RuntimeError):caller.ledger.call(slot,request(template.prompts[0]),UnknownUsage())
        failure=_failures(caller.ledger.inspect())[0]
        before=(root/'calls.jsonl').read_bytes()
        book=ConcurrentLedger(root,'fixture-code-execution',config(),max_calls=9,workers=3,
            scheduling=dict(requests_per_minute=500,reserved_tokens_per_minute=1000000,minimum_start_gap_seconds=0),
            epoch_identity='reviewed-code-recovery',acknowledged_failures=[failure],replacements=[failure])
        caller.ledger=book
        result=run_episode(task(),backend,policy,encoder,caller,settings=Settings(agents=2,rounds=2),code_adaptation=code.identity())
        assert code_scoring.committed_episode(root,task().key,ledger=book)[0]==result
        state=book.inspect()
        assert state['physical_calls']==result['logical_calls']+1
        assert state['unknown_usage_attempts']==1 and state['blocking_unknown_usage_attempts']==0
        assert state['reserved_exposure_nano_usd']==failure['retained_reservation_nano_usd']
        assert (root/'calls.jsonl').read_bytes().startswith(before)
        assert state['known_cost_nano_usd']==Ledger(root,'fixture-code-execution',config()).inspect()['known_cost_nano_usd']
