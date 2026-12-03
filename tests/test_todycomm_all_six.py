"""All-six membership, funded-stage boundaries and code-optimizer regression."""
from dataclasses import asdict
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import socket

import pytest

from src.method_execution import writer
from src.methods.todycomm import all_six, code, pools_v2
from src.methods.todycomm.profile import load_profile, ALL_SIX_PATH
from src.methods.todycomm.schemas import Task, Settings, fingerprint
from src.methods.todycomm.training import train
from src.methods.todycomm.recovery import Caller
from src.methods.todycomm.fixtures import ScriptedBackend,VectorEncoder
from src.methods.todycomm.contracts import shared_completion


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*a,**k): pytest.fail('Keyless all-six test attempted networking')
    monkeypatch.setattr(socket.socket,'connect',reject)
    monkeypatch.setattr(socket,'create_connection',reject)
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)


def fixture_pools():
    records={}
    for name in pools_v2.BENCHMARKS:
        for i in range(5):
            fmt='code' if name=='humaneval' else 'option' if name in {'mmlu','aqua_rat'} else 'numeric'
            question=(f'def increment_{i}(x):\n    """Add one ({i})."""\n' if fmt=='code' else f'Unique {name} question {i}?')
            key=name+'/'+str(i)
            public=Task(key,name,question,fmt,'ABCD' if name=='mmlu' else 'ABCDE')
            records[key]=dict(question_id=key,role='train',task=asdict(public),reference=key if fmt=='code' else 'B' if fmt=='option' else '6')
    return pools_v2.build(records,{'fixture':'explicitly synthetic'},set(),dict(historical_question_count=282),
                          train_per_benchmark=2,development_per_benchmark=1,seed=888)


def test_all_six_profile_preserves_original_profile_and_has_separate_python_head():
    assert load_profile()['support']['humaneval']['status']=='unsupported'
    cfg=load_profile(ALL_SIX_PATH)
    assert cfg['support']['humaneval']['policy_head']=='python'
    assert cfg['support']['humaneval']['feature_schema']==code.FEATURE_SCHEMA
    assert len(cfg['policy_heads'])==4


def test_continuation_profile_relocation_preserves_old_pool_bytes(tmp_path,monkeypatch):
    import yaml
    base=fixture_pools()
    base['audit'].update(historical_public_sha256='a'*64,historical_question_ids=['historical-fixture'])
    base['sha256']=fingerprint({k:v for k,v in base.items() if k!='sha256'})
    alias=tmp_path/'old_profile.yaml'
    alias.write_text(yaml.safe_dump(load_profile(ALL_SIX_PATH)))
    value=dict(base,profile_path=str(alias))
    value['sha256']=fingerprint({k:v for k,v in value.items() if k!='sha256'})
    path=tmp_path/'old_pools.json'
    path.write_text(json.dumps(value))
    raw=path.read_bytes()
    lock=tmp_path/'membership.yaml'
    lock.write_text(yaml.safe_dump(pools_v2.membership_lock(value)))
    monkeypatch.setattr(pools_v2,'sources',lambda:())
    monkeypatch.setattr(pools_v2,'build',lambda *a,**kw:base)
    monkeypatch.setattr(pools_v2,'MEMBERSHIP_LOCK',lock)
    with pytest.raises(ValueError,match='Frozen memberships'):
        pools_v2.check(path)
    assert pools_v2.check(path,allow_relocated_profile=True)==value
    assert path.read_bytes()==raw
    alias.write_text(yaml.safe_dump(dict(load_profile(ALL_SIX_PATH),temperature=0)))
    with pytest.raises(ValueError,match='versioned contract'):
        pools_v2.check(path,allow_relocated_profile=True)


def test_source_train_internal_holdout_is_disjoint_and_reference_independent(monkeypatch):
    first=fixture_pools()
    assert len(first['records'])==18
    ids=[r['question_id'] for r in first['records']]
    assert len(set(ids))==18
    assert all(s['source_role']=='train' for s in first['source_roles'].values())
    assert {r['role'] for r in first['records']}=={'train','development'}
    assert first['audit']['all_282_excluded_from_train_and_development']
    assert fixture_pools()==first
    original=pools_v2.build
    def altered_references(records,*args,**kwargs):
        changed={k:dict(r,reference='altered offline reference') for k,r in records.items()}
        return original(changed,*args,**kwargs)
    monkeypatch.setattr(pools_v2,'build',altered_references)
    assert [r['question_id'] for r in fixture_pools()['records']]==ids


def test_call_limits_include_every_training_and_development_episode():
    pools=fixture_pools()
    jobs=[dict(j,steps=6,batch_size=1,evaluate_every=3) for j in all_six.jobs()]
    caps=all_six.call_cap(pools,jobs)
    assert caps==dict(numeric=288,option_abcd=192,option_abcde=192,python=192)
    with pytest.raises(ValueError,match='two development'):
        all_six.call_cap(pools,[dict(j,evaluate_every=6) for j in jobs])
    with pytest.raises(ValueError,match='unused'):
        all_six.call_cap(pools,[dict(j,steps=2,evaluate_every=1) for j in jobs])


def test_funding_receipt_expiry_phase_budget_and_root_bindings(monkeypatch,tmp_path):
    clock=datetime(2026,12,2,tzinfo=timezone.utc)
    monkeypatch.setattr(all_six.live,'now',lambda:clock)
    value=dict(plan_id='training',budget_nano_usd=100,max_calls=1000)
    receipt=dict(schema_version=3,plan_id='training',run_root=str(tmp_path.resolve()),budget_nano_usd=100,
                 max_calls=1000,funding_confirmed=True,issued_at=clock.isoformat(),expires_at=(clock+timedelta(days=3)).isoformat())
    receipt['sha256']=fingerprint(receipt)
    all_six.validate_receipt(value,receipt,tmp_path)
    with pytest.raises(ValueError,match='funding receipt'):
        all_six.validate_receipt(dict(value,budget_nano_usd=101),receipt,tmp_path)
    with pytest.raises(ValueError,match='funding receipt'):
        all_six.validate_receipt(value,receipt,tmp_path/'other')
    monkeypatch.setattr(all_six.live,'now',lambda:clock+timedelta(days=4))
    with pytest.raises(ValueError,match='expired'):
        all_six.validate_receipt(value,receipt,tmp_path)


def test_no_provider_or_encoder_construction_before_funding_validation(monkeypatch,tmp_path):
    value=dict(plan_id='training',budget_nano_usd=100,max_calls=1000)
    monkeypatch.setattr(all_six,'check',lambda _:value)
    monkeypatch.setattr(all_six,'check_regression',lambda *_:pytest.fail('Encoder loaded before authorization'))
    receipt=tmp_path/'receipt.json'
    receipt.write_text('{}')
    with pytest.raises(ValueError,match='funding receipt'):
        all_six.run('unused',receipt,tmp_path/'run')


def test_code_head_collection_optimizer_selection_and_fixture_export(tmp_path):
    pools=fixture_pools()
    path=tmp_path/'pools.json'
    path.write_text(json.dumps(pools))
    body='    return x + 1\n'
    encoder=VectorEncoder({body:[1,0],'Python continuation:\n'+body:[0,1]})
    class Backend(ScriptedBackend):
        def generate_request(self,request):
            return shared_completion(self.generate(request.messages[0]['content']),self.last_response)
    backend=Backend([body]*30)
    config=dict(model=backend.model,max_output_tokens=2048,minimum_request_interval_seconds=0,context_token_limit=131072,
                budget_nano_usd=100000000,pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))
    scored=[]
    def scorer(root,key,reference,config):
        result=all_six._episode(root,key)
        assert result['binding']['code_adaptation']==code.identity()
        assert result['binding']['training'] is not None or key.startswith('development/')
        scored.append(key)
        return dict(correct=result['final']['prediction']==body,sha256=fingerprint(dict(key=key,result=result)))
    root=tmp_path/'run'
    with writer(root):
        caller=Caller(root,'fixture-code-training',config,max_calls=30,simulated=True)
        kwargs=dict(head='python',encoder=encoder,backend=backend,caller=caller,settings=Settings(agents=2,rounds=2),
                    steps=2,batch_size=1,evaluate_every=1,evaluator_config=dict(context='fixture',image='sha256:'+'1'*64),code_scorer=scorer)
        result=train(tmp_path/'fit',path,**kwargs)
        before=(len(backend.prompts),caller.ledger.inspect()['known_cost_nano_usd'],len(scored))
        resumed=train(tmp_path/'fit',path,**kwargs)
        assert result==resumed and before==(len(backend.prompts),caller.ledger.inspect()['known_cost_nano_usd'],len(scored))
    checkpoint=json.loads(Path(result['checkpoint']).read_text())
    assert checkpoint['feature_schema']==code.FEATURE_SCHEMA and checkpoint['provenance']['kind']=='fixture'
    assert result['selection']['selected_step']==1
    assert len(scored)==4


def test_smoke_probe_interrupts_after_durable_response_and_resume_does_not_dispatch(tmp_path):
    class Backend(ScriptedBackend):
        def generate_request(self,request):
            return shared_completion(self.generate(request.messages[0]['content']),self.last_response)
    backend=Backend(['x\n#### 6'])
    config=dict(model=backend.model,max_output_tokens=2048,minimum_request_interval_seconds=0,context_token_limit=131072,
                budget_nano_usd=100000000,pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))
    context=dict(task_key='fixture/probe',round=1,agent=0)
    with writer(tmp_path):
        caller=all_six.SmokeCaller(tmp_path,'probe',config,max_calls=2,simulated=True)
        with pytest.raises(all_six.PlannedInterruption):
            caller.call(backend,'public prompt',context=context,max_output_tokens=2048)
        before=caller.ledger.inspect()
    marker=json.loads((tmp_path/'interruption_probe.json').read_text())
    with writer(tmp_path):
        resumed=all_six.SmokeCaller(tmp_path,'probe',config,max_calls=2,simulated=True)
        result=resumed.call(None,'public prompt',context=context,max_output_tokens=2048)
        after=resumed.ledger.inspect()
    assert result[0].text=='x\n#### 6' and len(backend.prompts)==1
    assert before['physical_calls']==after['physical_calls']==1
    assert before['known_cost_nano_usd']==after['known_cost_nano_usd']==4200
    assert after['responses'][marker['slot']]['sha256']==marker['response_sha256']


def test_actual_frozen_all_six_pool_reconciles_with_sources_and_excludes_historical_ids():
    from src.methods.todycomm.plan import ROOT
    pointer=ROOT/'results/todycomm/latest_all_six_preparation.json'
    if not pointer.exists(): pytest.skip('Local all-six preparation is not distributed in source checkouts.')
    value=pools_v2.check(json.loads(pointer.read_text())['pools'],allow_relocated_profile=True)
    assert len(value['records'])==240
    assert not {r['question_id'] for r in value['records']} & set(value['audit']['historical_question_ids'])
    eligible=set(value['audit']['eligible_humaneval_training_ids'])
    chosen={r['question_id'] for r in value['records'] if r['task']['benchmark']=='humaneval'}
    assert len(eligible)==52 and len(chosen)==40 and chosen<=eligible


def test_code_candidate_development_is_allowed_only_in_funded_training_stage(tmp_path):
    import torch
    from src.methods.todycomm.policy import PotentialNetwork,RecurrentPolicy
    from src.methods.todycomm.recovery import run_episode
    body='    return x+1\n'
    encoder=VectorEncoder({body:[1,0],'Python continuation:\n'+body:[0,1]})
    policy=RecurrentPolicy(PotentialNetwork(17,4),feature_schema=code.FEATURE_SCHEMA,
                          provenance=dict(kind='training_candidate',optimizer_step=10,selection_pending=True))
    public=Task('development/python/9/HumanEval/fixture','humaneval','def f(x):\n    """Add one."""\n','code')
    class TransportDouble(ScriptedBackend):
        simulated=False
        def generate_request(self,request):
            return shared_completion(self.generate(request.messages[0]['content']),self.last_response)
    backend=TransportDouble([body]*4)
    config=dict(model=backend.model,max_output_tokens=2048,minimum_request_interval_seconds=0,context_token_limit=131072,
                budget_nano_usd=100000000,pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))
    with writer(tmp_path):
        caller=Caller(tmp_path,'mock-funded-code-dev',config,max_calls=4,simulated=False)
        caller.authorization_check=lambda:None
        caller.authorized_plan={'kind':'smoke12'}
        with pytest.raises(ValueError,match='task-trained code policy'):
            run_episode(public,backend,policy,encoder,caller,settings=Settings(agents=2,rounds=2),code_adaptation=code.identity())
        assert not backend.prompts
        caller.authorized_plan={'kind':'training'}
        result=run_episode(public,backend,policy,encoder,caller,settings=Settings(agents=2,rounds=2),code_adaptation=code.identity())
        assert result['stop_reason']=='fixed_horizon' and result['logical_calls']==len(backend.prompts)
