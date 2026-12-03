"""Independent fixtures and invariants for the offline TodyComm reimplementation."""
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import socket

import networkx as nx
import numpy as np
import pytest
import torch

from experiments.todycomm import main
from src.methods.todycomm import BLOCKERS
from src.methods.todycomm.aggregation import aggregate
from src.methods.todycomm.execution import Journal, cost, inspect, read_events, writer
from src.methods.todycomm.features import FeatureBuilder, FeatureSpec, FEATURE_SCHEMA
from src.methods.todycomm.fixtures import ScriptedBackend, ScriptedPolicy, VectorEncoder, run_fixture
from src.methods.todycomm.graph import construct, screen
from src.methods.todycomm import plan, reporting
from src.methods.todycomm.policy import PotentialNetwork, RecurrentPolicy, load_checkpoint, sample_participation
from src.methods.todycomm.prompts import render
from src.methods.todycomm.runtime import run_offline_episode
from src.methods.todycomm.schemas import Output, Settings, Task, canonical, fingerprint

from src.methods.todycomm import profile
from src.methods.todycomm.contracts import public_task, request, shared_completion
from src.methods.todycomm.recovery import Caller, run_episode
from src.methods.todycomm.training import freeze_pools, train
from src.method_execution import writer as shared_writer
from src.method_protocol import TaskView

FIXTURE = plan.ROOT / 'tests/fixtures/todycomm/chain.json'


def recovery_config():
    return dict(model=ScriptedBackend.model, max_output_tokens=2048,
                minimum_request_interval_seconds=0, context_token_limit=131072,
                budget_nano_usd=100_000_000,
                pricing=dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75,
                             output_nano_usd_per_token=600))


class SharedFixtureBackend(ScriptedBackend):
    def generate_request(self, req):
        assert req.top_logprobs == 0
        completion = self.generate(req.messages[0]['content'])
        return shared_completion(completion, self.last_response)


def recurrent_policy(dim=21):
    with torch.random.fork_rng():
        torch.manual_seed(9)
        return RecurrentPolicy(PotentialNetwork(dim, 4), identity='fixture-fixed-9')


def test_versioned_profile_dimensions_support_and_no_live_toggle(tmp_path):
    cfg = profile.load_profile()
    assert [cfg['support'][b]['input_dim'] for b in ('gsm8k', 'mmlu', 'aqua_rat')] == [1545, 785, 787]
    assert cfg['support']['humaneval']['status'] == 'unsupported'
    assert not cfg['adversarial'] and not cfg['live_enabled']
    import yaml
    cfg['live_enabled'] = True
    path = tmp_path/'profile.yaml'
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match='versioned contract'):
        profile.load_profile(path)


def test_real_encoder_artifacts_and_numeric_regression_keyless():
    from src.methods.todycomm.encoder import DEFAULT_ROOT, check_regression
    if not DEFAULT_ROOT.exists():
        pytest.skip('Pinned optional encoder not installed in this checkout.')
    result = check_regression()
    assert result['dimension'] == 384 and result['regression_texts'] == 6
    assert result['physical_api_attempts'] == 0 and result['local_only']


def test_encoder_rejects_fixture_and_extra_files_before_import(tmp_path):
    from src.methods.todycomm.encoder import verify_artifacts
    (tmp_path/'model.safetensors').write_bytes(b'fixture')
    with pytest.raises(ValueError, match='set mismatch'):
        verify_artifacts(tmp_path)


def test_shared_task_contract_strict_projection_and_usage_compatibility():
    assert public_task(TaskView(**asdict(task()))) == task()
    with pytest.raises(ValueError):
        public_task(asdict(task()) | {'reference': 'B'})
    with pytest.raises(ValueError,match='strict public Task'):
        run_episode(asdict(task()) | {'reference':'B'},None,None,None,None,settings=Settings())
    from src.method_protocol import validate_usage
    from src.methods.todycomm.execution import valid_usage
    for usage in (None, {}, dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4),
                  dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=11)):
        assert validate_usage(usage) == valid_usage(usage)
    assert request('same bytes\n').messages == ({'role': 'user', 'content': 'same bytes\n'},)


def test_complete_episode_recovery_after_response_before_snapshot(tmp_path, monkeypatch):
    import src.methods.todycomm.recovery as recovery
    backend = SharedFixtureBackend(['x\n#### B']*10)
    encoder, settings = VectorEncoder({'x': [1,0]}), Settings(agents=2, rounds=2)
    policy = recurrent_policy()
    original = recovery.publish
    def interrupt(path, value):
        # The paid response is durable, but the cursor snapshot is not yet written.
        if Path(path).name.startswith('state_') and len(backend.prompts) == 1:
            raise KeyboardInterrupt()
        return original(path, value)
    with shared_writer(tmp_path):
        caller = Caller(tmp_path, 'recovery-fixture', recovery_config(), max_calls=8, simulated=True)
        monkeypatch.setattr(recovery, 'publish', interrupt)
        with pytest.raises(KeyboardInterrupt):
            run_episode(task(), backend, policy, encoder, caller, settings=settings)
    monkeypatch.setattr(recovery, 'publish', original)
    with shared_writer(tmp_path):
        caller = Caller(tmp_path, 'recovery-fixture', recovery_config(), max_calls=8, simulated=True)
        result = run_episode(task(), backend, policy, encoder, caller, settings=settings)
        count, cost_before = len(backend.prompts), caller.ledger.inspect()['known_cost_nano_usd']
        again = run_episode(task(), None, policy, encoder, caller, settings=settings)
        assert result == again and len(backend.prompts) == count == result['logical_calls']
        assert caller.ledger.inspect()['known_cost_nano_usd'] == cost_before
        assert len(result['hidden']) == 2 and result['trace'][0]['outputs']
        with pytest.raises(ValueError, match='binding|chain'):
            run_episode(task(), None, recurrent_policy(22), VectorEncoder({'x': [1,0,0]}), caller, settings=settings)


def test_synthetic_schema_one_cannot_be_live_recovery(tmp_path):
    run_fixture(FIXTURE, tmp_path)
    with pytest.raises(ValueError, match='schema-1'):
        Caller(tmp_path, 'live', recovery_config(), max_calls=10, simulated=False)


def pool_record(key, role, question):
    return dict(question_id=key, role=role, task=asdict(replace(task(), key=key, question=question)), reference='B')


def test_pool_question_level_exclusion_including_key_aliases(tmp_path):
    a, b = pool_record('train', 'train', 'Train question'), pool_record('dev', 'development', 'Dev question')
    held = pool_record('test', 'test', 'Test question')
    with pytest.raises(ValueError, match='leakage'):
        freeze_pools(tmp_path/'bad.json', [a,b], exclusion_records=[dict(held, task=dict(held['task'], question='Train  question'))],
                     source_identities={'fixture':'explicitly synthetic'})
    with pytest.raises(ValueError, match='leakage'):
        freeze_pools(tmp_path/'bad2.json', [a,b], exclusion_records=[dict(held, question_id='train')],
                     source_identities={'fixture':'explicitly synthetic'})
    freeze_pools(tmp_path/'pools.json', [a,b], exclusion_records=[held], source_identities={'fixture':'synthetic'})
    assert json.loads((tmp_path/'pools.json').read_text())['audit']['evaluation_excluded']


def test_training_collection_optimizer_export_resume_is_fixture_only(tmp_path):
    records = [pool_record('a','train','Training question'), pool_record('b','development','Development question')]
    pools = tmp_path/'pools.json'
    freeze_pools(pools, records, exclusion_records=[pool_record('c','test','Held out question')],
                 source_identities={'fixture':'explicitly synthetic'})
    backend, encoder = SharedFixtureBackend(['x\n#### B']*40), VectorEncoder({'x':[1,0]})
    settings = Settings(agents=2, rounds=2)
    root = tmp_path/'ledger'
    with shared_writer(root):
        caller = Caller(root, 'training-fixture', recovery_config(), max_calls=40, simulated=True)
        kwargs = dict(head='option_abcd',encoder=encoder,backend=backend,caller=caller,settings=settings,
                      steps=2,batch_size=1,evaluate_every=1)
        result = train(tmp_path/'fit', pools, **kwargs)
        count, total = len(backend.prompts), caller.ledger.inspect()['known_cost_nano_usd']
        resumed = train(tmp_path/'fit', pools, **kwargs)
        assert len(backend.prompts) == count and resumed == result
        assert caller.ledger.inspect()['known_cost_nano_usd'] == total
    manifest = json.loads(Path(result['checkpoint']).read_text())
    assert manifest['provenance'] == {'kind':'fixture','trained':False}
    assert not result['benchmark_evidence']
    with pytest.raises(ValueError, match='Fixture'):
        load_checkpoint(result['checkpoint'],encoder_identity=encoder.identity,input_dim=21)
    from src.methods.todycomm.live import trained_asset
    with pytest.raises(ValueError, match='never fixture'):
        trained_asset(tmp_path/'fit','option_abcd',encoder.identity)


@pytest.mark.parametrize('mode', ['ok','unknown','wrong_model','refusal','truncated','timeout'])
def test_sdk_transport_and_durable_known_unknown_outcomes(tmp_path, monkeypatch, mode):
    import httpx
    import openai
    from src.methods.todycomm.backend import OpenAIBackend
    from src.openai_client import MODEL
    sdk_class = openai.OpenAI
    requests, constructors = [], []
    def transport(req):
        body = json.loads(req.content)
        requests.append(body)
        if mode=='timeout':
            raise httpx.ReadTimeout('fixture timeout',request=req)
        return httpx.Response(200,json=dict(id='chatcmpl-fixture',object='chat.completion',created=1,
            model='other' if mode=='wrong_model' else MODEL,
            choices=[dict(index=0,finish_reason='length' if mode=='truncated' else 'stop',
                          message=dict(role='assistant',content='x\n#### B',refusal='Refused' if mode=='refusal' else None))],
            usage=None if mode=='unknown' else dict(prompt_tokens=10,completion_tokens=5,total_tokens=15,
                                                   prompt_tokens_details=dict(cached_tokens=4))))
    def factory(**kwargs):
        constructors.append(kwargs.copy())
        return sdk_class(**kwargs,http_client=httpx.Client(transport=httpx.MockTransport(transport)))
    monkeypatch.setattr(openai,'OpenAI',factory)
    backend = OpenAIBackend(api_key='fixture-key-no-real-credential')
    cfg = recovery_config() | {'model':MODEL}
    try:
        with shared_writer(tmp_path):
            caller = Caller(tmp_path,'sdk-fixture',cfg,max_calls=2,simulated=False)
            if mode in {'unknown','wrong_model','timeout'}:
                with pytest.raises(RuntimeError):
                    caller.call(backend,'public question',context=dict(task_key='x',round=1,agent=0),max_output_tokens=2048)
                assert caller.ledger.inspect()['physical_calls'] == 1
                with pytest.raises(RuntimeError):
                    caller.call(backend,'public question 2',context=dict(task_key='x',round=1,agent=1),max_output_tokens=2048)
                assert len(requests)==1
            else:
                completion,metadata,_ = caller.call(backend,'public question',context=dict(task_key='x',round=1,agent=0),max_output_tokens=2048)
                assert completion.text=='x\n#### B' and metadata['usage']['cached_input_tokens']==4
                assert metadata['refusal'] is (mode=='refusal')
                assert metadata['finish_reason']==('length' if mode=='truncated' else 'stop')
                assert caller.ledger.inspect()['known_cost_nano_usd']==4200
    finally:
        backend.close()
    assert constructors[0]['max_retries']==0 and constructors[0]['timeout']==60
    assert constructors[0]['base_url']=='https://api.openai.com/v1'
    assert requests[0]['model']==MODEL and requests[0]['temperature']==1
    assert requests[0]['max_completion_tokens']==2048 and requests[0]['store'] is False


def test_authorization_expiry_binding_and_validation_before_provider(tmp_path, monkeypatch):
    from datetime import datetime, timezone, timedelta
    from src.methods.todycomm import live
    from src.methods.todycomm import backend
    clock = datetime(2026,12,2,tzinfo=timezone.utc)
    monkeypatch.setattr(live,'now',lambda:clock)
    value = dict(plan_id='plan',budget_nano_usd=10,max_calls=1)
    receipt = dict(schema_version=1,plan_id='plan',run_root=str(tmp_path.resolve()),budget_nano_usd=10,max_calls=1,
                   issued_at=clock.isoformat(),expires_at=(clock+timedelta(minutes=1)).isoformat(),
                   attested_model_access_and_funds=True)
    receipt['sha256']=fingerprint(receipt)
    live.validate_receipt(value,receipt,tmp_path)
    monkeypatch.setattr(live,'now',lambda:clock+timedelta(minutes=2))
    with pytest.raises(ValueError,match='expired'):
        live.validate_receipt(value,receipt,tmp_path)
    monkeypatch.setattr(live,'check',lambda _:value)
    monkeypatch.setattr(backend,'OpenAIBackend',lambda **_:pytest.fail('Provider constructed before authorization'))
    path=tmp_path/'receipt.json'
    path.write_text(canonical(receipt))
    with pytest.raises(ValueError,match='expired'):
        live.run_authorized('unused',path,tmp_path)


def test_live_report_cannot_accept_old_synthetic_journal(tmp_path):
    from src.methods.todycomm.live_reporting import report
    run_fixture(FIXTURE,tmp_path)
    with pytest.raises((OSError,ValueError)):
        report(tmp_path)


def test_ambiguous_dispatch_and_known_failure_cannot_be_retried(tmp_path):
    class Failure:
        simulated=True
        last_response=None
        def generate_request(self,req):
            self.last_response={'usage':dict(input_tokens=3,output_tokens=1,total_tokens=4,cached_input_tokens=0)}
            raise RuntimeError('known fixture failure')
    class Ambiguous:
        simulated=True
        last_response=None
        def generate_request(self,req):
            raise KeyboardInterrupt()
    for name, backend in (('known',Failure()),('ambiguous',Ambiguous())):
        with shared_writer(tmp_path/name):
            caller=Caller(tmp_path/name,name,recovery_config(),max_calls=4,simulated=True)
            with pytest.raises((RuntimeError,KeyboardInterrupt)):
                caller.call(backend,'public',context=dict(task_key='x',round=1,agent=0),max_output_tokens=2048)
            state=caller.ledger.inspect()
            assert state['physical_calls']==1
            assert state['known_cost_nano_usd']==(1050 if name=='known' else 0)
            assert state['unknown_usage_attempts']==(0 if name=='known' else 1)
            with pytest.raises(RuntimeError):
                caller.call(backend,'public',context=dict(task_key='x',round=1,agent=0),max_output_tokens=2048)


def test_pacing_survives_reconstructing_caller(tmp_path,monkeypatch):
    import src.method_execution as shared_execution
    from types import SimpleNamespace
    clock=[100.]
    slept=[]
    def sleep(seconds):
        slept.append(seconds)
        clock[0]+=seconds
    monkeypatch.setattr(shared_execution,'time',SimpleNamespace(time=lambda:clock[0],sleep=sleep))
    cfg=recovery_config() | {'minimum_request_interval_seconds':5.}
    backend=SharedFixtureBackend(['x\n#### B']*2)
    with shared_writer(tmp_path):
        first=Caller(tmp_path,'pacing',cfg,max_calls=2,simulated=True)
        first.call(backend,'one',context=dict(task_key='x',round=1,agent=0),max_output_tokens=2048)
    clock[0]+=1
    with shared_writer(tmp_path):
        second=Caller(tmp_path,'pacing',cfg,max_calls=2,simulated=True)
        second.call(backend,'two',context=dict(task_key='x',round=1,agent=1),max_output_tokens=2048)
    assert slept==[4.]


def test_numeric_encoder_identity_change_stops_resume_before_dispatch(tmp_path):
    encoder=VectorEncoder({'x':[1,0]})
    backend=SharedFixtureBackend(['x\n#### B']*4)
    with shared_writer(tmp_path):
        caller=Caller(tmp_path,'assets',recovery_config(),max_calls=4,simulated=True)
        settings=Settings(agents=2,rounds=2)
        run_episode(task(),backend,recurrent_policy(),encoder,caller,settings=settings)
        calls=len(backend.prompts)
        altered=VectorEncoder({'x':[0,1]})
        with pytest.raises(ValueError,match='snapshot identity'):
            run_episode(task(),backend,recurrent_policy(),altered,caller,settings=settings)
        assert len(backend.prompts)==calls


@pytest.fixture
def local_pinned_sources():
    paths=[plan.DEFAULT_COHORT/'manifest.json',
           plan.ROOT/'data/prepared/arithmetic_v1/manifest.json',
           plan.ROOT/'data/prepared/mmlu_v1/manifest.json',
           plan.ROOT/'data/published/single_agent_poc/hf/datasets--openai--gsm8k',
           plan.ROOT/'data/published/single_agent_poc/hf/datasets--deepmind--aqua_rat']
    if not all(p.exists() for p in paths):
        pytest.skip('Pinned optional local datasets/cohort are not distributed in source checkouts.')


def test_final_test_public_membership_matches_exact_protocol_locks(local_pinned_sources):
    from src.methods.todycomm.pools import final_tasks
    import yaml
    public,refs,_=final_tasks()
    assert len(public)==2206 and set(refs)=={t['key'] for t in public}
    lock=yaml.safe_load((plan.ROOT/'configs/mmlu_test_153.yaml').read_text())
    assert [t['key'] for t in public if t['benchmark']=='mmlu']==lock['question_ids']


@pytest.mark.parametrize('stage',['original_smoke','final_test'])
def test_live_scoring_supported_denominators_and_incomplete_outcomes(tmp_path,stage,local_pinned_sources,monkeypatch):
    from src.methods.todycomm import live
    from src.methods.todycomm.live_reporting import report
    from src.methods.todycomm.recovery import publish
    from datetime import datetime,timezone
    _,public,refrows=plan.cohort(plan.DEFAULT_COHORT)
    if stage=='final_test':
        from src.methods.todycomm.pools import final_tasks
        tasks,refs,source_ids=final_tasks()
    else:
        original=plan.cohort(plan.DEFAULT_COHORT)[0]
        tasks=[t for t in public if t['key'] in original['smoke_keys'] and t['benchmark'] in {'gsm8k','mmlu'}]
        refs={k:r for k,r in refrows.items() if k in {t['key'] for t in tasks}}
    cfg=profile.load_profile()
    heads={cfg['support'][t['benchmark']]['policy_head'] for t in tasks}
    assets={h:dict(root=h,identity=h,model=cfg['model'],provenance={'kind':'declared_trained'},
                  training_known_cost_nano_usd=100,training_accounting_root='shared-training-run') for h in heads}
    publish(tmp_path/'references.json',refs)
    manifest=dict(kind='evaluation',simulated=False,stage=stage,tasks=tasks,profile=cfg,checkpoints=assets,
                  encoder_identity='explicit-mocked-encoder',
                  max_calls=len(tasks)*24,budget_nano_usd=100000000,scope='mocked report contract',
                  references_sha256=plan.digest(tmp_path/'references.json'),
                  pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,
                               output_nano_usd_per_token=600,source='https://example.test',checked_at=datetime.now(timezone.utc).isoformat()))
    if stage=='final_test': manifest['evaluation_sources']=source_ids
    manifest['plan_id']=fingerprint(manifest)
    publish(tmp_path/'plan.json',manifest)
    with shared_writer(tmp_path):
        Caller(tmp_path,manifest['plan_id'],live.caller_config(manifest),max_calls=manifest['max_calls'],simulated=False)
    scored=report(tmp_path)
    assert scored['completed']==0 and scored['benchmarks']['mmlu']['accuracy'] is None
    assert scored['benchmarks']['mmlu']['correctness_bounds']==[0,1]
    assert scored['benchmarks']['mmlu']['planned']==(153 if stage=='final_test' else 2)
    assert scored['benchmarks']['humaneval']['unsupported']==(80 if stage=='final_test' else 32)
    assert scored['training_cost_nano_usd']==100  # shared ledger counted once across all heads
    if stage=='original_smoke':
        # Exercise a complete schema-2 result with mocked provider transport.
        # No training asset or live evidence is produced by this test double.
        from src.method_protocol import MethodCompletion
        from src.evaluation import exact_match
        from types import SimpleNamespace
        import src.method_execution as shared_execution
        clock=[1.]
        monkeypatch.setattr(shared_execution,'time',SimpleNamespace(time=lambda:clock[0],sleep=lambda n:clock.__setitem__(0,clock[0]+n)))
        class ProviderDouble:
            simulated=False
            def generate_request(self,req):
                return MethodCompletion('x\n#### 6',dict(input_tokens=10,output_tokens=5,total_tokens=15,cached_input_tokens=4),
                                        cfg['model'],'mock-request','stop',False,None,0.)
        public_task=next(t for t in tasks if t['benchmark']=='gsm8k')
        encoder=VectorEncoder({'x':[1,0],'Solution: 6':[0,1]})
        encoder.identity='explicit-mocked-encoder'
        policy=RecurrentPolicy(PotentialNetwork(17,128),identity='numeric')
        with shared_writer(tmp_path):
            caller=Caller(tmp_path,manifest['plan_id'],live.caller_config(manifest),max_calls=manifest['max_calls'],simulated=False)
            result=run_episode(Task.from_dict(public_task),ProviderDouble(),policy,encoder,caller,settings=Settings(**cfg['settings']))
            publish(tmp_path/'results'/(fingerprint(public_task['key'])+'.json'),result)
        complete=report(tmp_path)
        expected_correct=int(exact_match('6',refs[public_task['key']]))
        assert complete['completed']==1 and complete['benchmarks']['gsm8k']['correct']==expected_correct
        assert complete['benchmarks']['gsm8k']['incomplete']==1
        assert complete['benchmarks']['gsm8k']['accuracy'] is None
        assert complete['benchmarks']['gsm8k']['correctness_bounds']==[expected_correct/2,(expected_correct+1)/2]
        assert complete['accounting']['physical_calls']==result['logical_calls']
        assert report(tmp_path)==complete


def test_optimizer_recovery_after_committed_step_matches_uninterrupted_fit(tmp_path,monkeypatch):
    import src.methods.todycomm.training as fitting
    pools=tmp_path/'pools.json'
    freeze_pools(pools,[pool_record('a','train','Training q'),pool_record('b','development','Development q')],
                 exclusion_records=[pool_record('c','test','Held out q')],source_identities={'fixture':'synthetic'})
    encoder=VectorEncoder({'x':[1,0]})
    kwargs=dict(head='option_abcd',encoder=encoder,settings=Settings(agents=2,rounds=2),
                steps=2,batch_size=1,evaluate_every=1)
    original=fitting._save_tensor
    totals=[]
    models=[]
    for name in ('uninterrupted','interrupted'):
        root=tmp_path/name
        backend=SharedFixtureBackend(['x\n#### B']*40)
        with shared_writer(root):
            caller=Caller(root,'optimizer-recovery',recovery_config(),max_calls=40,simulated=True)
            if name=='interrupted':
                def interrupt(path,value):
                    original(path,value)
                    if Path(path).name=='optimizer_000001.pt': raise KeyboardInterrupt()
                monkeypatch.setattr(fitting,'_save_tensor',interrupt)
                with pytest.raises(KeyboardInterrupt):
                    train(root/'fit',pools,backend=backend,caller=caller,**kwargs)
                monkeypatch.setattr(fitting,'_save_tensor',original)
                caller=Caller(root,'optimizer-recovery',recovery_config(),max_calls=40,simulated=True)
            result=train(root/'fit',pools,backend=backend,caller=caller,**kwargs)
            totals.append((len(backend.prompts),caller.ledger.inspect()['known_cost_nano_usd']))
            models.append(torch.load(Path(result['checkpoint']).parent/'weights.pt',weights_only=True))
    assert totals[0]==totals[1]
    assert all(torch.equal(models[0][k],models[1][k]) for k in models[0])


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail('TodyComm offline operations attempted networking')
    monkeypatch.setattr(socket, 'create_connection', reject)
    monkeypatch.setattr(socket.socket, 'connect', reject)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)


def task():
    return Task('fixture/task', 'mmlu', 'Choose B.', 'option', 'ABCD')


def test_graph_hand_calculated_orientation_budget_mask_and_zero_budget():
    values = [.9, .8, .6, .4, .2, .1]
    assert screen(values, .1) == (0, 1, 2)
    d = construct(values, screen(values, .11), in_degree=1, out_degree=1)
    # After 0->1, 0's out-degree is full. The reverse 2->0 is
    # admissible; then 1->2 would make a cycle, so 1->3 is next.
    assert d.edges == ((0, 1), (2, 0), (1, 3))
    assert d.order == (2, 0, 1, 3)
    assert construct(values, range(6), in_degree=0, out_degree=3).edges == ()
    reverse = construct([.9, .8], [0, 1], in_degree=2, out_degree=2, mask=[(1, 0)])
    assert reverse.edges == ((1, 0),) and reverse.order == (1, 0)
    assert construct([.5]*3, range(3), in_degree=2, out_degree=2).edges == ((0, 1), (0, 2), (1, 2))
    assert screen([0., 0.], .1) == (0, 1)
    # Strict threshold, including exact equality and boundary potentials.
    assert screen([.125, .5, .875], .375) == (1, 2)
    for bad in ([float('nan')], [-.01], [1.1], []):
        with pytest.raises(ValueError):
            screen(bad, .1)
    with pytest.raises(ValueError):
        construct([.5, .5], [True], in_degree=1, out_degree=1)
    with pytest.raises(ValueError):
        construct([.5, .5], [0, 1], in_degree=1, out_degree=1, mask=[(0, 0)])


def test_graph_invariants_across_potential_permutations():
    # This varies method inputs, not a random sparse baseline generator.
    for values in ([.1,.8,.4,.2], [.8,.1,.2,.4], [.2,.4,.8,.1], [.5]*4):
        for budget in (0, 1, 2, 3):
            d = construct(values, range(4), in_degree=budget, out_degree=budget)
            g = nx.DiGraph()
            g.add_nodes_from(d.active)
            g.add_edges_from(d.edges)
            assert nx.is_directed_acyclic_graph(g)
            assert not list(nx.selfloop_edges(g))
            assert all(g.in_degree(i) <= budget and g.out_degree(i) <= budget for i in g)
            assert all(d.order.index(i) < d.order.index(j) for i, j in d.edges)


def test_weighted_vote_differs_from_plurality_and_abstains_on_ties():
    # exp(.9) > 2*exp(.1), despite a two-to-one plurality for A.
    result = aggregate(['B','A','A'], [.9,.1,.1], tau=1, answer_format='option', option_labels='ABCD')
    assert result['prediction'] == 'B'
    assert sum(result['weights'].values()) == pytest.approx(1)
    assert aggregate(['A','B'], [.5,.5], tau=.1, answer_format='option')['status'] == 'tie'
    assert aggregate([None,'E'], [.5,.5], tau=.1, answer_format='option', option_labels='ABCD')['status'] == 'no_valid_answers'
    assert aggregate(['6','6.0'], [.5,.5], tau=.1, answer_format='numeric')['prediction'] == '6'
    with pytest.raises(ValueError):
        aggregate(['A'], [.4,.5], tau=.1, answer_format='option')


def test_features_hand_calculated_neighborhood_and_permitted_information():
    encoder = VectorEncoder({'left': [1,0], 'up': [0,1], 'changed': [-1,0]})
    spec = FeatureSpec('option', 'ABCD', 2)
    builder = FeatureBuilder(spec, encoder)
    first = (Output(0,1,'left\n#### A','A'), Output(1,1,'up\n#### B','B'), Output(2,1,'left\n#### A','A'))
    values = builder.build(first, first, ((0,1),), (.8,.4,.2), completed_round=1)
    assert values.shape == (3, 21)
    # Self vector A=(1,0,0,0), analysis=(1,0), neighbor zero,
    # then persistence=(1,1) and zero neighborhood statistics.
    np.testing.assert_allclose(values[0], [1,0,0,0,1,0, 0,0,0,0,0,0, 1,1,0,0,0,0,0,0,0])
    np.testing.assert_allclose(values[1,6:12], [1,0,0,0,1,0])
    np.testing.assert_allclose(values[1,-9:], [1,1,1,0,0,0,0,np.sqrt(2),np.sqrt(2)])
    # Non-neighbor change must not alter node 1's features.
    changed = first[:2] + (replace(first[2], text='changed\n#### C', answer='C'),)
    after = builder.build(changed, first, ((0,1),), (.8,.4,.2), completed_round=1)
    np.testing.assert_array_equal(values[1], after[1])
    assert not values.flags.writeable
    with pytest.raises(ValueError, match='completed'):
        builder.build((replace(first[0], round=2),)+first[1:], first, (), (.5,)*3, completed_round=1)
    with pytest.raises(ValueError, match='actually generated'):
        builder.build(first, first, ((0,1),), (.5,)*3, completed_round=2)


def test_empty_neighbors_invalid_answers_numeric_and_bad_encoder():
    encoder = VectorEncoder({'x': [0,0], 'Solution: 6': [1,0]})
    rows = (Output(0,1,'x\n#### 6','6'), Output(1,1,'x\n#### invalid',None))
    features = FeatureBuilder(FeatureSpec('numeric','ABCDE',2),encoder).build(rows,rows,(),(.5,.5),completed_round=1)
    assert np.isfinite(features).all() and features.shape == (2,17)
    assert features[0,0] == 1 and features[1,0] == 0
    bad = VectorEncoder({'x': [1,0]})
    bad.encode = lambda texts: np.full((len(texts),2), float('nan'))
    with pytest.raises(ValueError, match='nonfinite'):
        FeatureBuilder(FeatureSpec('option','ABCD',2),bad).build(rows,rows,(),(.5,.5),completed_round=1)


def test_chain_fixture_current_round_messages_and_accounting(tmp_path):
    result = run_fixture(FIXTURE, tmp_path/'run')
    assert result['fixture_verified'] and result['physical_api_attempts'] == 0
    state = inspect(tmp_path/'run')
    assert state['simulated_dispatches'] == 6 and state['known_cost_nano_usd'] == 25200
    assert state['known_tokens'] == dict(input_tokens=60,output_tokens=30,cached_input_tokens=24)
    prompts = [r['prompt'] for r in read_events(tmp_path/'run') if r['event'] == 'reserved']
    assert all('Parent agent' not in p for p in prompts[:3])
    assert 'current0' in prompts[4] and 'initial0' not in prompts[4]
    assert 'current1' in prompts[5] and 'current0' not in prompts[5]
    assert 'Parent agent 1, round 2' in prompts[5]
    episode = state['episodes']['fixture/chain']
    assert episode['policy_updates'] == 2 and episode['stop_reason'] == 'fixed_horizon'
    assert not episode['official_parity']
    with pytest.raises(ValueError, match='exists'):
        run_fixture(FIXTURE, tmp_path/'run')
    assert inspect(tmp_path/'run')['simulated_dispatches'] == 6


def execute(tmp_path, backend=None, *, settings=None, policy_rows=None, mask=None):
    settings = settings or Settings(agents=3, rounds=3, tau=.1)
    backend = backend or ScriptedBackend(['x\n#### B']*20)
    encoder = VectorEncoder({'x':[1,0]})
    rows = policy_rows or [[.9,.6,.1],[.1,.6,.9],[.9,.8,.7]]
    with writer(tmp_path):
        journal = Journal(tmp_path,'fixture',budget_nano_usd=100_000_000,max_calls=20)
        result = run_offline_episode(task(),backend,ScriptedPolicy(rows),encoder,journal,settings=settings,mask=mask)
    return result


def test_screened_agents_retain_then_rejoin_and_new_episode_resets(tmp_path):
    result = execute(tmp_path/'a')
    assert [r['decision']['active'] for r in result['trace']] == [(0,1,2),(0,1),(1,2)]
    assert result['trace'][1]['retained_agents'] == [2]
    assert result['trace'][1]['outputs'][2]['round'] == 1
    assert result['trace'][2]['outputs'][2]['round'] == 3
    assert result['logical_calls'] == 7
    # Identical public inputs are independent of hidden tests/reference files.
    (tmp_path/'references.json').write_text('SECRET_REFERENCE_A')
    second = execute(tmp_path/'b')
    (tmp_path/'references.json').write_text('SECRET_REFERENCE_B')
    assert result == second


def test_no_live_task_reference_code_or_future_message_inputs(tmp_path):
    with pytest.raises(ValueError, match='public task'):
        Task.from_dict(asdict(task()) | {'reference':'SECRET'})
    class Live(ScriptedBackend):
        simulated = False
    live = Live(['x\n#### B'])
    with pytest.raises(ValueError, match='Live evaluation'):
        execute(tmp_path/'live', live)
    assert not live.prompts
    code = Task('fixture/code','humaneval','def x():\n    pass\n','code')
    with pytest.raises(ValueError,match='HumanEval'):
        code.require_supported()
    with pytest.raises(ValueError,match='current-round'):
        render(task(),1,2,'r',None,(Output(0,1,'SECRET','A'),),('r','r'))
    with pytest.raises(ValueError,match='precede'):
        render(task(),0,1,'r',Output(0,1,'SECRET','A'),(),('r',))


def test_recurrent_policy_checkpoint_checksum_dimensions_and_no_hidden_mutation(tmp_path):
    torch.manual_seed(7)
    model = PotentialNetwork(21,8)
    policy = RecurrentPolicy(model)
    features = np.ones((3,21),dtype=np.float32)
    initial = policy.initial_state(3)
    first, hidden = policy.step(features,initial)
    second, _ = policy.step(features,hidden)
    assert not initial.any() and first != second and all(0<=v<=1 for v in first)
    weights = tmp_path/'weights.pt'
    torch.save(model.state_dict(),weights)
    manifest = dict(schema_version=1,feature_schema=FEATURE_SCHEMA,encoder_identity='fixture',input_dim=21,hidden_dim=8,
                    weights_file=weights.name,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),provenance={'kind':'fixture'})
    path=tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='Fixture weights'):
        load_checkpoint(path,encoder_identity='fixture',input_dim=21)
    loaded=load_checkpoint(path,encoder_identity='fixture',input_dim=21,allow_fixture=True)
    assert loaded.step(features,loaded.initial_state(3))[0] == first
    with pytest.raises(ValueError,match='identity mismatch'):
        load_checkpoint(path,encoder_identity='different',input_dim=21,allow_fixture=True)
    weights.write_bytes(weights.read_bytes()+b'tampered')
    with pytest.raises(ValueError,match='checksum'):
        load_checkpoint(path,encoder_identity='fixture',input_dim=21,allow_fixture=True)


def test_exploration_marginal_gradient_and_boundaries():
    values=torch.tensor([.2,.7,.4],requires_grad=True)
    actions,log_prob=sample_participation(values,.2,torch.Generator().manual_seed(3))
    p=.2+.6*values
    expected=torch.where(actions.bool(),p.log(),(1-p).log()).sum()
    torch.testing.assert_close(log_prob,expected)
    log_prob.backward()
    assert torch.isfinite(values.grad).all()
    a,lp=sample_participation(torch.tensor([0.,1.]),0,torch.Generator().manual_seed(3))
    assert a.tolist()==[0,1] and torch.isfinite(lp)


def test_unknown_usage_and_model_mismatch_commit_response_and_stop(tmp_path):
    class Unknown(ScriptedBackend):
        def generate(self,prompt):
            result=super().generate(prompt)
            self.last_response['usage']=None
            return result
    class Wrong(ScriptedBackend):
        def generate(self,prompt):
            result=super().generate(prompt)
            self.last_response['returned_model']='wrong'
            return result
    for name,backend in [('unknown',Unknown(['x\n#### B'])),('wrong',Wrong(['x\n#### B']))]:
        root=tmp_path/name
        with pytest.raises(RuntimeError,match='Response preserved'):
            execute(root,backend)
        state=inspect(root)
        assert len(backend.prompts)==1 and state['completed_calls']==1 and not state['episodes']
        if name=='unknown':
            assert state['unknown_usage_calls']==1 and state['unresolved_reservation_nano_usd']>0
            assert state['known_cost_nano_usd']==0
        else:
            assert state['unsafe_to_continue'] and state['known_cost_nano_usd']==4200
        assert not (root/'writer.lock').exists()


def test_failure_does_not_reuse_previous_usage_or_retry(tmp_path):
    class Fails(ScriptedBackend):
        def generate(self,prompt):
            if self.prompts:
                raise TimeoutError('SENSITIVE_ERROR_MUST_NOT_BE_LOGGED')
            return super().generate(prompt)
    backend=Fails(['x\n#### B'])
    with pytest.raises(RuntimeError,match='No automatic retry'):
        execute(tmp_path/'failure',backend)
    state=inspect(tmp_path/'failure')
    assert state['simulated_dispatches']==2 and state['known_cost_nano_usd']==4200
    assert state['failed_calls']==1 and state['unknown_usage_calls']==1
    assert 'SENSITIVE_ERROR' not in (tmp_path/'failure/events.jsonl').read_text()


def test_budget_call_cap_locks_corrupt_and_ambiguous_journal(tmp_path):
    backend=ScriptedBackend(['x\n#### B']*2)
    root=tmp_path/'budget'
    with writer(root):
        journal=Journal(root,'fixture',budget_nano_usd=1,max_calls=1)
        with pytest.raises(ValueError,match='Budget cap'):
            journal.call(backend,'prompt',context={'task_key':'x'},max_output_tokens=10)
    assert not backend.prompts
    root=tmp_path/'calls'
    with writer(root):
        with pytest.raises(FileExistsError):
            with writer(root):
                pass
        journal=Journal(root,'fixture',budget_nano_usd=10_000_000,max_calls=1)
        journal.call(backend,'prompt',context={'task_key':'x'},max_output_tokens=10)
        with pytest.raises(ValueError,match='Call cap'):
            journal.call(backend,'prompt',context={'task_key':'x'},max_output_tokens=10)
    raw=(root/'events.jsonl').read_bytes()
    (root/'events.jsonl').write_bytes(raw[:-1])
    with pytest.raises(ValueError,match='incomplete'):
        inspect(root)
    (root/'events.jsonl').write_bytes(raw.replace(b'prompt',b'tamper',1))
    with pytest.raises(ValueError,match='hash'):
        inspect(root)
    (root/'events.jsonl').write_bytes(raw)
    events=read_events(root)
    (root/'events.jsonl').write_text(''.join(canonical(e)+'\n' for e in events[:-1]))
    state=inspect(root)
    assert state['ambiguous_calls']==1 and state['unsafe_to_continue'] and state['unresolved_reservation_nano_usd']>0


def test_truncation_refusal_context_and_usage_bounds(tmp_path):
    class Truncated(ScriptedBackend):
        def generate(self,prompt):
            result=super().generate(prompt)
            self.last_response['finish_reason']='length'
            return result
    result=execute(tmp_path/'trunc',Truncated(['x\n#### B']*3),settings=Settings(agents=3,rounds=1))
    assert result['final']['status']=='no_valid_answers'
    with pytest.raises(ValueError,match='Context bound'):
        execute(tmp_path/'context',settings=Settings(agents=3,rounds=1,max_prompt_bytes=1))
    assert inspect(tmp_path/'context')['simulated_dispatches']==0
    class Oversized(ScriptedBackend):
        def generate(self,prompt):
            result=super().generate(prompt)
            self.last_response['usage']['output_tokens']=5000
            self.last_response['usage']['total_tokens']=5010
            return replace(result,output_tokens=5000)
    with pytest.raises(RuntimeError,match='Response preserved'):
        execute(tmp_path/'oversize',Oversized(['x\n#### B']))
    assert inspect(tmp_path/'oversize')['unsafe_to_continue']
    assert cost(dict(input_tokens=10,output_tokens=5,total_tokens=15,cached_input_tokens=4),{'input':150,'cached_input':75,'output':600})==4200


def test_frozen_cohort_prepare_validate_and_tamper_detection(tmp_path):
    if not plan.DEFAULT_COHORT.exists():
        pytest.skip('Local historical cohort is not distributed in source checkouts.')
    result=plan.prepare(tmp_path/'plan')
    manifest,tasks,refs=plan.check(tmp_path/'plan')
    assert len(tasks)==len(refs)==282 and result['maximum_reasoning_calls']==6000
    assert len(manifest['smoke_keys'])==12 and result['status']=='blocked_for_live'
    assert result['blockers']==list(BLOCKERS) and result['support']['humaneval']=='unsupported'
    assert all('reference' not in asdict(t) for t in tasks)
    with pytest.raises(ValueError,match='exists'):
        plan.prepare(tmp_path/'plan')
    # Even updating the new plan's own file hashes cannot change frozen membership.
    path=tmp_path/'plan/tasks.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    rows[0]['question']='SECRET_REPLACEMENT'
    path.write_text(''.join(canonical(r)+'\n' for r in rows))
    manifest['files']['tasks.jsonl']=plan.digest(path)
    manifest['plan_id']=fingerprint({k:v for k,v in manifest.items() if k!='plan_id'})
    (tmp_path/'plan/manifest.json').write_text(canonical(manifest)+'\n')
    with pytest.raises(ValueError,match='membership'):
        plan.check(tmp_path/'plan')


def test_cli_live_block_and_offline_reporting_without_credentials(tmp_path,capsys):
    with pytest.raises(SystemExit) as error:
        main(['run'])
    assert error.value.code==2 and 'blocked' in capsys.readouterr().err
    main(['fixture','--output',str(tmp_path/'run')])
    assert json.loads(capsys.readouterr().out)['fixture_verified']
    main(['report',str(tmp_path/'run')])
    report=json.loads(capsys.readouterr().out)
    assert report['completed_episodes']==1 and report['physical_api_attempts']==0
    if plan.DEFAULT_COHORT.exists():
        plan.prepare(tmp_path/'plan')
        with pytest.raises(ValueError,match='not bound'):
            reporting.score(tmp_path/'plan',tmp_path/'run')


def test_plan_bound_offline_score_recovery_and_aggregation_crosscheck(tmp_path):
    if not plan.DEFAULT_COHORT.exists():
        pytest.skip('Local historical cohort unavailable')
    plan.prepare(tmp_path/'plan')
    manifest,tasks,refs=plan.check(tmp_path/'plan')
    public=next(t for t in tasks if t.benchmark=='mmlu')
    root=tmp_path/'run'
    backend=ScriptedBackend(['x\n#### B']*24)
    with writer(root):
        journal=Journal(root,manifest['plan_id'],budget_nano_usd=100_000_000,max_calls=24)
        run_offline_episode(public,backend,ScriptedPolicy([[.5]*6]*4),VectorEncoder({'x':[1,0]}),journal)
    result=reporting.score(tmp_path/'plan',root)
    assert result['benchmarks']['mmlu']['scored']==1
    assert result['benchmarks']['humaneval']['unsupported']==32
    assert result['benchmarks']['gsm8k']['correctness_bounds']==[0,1]
    assert result['accounting']['benchmarks']['mmlu']['simulated_dispatches']==24
    assert result['accounting']['known_cost_nano_usd']==24*4200
    # Repeated offline scoring neither rewrites answers nor regenerates them.
    before=(root/'events.jsonl').read_bytes()
    assert reporting.score(tmp_path/'plan',root)==result
    assert (root/'events.jsonl').read_bytes()==before and len(backend.prompts)==24
    # Independent aggregation catches a changed final answer even if a caller
    # manually recomputes the container's last event hash.
    events=read_events(root)
    events[-1]['result']['final']['prediction']='A'
    events[-1]['hash']=fingerprint({k:v for k,v in events[-1].items() if k!='hash'})
    (root/'events.jsonl').write_text(''.join(canonical(e)+'\n' for e in events))
    with pytest.raises(ValueError,match='final vote'):
        reporting.score(tmp_path/'plan',root)


def test_refused_outputs_are_abstentions_and_usage_evidence_must_match(tmp_path):
    class Refused(ScriptedBackend):
        def generate(self,prompt):
            completion=super().generate(prompt)
            self.last_response['refusal']=True
            return completion
    result=execute(tmp_path/'refused',Refused(['x\n#### B']*3),settings=Settings(agents=3,rounds=1))
    assert result['final']['status']=='no_valid_answers'
    assert reporting.report(tmp_path/'refused')['benchmarks']['mmlu']['refused_calls']==3
    class Inconsistent(ScriptedBackend):
        def generate(self,prompt):
            return replace(super().generate(prompt),input_tokens=999)
    with pytest.raises(RuntimeError,match='Response preserved'):
        execute(tmp_path/'inconsistent',Inconsistent(['x\n#### B']))
    assert inspect(tmp_path/'inconsistent')['unsafe_to_continue']
