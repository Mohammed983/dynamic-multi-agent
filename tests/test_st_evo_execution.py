"""Accounting, backend scope, durable recovery and six-format adapter tests."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src import single_agent_poc as poc
from src.arithmetic_data import object_hash
from src.method_backend import OpenAIMethodLLM
from src.method_execution import Ledger, writer
from src.method_protocol import MethodRequest, MethodCompletion
from src.methods.st_evo import study, planning, artifacts
from src.methods.st_evo.memory import TrajectoryMemory
from src.methods.st_evo.prompts import ROLES
from src.openai_client import MODEL


@pytest.fixture(autouse=True, scope='module')
def threads():
    previous = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config():
    original = poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')
    return planning.configuration({'config': original}, '10') | {'minimum_request_interval_seconds': 0}


def completion(**changes):
    return MethodCompletion(**(dict(text='#### 6', model=MODEL, request_id='synthetic', finish_reason='stop', refusal=False,
        usage=dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4), latency=.1,
        logprobs=[dict(token='6', top_logprobs=[dict(token='6',logprob=math.log(.5)),dict(token='7',logprob=math.log(.5))])]) | changes))


class Backend:
    def __init__(self): self.calls=[]; self.result=completion(); self.last_response=None
    def generate_request(self, request): self.calls.append(request); return self.result
    def close(self): pass


def request(text='question'):
    return MethodRequest((dict(role='system', content='system'), dict(role='user', content=text)), top_logprobs=20)


def test_structured_backend_exact_messages_logprobs_endpoint_and_no_retries(monkeypatch):
    import openai
    seen = []
    clients = []
    alternative = SimpleNamespace(token='x',logprob=-.5)
    response = SimpleNamespace(model=MODEL, _request_id='req', usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5,
        total_tokens=15, prompt_tokens_details=SimpleNamespace(cached_tokens=4)),
        choices=[SimpleNamespace(message=SimpleNamespace(content='answer', refusal=None),finish_reason='stop',
            logprobs=SimpleNamespace(content=[SimpleNamespace(token='x', top_logprobs=[alternative])]))])
    def create(**kw): seen.append(kw); return response
    def client(**kw):
        clients.append(kw)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),close=lambda:None)
    monkeypatch.setattr(openai, 'OpenAI', client)
    monkeypatch.setenv('OPENAI_BASE_URL','https://untrusted.invalid')
    llm = OpenAIMethodLLM(api_key='fixture-credential')
    result=llm.generate_request(request())
    assert clients == [dict(api_key='fixture-credential',base_url='https://api.openai.com/v1',max_retries=0,timeout=60)]
    assert seen == [dict(model=MODEL,messages=list(request().messages),n=1,temperature=1.,max_completion_tokens=2048,
                         stream=False,store=False,logprobs=True,top_logprobs=20)]
    assert result.usage['cached_input_tokens']==4 and result.logprobs[0]['top_logprobs'][0]['logprob']==-.5
    with pytest.raises(Exception,match='credential_in_prompt'):
        llm.generate_request(request('fixture-credential'))
    assert len(seen)==1


def test_ledger_cached_cost_replay_and_changed_prompt(tmp_path):
    backend=Backend(); ledger=Ledger(tmp_path,'plan',config())
    with writer(tmp_path):
        first=ledger.call('evaluation/q/final',request(),backend)
        assert ledger.call('evaluation/q/final',request(),None)==first
    assert len(backend.calls)==1
    state=Ledger(tmp_path,'plan',config()).inspect()
    assert state['known_cost_nano_usd']==4200 and state['physical_calls']==1
    assert state['reserved_exposure_nano_usd']==0
    with pytest.raises(ValueError,match='prompt'):
        ledger.call('evaluation/q/final',request('changed'),backend)


@pytest.mark.parametrize('bad', ['unknown','model','output_bound'])
def test_unsafe_returned_response_is_durable_and_blocks_future_dispatch(tmp_path,bad):
    backend=Backend()
    changes = {'unknown':dict(usage=None),'model':dict(model='wrong'),
               'output_bound':dict(usage=dict(input_tokens=10,output_tokens=2049,total_tokens=2059,cached_input_tokens=0))}
    backend.result=completion(**changes[bad]); ledger=Ledger(tmp_path,'plan',config())
    with pytest.raises(RuntimeError): ledger.call('first',request(),backend)
    assert 'first' in ledger.inspect()['responses']
    with pytest.raises(RuntimeError): ledger.call('second',request(),backend)
    assert len(backend.calls)==1
    if bad=='unknown':
        assert ledger.inspect()['reserved_exposure_nano_usd']>0


def test_known_failure_requires_explicit_linked_retry_and_all_attempts_count(tmp_path):
    backend=Backend()
    def fail(req):
        backend.last_response=dict(usage=completion().usage)
        raise RuntimeError('synthetic provider failure')
    backend.generate_request=fail
    ledger=Ledger(tmp_path,'plan',config())
    with pytest.raises(RuntimeError): ledger.call('slot',request(),backend)
    backend.generate_request=lambda req: completion()
    with pytest.raises(RuntimeError,match='explicit recovery'): ledger.call('slot',request(),backend)
    ledger.call('slot',request(),backend,restart=True)
    state=ledger.inspect()
    assert state['physical_calls']==2 and state['known_cost_nano_usd']==8400
    assert len(state['attempts'])==2


def test_unknown_failure_and_ambiguous_dispatch_are_not_automatically_replayed(tmp_path):
    ledger=Ledger(tmp_path,'plan',config())
    ledger.append('reserved',slot='slot',attempt='a',parent=None,request_sha256=object_hash(asdict(request())),
                  input_bound=2000,reservation=2000000,request=asdict(request()))
    ledger.append('dispatched',slot='slot',attempt='a',time=0)
    with pytest.raises(RuntimeError,match='Unknown usage'): ledger.call('slot',request(),Backend(),restart=True)
    assert ledger.inspect()['physical_calls']==1


def test_budget_and_context_stop_before_dispatch_and_journal_corruption(tmp_path):
    backend=Backend()
    ledger=Ledger(tmp_path,'plan',config()|{'budget_nano_usd':1})
    with pytest.raises(RuntimeError,match='budget'): ledger.call('q',request(),backend)
    assert not backend.calls and not ledger.events
    ledger=Ledger(tmp_path,'plan',config()|{'context_token_limit':2049})
    with pytest.raises(RuntimeError,match='context'): ledger.call('q',request(),backend)
    ledger=Ledger(tmp_path,'plan',config())
    ledger.call('q',request(),backend)
    path=tmp_path/'calls.jsonl'
    path.write_text(path.read_text().replace('synthetic','tampered'))
    with pytest.raises(ValueError,match='hash chain'): Ledger(tmp_path,'plan',config())
    path.write_text('{')
    with pytest.raises(ValueError,match='Incomplete'): Ledger(tmp_path,'plan',config())


@pytest.fixture
def fixture_study(tmp_path,monkeypatch):
    # Entirely synthetic checkpoint/backend fixture, never a real training run.
    plan_path=tmp_path/'plan'; (plan_path/'checkpoints').mkdir(parents=True)
    items=[dict(key='gsm8k/q1',benchmark='gsm8k',item_id='q1',question='Synthetic public task 1',split='validation',
                answer_format='numeric',option_labels='ABCDE',prompt_style='default',provenance={}),
           dict(key='aqua_rat/q2',benchmark='aqua_rat',item_id='q2',question='Synthetic public task 2',split='validation',
                answer_format='option',option_labels='ABCDE',prompt_style='default',provenance={})]
    refs=dict(zip([i['key'] for i in items],['6','A']))
    plan=dict(plan_id='synthetic-st-evo-plan',phase='evaluation',profile='fixture',config=config(),
              seed=42,smoke_keys=[i['key'] for i in items],selected_count=2,nominal_calls=26,recovery_call_allowance=1)
    for name in ('gsm8k','aqua_rat'):
        artifacts.save_checkpoint(plan_path/'checkpoints'/f'{name}.pt',artifacts.new_scheduler(42),TrajectoryMemory(),
                                  benchmark=name,provenance={'training_keys':[]},seed=42,updates=1,training_complete=True)
    torch.manual_seed(4)
    embedding=dict(vectors={artifacts.text_key(text):torch.randn(384).tolist() for text in artifacts.embedding_texts(items)})
    monkeypatch.setattr(study,'check',lambda *a,**k:(plan,items,refs,embedding))
    backend=Backend()
    def generate(req):
        backend.calls.append(req)
        final='Final decision maker' in req.messages[0]['content']
        return completion(text=('Final answer: A' if 'task 2' in req.messages[1]['content'] else '#### 6') if final else 'analysis')
    backend.generate_request=generate
    monkeypatch.setattr(study,'OpenAIMethodLLM',lambda **kw:backend)
    monkeypatch.setenv('OPENAI_API_KEY','fixture-not-live')
    return SimpleNamespace(plan=plan,path=plan_path,root=tmp_path/'run',items=items,backend=backend,refs=refs)


def authorize_fixture(s,tmp_path):
    receipt=tmp_path/'fixture_approval.json'
    study.authorize(s.path,receipt,funding_confirmed=True)
    return receipt


def test_full_fixture_workflow_recovery_offline_scoring_and_completed_keyless_resume(fixture_study,tmp_path,monkeypatch):
    s=fixture_study
    with pytest.raises(ValueError,match='No ST-EVO'): study.run(s.path,s.root)
    assert not s.root.exists() and not s.backend.calls
    receipt=authorize_fixture(s,tmp_path)
    result=study.run(s.path,s.root,authorization_file=receipt)
    assert result['physical_calls']==26
    assert all(r['correct']==1 for r in result['benchmarks'].values())
    before=(s.root/'calls.jsonl').read_bytes()
    monkeypatch.setattr(study,'OpenAIMethodLLM',lambda **kw:pytest.fail('No backend on completed resume'))
    monkeypatch.delenv('OPENAI_API_KEY')
    study.run(s.path,s.root)
    study.score(s.path,s.root)
    assert before==(s.root/'calls.jsonl').read_bytes()


def test_interrupted_node_replays_committed_outputs_with_identical_graph(fixture_study,tmp_path):
    s=fixture_study; receipt=authorize_fixture(s,tmp_path)
    original=s.backend.generate_request
    def fail_once(req):
        if len(s.backend.calls)==3:
            s.backend.calls.append(req)
            s.backend.last_response=dict(usage=completion().usage)
            raise RuntimeError('synthetic failure')
        return original(req)
    s.backend.generate_request=fail_once
    with pytest.raises(RuntimeError): study.run(s.path,s.root,authorization_file=receipt)
    state=Ledger(s.root,s.plan['plan_id'],s.plan['config']).inspect()
    failed=next(slot for slot,a in state['latest'].items() if state['attempts'][a]['status']=='failed')
    s.backend.generate_request=original
    result=study.run(s.path,s.root,authorization_file=receipt,restart_slots=[failed])
    assert result['physical_calls']==27
    assert sum(row['correct'] for row in result['benchmarks'].values())==2


def test_score_failure_never_regenerates_committed_final(fixture_study,tmp_path,monkeypatch):
    s=fixture_study; receipt=authorize_fixture(s,tmp_path)
    original=study._score
    monkeypatch.setattr(study,'_score',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('fixture scoring outage')))
    with pytest.raises(RuntimeError): study.run(s.path,s.root,authorization_file=receipt)
    before=len(s.backend.calls)
    assert before==13
    monkeypatch.setattr(study,'_score',original)
    study.score(s.path,s.root)
    assert len(s.backend.calls)==before
    study.run(s.path,s.root,authorization_file=receipt)
    assert len(s.backend.calls)==26


def test_training_checkpoint_commit_survives_crash_without_duplicate_update(fixture_study,tmp_path,monkeypatch):
    s=fixture_study
    # Synthetic labels/completions only: tests checkpoint atomicity, not a benchmark training run.
    s.items[:]=[dict(s.items[0],key=f'gsm8k/train{i}',item_id=f'train{i}',question=f'Synthetic training example {i}',split='train')
                for i in range(4)]
    s.refs.clear(); s.refs.update({i['key']:'6' for i in s.items})
    s.plan.update(phase='training',benchmark='gsm8k',selected_count=4,nominal_calls=52,
                  smoke_keys=[i['key'] for i in s.items],selection=dict(count=4,seed=42,development=8),
                  audit={'fixture':True},encoder_identity='fixture',files={'embeddings.json':'fixture'})
    torch.manual_seed(4)
    embedding=dict(vectors={artifacts.text_key(t):torch.randn(384).tolist() for t in artifacts.embedding_texts(s.items)})
    monkeypatch.setattr(study,'check',lambda *a,**kw:(s.plan,s.items,s.refs,embedding))
    receipt=tmp_path/'train_approval.json'
    study.authorize(s.path,receipt,stage='training',funding_confirmed=True)
    save=study.save_checkpoint
    def crash_after_commit(*a,**kw):
        save(*a,**kw)
        raise RuntimeError('synthetic crash after atomic update')
    monkeypatch.setattr(study,'save_checkpoint',crash_after_commit)
    with pytest.raises(RuntimeError,match='atomic update'):
        study.train(s.path,s.root,authorization_file=receipt)
    _,memory,payload=artifacts.load_checkpoint(s.root/'checkpoint.pt',benchmark='gsm8k')
    assert payload['updates']==1 and len(memory.items)==4
    assert len(s.backend.calls)==52
    before=(s.root/'checkpoint.pt').read_bytes()
    monkeypatch.setattr(study,'save_checkpoint',save)
    study.train(s.path,s.root,authorization_file=receipt)
    assert len(s.backend.calls)==52 and before==(s.root/'checkpoint.pt').read_bytes()


def test_physical_ceiling_includes_failed_attempts(fixture_study,tmp_path):
    s=fixture_study
    s.plan['nominal_calls']=0; s.plan['smoke_keys']=[]; s.plan['recovery_call_allowance']=0
    ledger=Ledger(s.root,s.plan['plan_id'],s.plan['config'])
    calls=study._Calls(ledger,s.plan,None,'smoke',[])
    with pytest.raises(RuntimeError,match='ceiling'):
        calls.call(s.items[0],'round/0/agent/0',request())
    assert not s.backend.calls


@pytest.mark.parametrize('benchmark,kind,answer,expected',[
    ('gsm8k','numeric','#### 1/2',True),('multi_arith','numeric','#### .5',True),
    ('svamp','numeric','#### 0.5',True),('aqua_rat','option','Final answer: E',True),
    ('mmlu','option','Final answer: E',False),('mmlu','option','Final answer: D.',False),
    ('humaneval','code','    return 6\n',True)])
def test_all_six_scoring_adapters_without_generation(tmp_path,benchmark,kind,answer,expected):
    from src.reasoning_modes import parse_response
    item=dict(key='fixture',benchmark=benchmark,answer_format=kind,option_labels='ABCD' if benchmark=='mmlu' else 'ABCDE',
              question='def f():\n    """scaffold"""\n',reasoning_mode='vanilla')
    parsed=parse_response(item,answer)
    outcome=dict(sha256='outcome',parsed=parsed)
    class Evaluator:
        def evaluate(self,task,prediction):
            assert task['test']=='PRIVATE TEST' and prediction=='    return 6\n'
            return dict(passed=True,status='passed')
    ref='task' if kind=='code' else '0.5' if kind=='numeric' else 'E'
    row=study._score(tmp_path,dict(plan_id='fixture'),item,ref,outcome,Evaluator(),{'task':{'test':'PRIVATE TEST'}})
    assert row['correct']==expected


def test_internal_holdout_freezes_checkpoint_and_completed_resume_needs_no_provider(fixture_study, tmp_path, monkeypatch):
    s = fixture_study
    s.plan.update(phase='internal_holdout', benchmark='gsm8k', smoke_keys=[])
    s.items[:] = [dict(s.items[0], data_role='internal_holdout')]
    s.plan.update(selected_count=1, nominal_calls=13)
    receipt = tmp_path/'holdout_approval.json'
    with pytest.raises(ValueError):
        study.authorize(s.path, receipt, stage='training', funding_confirmed=True)
    study.authorize(s.path, receipt, stage='holdout', funding_confirmed=True)
    before = (s.path/'checkpoints/gsm8k.pt').read_bytes()
    monkeypatch.setattr(TrajectoryMemory, 'admit', lambda *a, **kw:pytest.fail('holdout admitted memory'))
    first = study.run(s.path, s.root, stage='holdout', authorization_file=receipt)
    assert len(s.backend.calls) == 13 and first['benchmarks']['gsm8k']['scored'] == 1
    assert before == (s.path/'checkpoints/gsm8k.pt').read_bytes()
    monkeypatch.delenv('OPENAI_API_KEY')
    monkeypatch.setattr(study, 'OpenAIMethodLLM', lambda **kw:pytest.fail('completed resume constructed provider'))
    second = study.run(s.path, s.root, stage='holdout')
    assert first == second and len(s.backend.calls) == 13
    with pytest.raises(ValueError, match='training plan'):
        study.train(s.path, s.root)


def test_training_crash_before_checkpoint_replays_paid_responses_and_matches_one_update(fixture_study, tmp_path, monkeypatch):
    s = fixture_study
    s.items[:] = [dict(s.items[0], key=f'gsm8k/train{i}', item_id=f'train{i}',
                      question=f'Synthetic recovery training {i}', split='train') for i in range(4)]
    s.refs.clear(); s.refs.update({i['key']:'6' for i in s.items})
    s.plan.update(phase='training', benchmark='gsm8k', selected_count=4, nominal_calls=52,
                  smoke_keys=[i['key'] for i in s.items], selection=dict(count=4, seed=42, development=8),
                  audit={'fixture':True}, encoder_identity='fixture', files={'embeddings.json':'fixture'})
    torch.manual_seed(4)
    embedding = dict(vectors={artifacts.text_key(t):torch.randn(384).tolist() for t in artifacts.embedding_texts(s.items)})
    monkeypatch.setattr(study, 'check', lambda *a, **kw:(s.plan, s.items, s.refs, embedding))
    receipt = tmp_path/'train_approval.json'
    study.authorize(s.path, receipt, stage='training', funding_confirmed=True)
    save = study.save_checkpoint
    def fail_before_commit(*a, **kw):
        raise RuntimeError('synthetic failure before checkpoint commit')
    monkeypatch.setattr(study, 'save_checkpoint', fail_before_commit)
    with pytest.raises(RuntimeError, match='before checkpoint'):
        study.train(s.path, s.root, authorization_file=receipt)
    assert not (s.root/'checkpoint.pt').exists() and len(s.backend.calls) == 52
    monkeypatch.setattr(study, 'save_checkpoint', save)
    study.train(s.path, s.root, authorization_file=receipt)
    assert len(s.backend.calls) == 52
    recovered, memory, payload = artifacts.load_checkpoint(s.root/'checkpoint.pt')
    assert payload['updates'] == 1 and payload['optimizer'] and payload['rng_state'].dtype == torch.uint8
    fingerprint = artifacts.tensor_fingerprint(recovered, memory)
    study.train(s.path, tmp_path/'uninterrupted_control', authorization_file=receipt)
    control, control_memory, _ = artifacts.load_checkpoint(tmp_path/'uninterrupted_control/checkpoint.pt')
    assert artifacts.tensor_fingerprint(control, control_memory) == fingerprint


def unresolved_ledger(root, *, allowed):
    ledger = Ledger(root, 'plan', config(), allow_abandoned=allowed)
    ledger.append('reserved', slot='slot', attempt='lost', parent=None,
                  request_sha256=object_hash(asdict(request())), input_bound=2000,
                  reservation=2000000, request=asdict(request()))
    ledger.append('dispatched', slot='slot', attempt='lost', time=0)
    return ledger


def test_operator_abandonment_preserves_unknown_charge_and_requires_exact_restart(tmp_path):
    ledger = unresolved_ledger(tmp_path, allowed=True)
    original = ledger.path.read_bytes()
    with pytest.raises(RuntimeError, match='Unknown usage'):
        ledger.call('slot', request(), Backend(), restart=True)
    ledger.abandon('lost', evidence_sha256='e'*64, authorization_sha256='a'*64,
                   reason='Verified process exit; retain full unknown charge.')
    state = ledger.inspect()
    assert state['physical_calls'] == 1 and state['unknown_usage_attempts'] == 1
    assert state['blocking_unknown_usage_attempts'] == 0
    assert state['reserved_exposure_nano_usd'] == 2000000
    assert ledger.path.read_bytes().startswith(original)
    with pytest.raises(RuntimeError, match='explicit recovery'):
        ledger.call('slot', request(), Backend())
    backend = Backend()
    ledger.call('slot', request(), backend, restart=True)
    state = ledger.inspect()
    assert len(backend.calls) == 1 and state['physical_calls'] == 2
    assert state['unknown_usage_attempts'] == 1 and state['reserved_exposure_nano_usd'] == 2000000
    assert state['known_cost_nano_usd'] == 4200
    assert state['attempts'][state['latest']['slot']]['start']['parent'] == 'lost'
    with pytest.raises(ValueError, match='Unapproved'):
        Ledger(tmp_path, 'plan', config())


def test_abandonment_cannot_bypass_default_guard_or_fabricate_usage(tmp_path):
    ledger = unresolved_ledger(tmp_path, allowed=False)
    with pytest.raises(ValueError, match='explicitly permitted'):
        ledger.abandon('lost', evidence_sha256='e'*64, authorization_sha256='a'*64, reason='dead process')
    ledger = Ledger(tmp_path, 'plan', config(), allow_abandoned=True)
    with pytest.raises(ValueError, match='hashes'):
        ledger.abandon('lost', evidence_sha256='', authorization_sha256='a'*64, reason='dead process')
    ledger.append('abandoned', slot='slot', attempt='lost', usage=completion().usage,
                  evidence_sha256='e'*64, authorization_sha256='a'*64, reason='forged zero-cost closure')
    with pytest.raises(ValueError, match='invalid'):
        ledger.inspect()


def test_abandoned_reservation_still_blocks_over_budget_retry(tmp_path):
    ledger = unresolved_ledger(tmp_path, allowed=True)
    ledger.abandon('lost', evidence_sha256='e'*64, authorization_sha256='a'*64, reason='dead process')
    ledger.config = ledger.config | {'budget_nano_usd':2000000}
    backend = Backend()
    with pytest.raises(RuntimeError, match='budget'):
        ledger.call('slot', request(), backend, restart=True)
    assert not backend.calls and ledger.inspect()['physical_calls'] == 1


def test_recovery_migration_retains_old_evidence_and_accounting(tmp_path, monkeypatch):
    from src.methods.st_evo import recovery
    from src.arithmetic_data import digest
    old_run, new_run = tmp_path/'old', tmp_path/'recovered'
    old = dict(plan_id='old-plan', phase='training', config=config(), recovery_call_allowance=0,
               files={'embeddings.json':'unchanged-embeddings'}, benchmark='gsm8k')
    new = dict(old, plan_id='new-plan', recovery_call_allowance=1)
    items = [dict(key='gsm8k/q',question='public question')]
    old_path, new_path = tmp_path/'old-plan', tmp_path/'new-plan'
    monkeypatch.setattr(recovery, 'check', lambda path, **kw:((old if path==old_path else new), items, {'gsm8k/q':'6'}, {}))
    monkeypatch.setattr(recovery, '_stopped', lambda pid:None)
    ledger = Ledger(old_run, old['plan_id'], config())
    ledger.call('training/gsm8k/q/round/0/agent/0', request(), Backend())
    ledger.append('reserved',slot='training/gsm8k/q/round/0/agent/1',attempt='lost',parent=None,
                  request_sha256=object_hash(asdict(request())),input_bound=2000,reservation=2000000,request=asdict(request()))
    ledger.append('dispatched',slot='training/gsm8k/q/round/0/agent/1',attempt='lost',time=0)
    before = ledger.path.read_bytes()
    incident=tmp_path/'evidence.json'
    incident.write_text(json.dumps(dict(lost_process_pid=123,ambiguous_attempt='lost',
                         ambiguous_slot='training/gsm8k/q/round/0/agent/1',
                         ledger_chain_head=ledger.events[-1]['sha256'],preserved_files={'calls.jsonl':digest(ledger.path)})))
    migration = recovery.stage(old_path, old_run, new_path, new_run, incident)
    assert ledger.path.read_bytes() == before
    imported = Ledger(new_run, new['plan_id'], config(), allow_abandoned=True)
    assert imported.inspect()['physical_calls'] == 2 and imported.inspect()['known_cost_nano_usd'] == 4200
    assert imported.inspect()['reserved_exposure_nano_usd'] == 2000000
    assert imported.inspect()['blocking_unknown_usage_attempts'] == 1
    assert len(imported.events) == len(ledger.events)
    assert imported.events[0]['migration']['source_event_sha256'] == ledger.events[0]['sha256']
    assert migration['source_ledger_sha256'] == digest(ledger.path)
    receipt=tmp_path/'recovery_approval.json';receipt.write_text('{}')
    monkeypatch.setattr(study, '_authorization', lambda *a:None)
    recovery.abandon(new_path, new_run, incident, receipt)
    final = Ledger(new_run, new['plan_id'], config(), allow_abandoned=True).inspect()
    assert final['blocking_unknown_usage_attempts'] == 0 and final['unknown_usage_attempts'] == 1
    assert final['reserved_exposure_nano_usd'] == 2000000
    assert ledger.path.read_bytes() == before
    assert (new_run/'interruption_evidence.json').read_bytes() == incident.read_bytes()


def test_recovery_refuses_a_live_writer():
    from src.methods.st_evo.recovery import _stopped
    import os
    with pytest.raises(ValueError, match='still alive'):
        _stopped(os.getpid())


def test_evaluation_releases_each_journal_before_reopening(fixture_study,tmp_path,monkeypatch):
    import weakref,gc
    live=weakref.WeakSet()
    class OneLedgerAtATime(Ledger):
        def __init__(self,*args,**kwargs):
            gc.collect()
            assert len(live)==0, 'Evaluation retained a duplicate decoded call journal.'
            super().__init__(*args,**kwargs)
            live.add(self)
    monkeypatch.setattr(study,'Ledger',OneLedgerAtATime)
    s=fixture_study
    receipt=tmp_path/'smoke_approval.json'
    study.authorize(s.path,receipt,funding_confirmed=True)
    study.run(s.path,s.root,authorization_file=receipt)
    assert len(s.backend.calls)==26


def test_disjoint_benchmark_workers_preserve_original_keys_and_keyless_resume(fixture_study, tmp_path, monkeypatch):
    from src.methods.st_evo import rate_gate
    s = fixture_study
    s.plan['execution_rate_policy'] = {'fixture': True}
    admitted = []
    def admit(value, request, max_output, plan_id, slot, guard):
        guard()
        admitted.append(slot)
        return dict(id=str(len(admitted)), prompt_bound=100000)
    monkeypatch.setattr(rate_gate, 'admit', admit)
    monkeypatch.setattr(rate_gate, 'complete', lambda *a, **kw: None)
    receipt = authorize_fixture(s, tmp_path)
    original_keys = {i['key'] for i in s.items}
    first = study.run(s.path, s.root, authorization_file=receipt, benchmark='gsm8k')
    assert first['physical_calls'] == 13 and first['benchmarks']['gsm8k']['scored'] == 1
    before = (s.root/'calls.jsonl').read_bytes()
    study.run(s.path, s.root, benchmark='gsm8k')
    assert before == (s.root/'calls.jsonl').read_bytes() and len(admitted) == 13
    with pytest.raises(ValueError, match='scope mismatch'):
        study.run(s.path, s.root, benchmark='aqua_rat', authorization_file=receipt)
    with pytest.raises(ValueError, match='scope mismatch'):
        study.run(s.path, s.root, authorization_file=receipt)
    second_root = tmp_path/'second_worker'
    second = study.run(s.path, second_root, authorization_file=receipt, benchmark='aqua_rat')
    assert second['physical_calls'] == 13 and second['benchmarks']['aqua_rat']['scored'] == 1
    owned = [json.loads((root/'benchmark_scope.json').read_text())['keys'] for root in (s.root, second_root)]
    assert not set(owned[0]) & set(owned[1]) and set(owned[0]+owned[1]) == original_keys
    assert len(admitted) == len(set(admitted)) == 26
