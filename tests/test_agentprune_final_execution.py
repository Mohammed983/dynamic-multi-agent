"""Offline lifecycle regressions on synthetic questions, never final-test tuning."""
from copy import deepcopy
import json
from pathlib import Path
import socket

import pytest

from src.methods.agentprune import final_execution as ex
from src.methods.agentprune.artifacts import identity, read, seal, verified, write
from src.methods.agentprune.config import Config, BENCHMARKS
from src.methods.agentprune.graph import Graph
from src.methods.agentprune.ledger import Ledger
from src.llm_client import Completion


class PublicEvaluator:
    environment = {'synthetic':True}
    def evaluate(self, task, text):
        good = 'return value' in (text or '')
        return dict(passed=good, status='passed' if good else 'assertion_failure')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(socket, 'create_connection', lambda *a, **k: pytest.fail('No network allowed'))
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: pytest.fail('No DNS allowed'))


@pytest.fixture
def harness(tmp_path, monkeypatch):
    config = Config(agents=4,reasoning_rounds=1,code_rounds=1,iterations=1,batch_size=1,
                    training_questions=1,answer_contract='explicit_choice_v2',
                    evaluation_arms=['pruned'],study_purpose='validation_smoke')
    origin = dict(config=config.to_dict())
    public = [dict(key=f'{name}/synthetic-test-{name}',benchmark=name,split='test',
                   question='def synthetic():\n    """Synthetic task."""\n' if name=='humaneval' else f'Synthetic {name} question?')
              for name in BENCHMARKS]
    plan_root = tmp_path/'plan'
    (plan_root/'cohort').mkdir(parents=True)
    (plan_root/'origin').mkdir()
    (plan_root/'cohort/questions.jsonl').write_text(''.join(json.dumps(i)+'\n' for i in public))
    write(plan_root/'origin/study.json',seal(origin))
    banks = {}
    for name in BENCHMARKS:
        graph = Graph(config);graph.prune()
        bank = dict(benchmark=name,simulated=False,graph=graph.state(),
                    optimizer_cpu_seconds=.01,optimizer_wall_seconds=.02,elapsed_seconds=.1)
        banks[name] = bank
        write(plan_root/f'origin/learned_{name}.json',seal(bank))
    limits = dict(budget_nano_usd=10**9,max_calls=100,evaluation_budget_nano_usd=10**9,
                  evaluation_max_calls=100,setup_budget_nano_usd=1,setup_max_calls=1)
    plan = dict(schema=2,settings=config.to_dict(),limits=limits,pricing=dict(input=150,cached=75,output=600),
                execution=dict(adapter='agentprune_final_v1',context_token_bound=128000,receipt_lifetime_seconds=86400),
                evaluator=dict(source_sha256=ex.evaluator_source_hash(),settings={},prepared_root='synthetic-only'),
                selected_count=6,counts={k:1 for k in BENCHMARKS},logical_generation_calls=30,
                origin=dict(ledger_summary=dict(setup=dict(known_nano_usd=1000,held_nano_usd=200))))
    # Only the test harness substitutes a small synthetic plan. Production _plan
    # always verifies exact shared 2,286 membership, real banks and all hashes.
    monkeypatch.setattr(ex,'_plan',lambda root:deepcopy(plan))
    monkeypatch.setattr(ex.study,'learned',lambda root,name,manifest,simulated:deepcopy(banks[name]))
    refs = {i['key']: 'HumanEval/synthetic' if i['benchmark']=='humaneval' else 'A' if i['benchmark'] in ('mmlu','aqua_rat') else '0' for i in public}
    monkeypatch.setattr(ex.final_cohort,'check',lambda *a,**k:({},public,refs))
    monkeypatch.setattr(ex.humaneval_data,'read_lock',lambda:{'split_membership':{'test':['HumanEval/synthetic']}})
    monkeypatch.setattr(ex.humaneval_data,'evaluator_tasks',lambda root,split:{'HumanEval/synthetic':dict(prompt=public[-1]['question'])} if split=='test' else pytest.fail('Wrong evaluator split'))
    return dict(plan=plan,plan_root=plan_root,run=tmp_path/'run',public=public,config=config)


class NoCalls(ex.FixtureBackend):
    def generate(self,prompt):
        pytest.fail('Resume must not regenerate')


def start(h, simulated=True):
    return ex.initialize(h['plan_root'],h['run'],simulated=simulated)


def test_full_fixture_score_and_completed_keyless_replay(harness):
    h=harness;start(h)
    assert ex.evaluate(h['run'],ex.FixtureBackend())['completed']==6
    assert ex.score(h['run'],evaluator=PublicEvaluator())['new_scores']==6
    report=ex.report(h['run'])
    assert report['complete'] and report['simulated']
    assert report['evaluation_accounting']['calls']==30
    assert report['original_setup_accounting']['held_nano_usd']==200
    assert report['setup_inclusive_known_nano_usd']==1000+report['evaluation_only_known_nano_usd']
    hashes={p.name:p.read_bytes() for p in h['run'].iterdir() if p.is_file()}
    ex.evaluate(h['run'],NoCalls())
    assert ex.score(h['run'])['new_scores']==0
    assert hashes=={p.name:p.read_bytes() for p in h['run'].iterdir() if p.is_file()}


def test_no_hidden_test_loader_or_reference_access_from_runtime(harness,monkeypatch):
    h=harness;start(h)
    monkeypatch.setattr(ex.humaneval_data,'evaluator_tasks',lambda *a,**k:pytest.fail('Hidden tests in runtime'))
    monkeypatch.setattr(ex.final_cohort,'check',lambda *a,**k:pytest.fail('Runtime requested references'))
    class Inspect(ex.FixtureBackend):
        def generate(self,prompt):
            assert 'HumanEval/synthetic' not in prompt
            assert 'canonical_solution' not in prompt
            return super().generate(prompt)
    ex.evaluate(h['run'],Inspect())


def test_partial_replay_does_not_repeat_committed_calls(harness):
    h=harness;start(h)
    class Crash(ex.FixtureBackend):
        n=0
        def generate(self,prompt):
            self.n+=1
            if self.n==4:raise ConnectionError('synthetic')
            return super().generate(prompt)
    with pytest.raises(RuntimeError,match='reservation retained'):
        ex.evaluate(h['run'],Crash())
    _,_,_,_,_,book=ex._load(h['run'])
    committed={k:deepcopy(v['response']) for k,v in book.calls.items() if v['response']}
    failed=[k for k,v in book.calls.items() if v['failure']]
    with pytest.raises(RuntimeError,match='unresolved'):
        ex.evaluate(h['run'],NoCalls())
    ex.recover(h['run'],failed)
    class Count(ex.FixtureBackend):
        n=0
        def generate(self,prompt):self.n+=1;return super().generate(prompt)
    backend=Count();ex.evaluate(h['run'],backend)
    assert backend.n==27
    _,_,_,_,_,book=ex._load(h['run'])
    assert all(book.calls[k]['response']==v for k,v in committed.items())
    assert book.summary()['evaluation']['calls']==31
    assert book.summary()['evaluation']['unknown_usage']==1
    assert book.summary()['evaluation']['held_nano_usd']>0
    with pytest.raises(ValueError,match='uncommitted'):
        ex.recover(h['run'],list(committed)[:1])


@pytest.mark.parametrize('damage',['missing','empty','truncate'])
def test_lost_journal_never_regenerates(harness,damage):
    h=harness;start(h);ex.evaluate(h['run'],ex.FixtureBackend())
    path=h['run']/'calls.jsonl'
    if damage=='missing':path.unlink()
    elif damage=='empty':path.write_bytes(b'')
    else:path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError,match='journal'):
        ex.evaluate(h['run'],NoCalls())


def test_changed_result_rejected_without_new_dispatch(harness):
    h=harness;start(h);ex.evaluate(h['run'],ex.FixtureBackend())
    path=next(h['run'].glob('result_*.json'));value=verified(read(path))
    value['answer']='#### 99999';write(path,seal(value))
    before=(h['run']/'calls.jsonl').read_bytes()
    with pytest.raises(ValueError,match='replay mismatch'):
        ex.report(h['run'])
    assert (h['run']/'calls.jsonl').read_bytes()==before


@pytest.mark.parametrize('field,value',[('usage',None),('returned_model','wrong-model')])
def test_unknown_usage_model_mismatch_halts_without_retries(harness,field,value):
    h=harness;start(h,False)
    class Bad:
        simulated=False
        model=h['config'].model
        def generate(self,prompt):
            self.last_response=dict(usage=dict(input_tokens=10,output_tokens=2,total_tokens=12,cached_input_tokens=0),
                returned_model=self.model,finish_reason='stop',refusal=False)
            self.last_response[field]=value
            return Completion('#### 0',10,2,.1)
    # A public synthetic probe only; no actual isolated task or provider.
    with pytest.raises(RuntimeError,match='usage halts'):
        ex.evaluate(h['run'],Bad(),evaluator=PublicEvaluator())
    assert len(ex._load(h['run'])[-1].calls)==1
    with pytest.raises(RuntimeError,match='unresolved'):
        ex.evaluate(h['run'],Bad(),evaluator=PublicEvaluator())


def test_invalid_final_is_retained_and_next_question_runs(harness):
    h=harness;start(h)
    class Invalid(ex.FixtureBackend):
        def generate(self,prompt):
            return Completion('no final answer',10,3,0.)
    ex.evaluate(h['run'],Invalid())
    ex.score(h['run'],evaluator=PublicEvaluator())
    report=ex.report(h['run'])
    assert report['complete']
    assert all(r['invalid']==1 and r['correct']==0 for r in report['benchmarks'].values())
    assert report['evaluation_accounting']['calls']==30


def test_budget_rejects_before_dispatch(harness):
    h=harness;h['plan']['limits']['budget_nano_usd']=1;start(h)
    with pytest.raises(RuntimeError,match='cap reached'):
        ex.evaluate(h['run'],NoCalls())
    assert (h['run']/'calls.jsonl').read_bytes()==b''


def test_context_bound_rejects_before_dispatch(harness):
    h=harness;h['plan']['execution']['context_token_bound']=1;start(h)
    with pytest.raises(RuntimeError,match='context bound'):
        ex.evaluate(h['run'],NoCalls())
    assert (h['run']/'calls.jsonl').read_bytes()==b''


def test_receipts_distinct_from_development_and_simulation(harness,monkeypatch):
    h=harness;start(h)
    with pytest.raises(ValueError,match='explicit funding'):
        ex.authorize(h['run'],h['run']/'auth.json',funding_confirmed=True,rates_confirmed=True)
    h['run']=h['run'].parent/'real';start(h,False)
    monkeypatch.setattr(ex,'_probe',lambda *a,**k:{'status':'passed'})
    receipt=h['run']/'auth.json'
    ex.authorize(h['run'],receipt,funding_confirmed=True,rates_confirmed=True)
    backend=ex.LiveBackend(h['run'],receipt);backend._check()
    value=verified(read(receipt));value['stage']='remaining';write(receipt,seal(value))
    with pytest.raises(ValueError,match='mismatched'):
        backend._check()
    assert backend.client is None
    assert (h['run']/'calls.jsonl').read_bytes()==b''


def test_expired_receipt_rejected(harness,monkeypatch):
    h=harness;start(h,False)
    monkeypatch.setattr(ex,'_probe',lambda *a,**k:{'status':'passed'})
    receipt=h['run']/'auth.json';ex.authorize(h['run'],receipt,funding_confirmed=True,rates_confirmed=True)
    value=verified(read(receipt));value['issued']=0;value['expires']=1;write(receipt,seal(value))
    with pytest.raises(ValueError,match='Expired'):
        ex.LiveBackend(h['run'],receipt)._check()


def test_failed_evaluator_blocks_live_before_any_dispatch(harness):
    h=harness;start(h,False)
    class BadEvaluator(PublicEvaluator):
        def evaluate(self,*a):return dict(passed=None,status='infrastructure_error')
    class Real(NoCalls):
        simulated=False
        model=h['config'].model
    with pytest.raises(RuntimeError,match='probes failed'):
        ex.evaluate(h['run'],Real(),evaluator=BadEvaluator())
    assert (h['run']/'calls.jsonl').read_bytes()==b''


def test_cached_accounting_matches_full_journal_with_archived_failure(harness):
    h=harness;start(h)
    class Crash(ex.FixtureBackend):
        def generate(self,prompt):raise TimeoutError('synthetic')
    with pytest.raises(RuntimeError):ex.evaluate(h['run'],Crash())
    book=ex._load(h['run'])[-1];ex.recover(h['run'],list(book.calls))
    ex.evaluate(h['run'],ex.FixtureBackend())
    book=ex._load(h['run'])[-1]
    reference=Ledger(h['run'],book.binding,book.limits,book.pricing,book.output_cap,simulated=True)
    assert book.summary()==reference.summary()
    for name in BENCHMARKS:
        assert book.summary(benchmark=name)==reference.summary(benchmark=name)


def test_completed_real_replay_needs_no_receipt_or_client(harness):
    h=harness;start(h,False)
    class Real:
        simulated=False
        model=h['config'].model
        def generate(self,prompt):
            self.last_response=dict(usage=dict(input_tokens=10,output_tokens=2,total_tokens=12,cached_input_tokens=0),
                returned_model=self.model,finish_reason='stop',refusal=False)
            return Completion('#### 0',10,2,.1)
    ex.evaluate(h['run'],Real(),evaluator=PublicEvaluator())
    backend=ex.LiveBackend(h['run'],None)
    ex.evaluate(h['run'],backend)
    assert backend.client is None


def test_unfunded_launch_rejected_before_journal_admission(harness):
    h=harness;start(h,False)
    backend=ex.LiveBackend(h['run'],None)
    with pytest.raises(ValueError,match='separately funded'):
        ex.evaluate(h['run'],backend,evaluator=PublicEvaluator())
    assert (h['run']/'calls.jsonl').read_bytes()==b''
    assert backend.client is None


def test_wrong_provider_rejected_before_dispatch(harness):
    h=harness;start(h,False)
    class Wrong(NoCalls):
        simulated=False
        model='wrong-model'
    with pytest.raises(ValueError,match='provider model'):
        ex.evaluate(h['run'],Wrong())
    assert (h['run']/'calls.jsonl').read_bytes()==b''


def test_corrupt_score_binding_rejected(harness):
    h=harness;start(h);ex.evaluate(h['run'],ex.FixtureBackend())
    ex.score(h['run'],evaluator=PublicEvaluator())
    path=next(h['run'].glob('score_*.json'));value=verified(read(path))
    value['result_sha256']='another-result';write(path,seal(value))
    with pytest.raises(ValueError,match='mismatch'):
        ex.report(h['run'])


def test_scoring_infrastructure_failure_preserves_committed_generation(harness):
    h=harness;start(h);ex.evaluate(h['run'],ex.FixtureBackend())
    before=(h['run']/'calls.jsonl').read_bytes()
    class Broken(PublicEvaluator):
        def evaluate(self,*a):return dict(passed=None,status='infrastructure_error')
    with pytest.raises(RuntimeError,match='infrastructure'):
        ex.score(h['run'],evaluator=Broken())
    assert (h['run']/'calls.jsonl').read_bytes()==before
    assert (h['run']/'scoring_errors.jsonl').exists()
    ex.score(h['run'],evaluator=PublicEvaluator())
    assert ex.report(h['run'])['complete']


def test_sealed_missing_response_does_not_append_to_journal(harness):
    h=harness;start(h);ex.evaluate(h['run'],ex.FixtureBackend())
    run,plan,config,public,banks,book=ex._load(h['run'])
    # Model a caller attempting to validate a committed result against an
    # incomplete in-memory journal. NoCalls must reject before ledger admission.
    book.calls.clear()
    before=(h['run']/'calls.jsonl').read_bytes()
    with pytest.raises(ValueError,match='missing journal responses'):
        ex._validate_results(h['run'],run,plan,config,public,banks,book)
    assert (h['run']/'calls.jsonl').read_bytes()==before


@pytest.mark.parametrize('field,value',[('refusal',True),('finish_reason','length'),('finish_reason','content_filter')])
def test_refusal_and_truncation_remain_invalid_without_repairs(harness,field,value):
    h=harness;start(h)
    class Invalid(ex.FixtureBackend):
        last_response=dict(finish_reason='stop',refusal=False)
        def generate(self,prompt):
            response=super().generate(prompt)
            self.last_response=dict(finish_reason='stop',refusal=False)
            self.last_response[field]=value
            return response
    ex.evaluate(h['run'],Invalid());ex.score(h['run'],evaluator=PublicEvaluator())
    assert all(r['invalid']==1 for r in ex.report(h['run'])['benchmarks'].values())
    assert ex._load(h['run'])[-1].summary()['evaluation']['calls']==30
