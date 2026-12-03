"""Supplemental scope selection, retained exposure and provider-free replay."""
from copy import deepcopy
from pathlib import Path

import pytest

from experiments import dytopo_validation as validation
from src import single_agent_poc as poc
from src.methods.dytopo.execution import Caller
from src.paired_execution import publish, read_json
from test_dytopo_execution import Backend
from test_dytopo_protocol import Encoder


def items():
    return [dict(key=f'{name}/{i}', benchmark=name, question='Compute six.',
                 answer_format='code' if name=='humaneval' else 'numeric', option_labels='')
            for name in poc.NAMES for i in range(4)]


def test_selection_skips_all_attempted_items_without_reading_scores():
    rows=items()
    completed={f'{name}/0':object() for name in poc.NAMES}
    attempts={'reserved':dict(start=dict(slot='multi_arith/1/round/0/manager/Manager'))}
    chosen=validation.select(rows,completed,attempts,target=2)
    assert chosen==[f'{name}/{2 if name=="multi_arith" else 1}' for name in poc.NAMES]
    assert validation.select(rows,{k:False for k in completed},attempts,target=2)==chosen
    with pytest.raises(ValueError,match='Not enough'):
        validation.select(rows,completed,attempts,target=5)


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    prior=tmp_path/'prior'
    prior.mkdir()
    (prior/'calls.jsonl').write_text('immutable prior evidence\n')
    generation=poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')
    generation['minimum_request_interval_seconds']=0
    old=dict(plan_id='old',budget_nano_usd=poc.money('2.84'),config=dict(rounds=3,threshold=.3,max_in_degree=3,early_stop=True,encoder_path='unused'),
             generation=generation,encoder={},source_sha256='source',versions={},cohort_plan_id='cohort',max_context_tokens=120000,evaluator={})
    state=dict(known_cost_nano_usd=poc.money('.10'),reserved_exposure_nano_usd=poc.money('.01'),attempts={})
    completed={f'{name}/0':{'status':'valid'} for name in poc.NAMES}
    monkeypatch.setattr(validation,'prior_state',lambda _: (old,items(),state,completed))
    def prepare_plan(config,output,budget):
        p={**deepcopy(old),'plan_id':'new','budget_nano_usd':poc.money(budget)}
        publish(Path(output)/'manifest.json',p)
    monkeypatch.setattr(validation.plan,'prepare',prepare_plan)
    monkeypatch.setattr(validation.plan,'check',lambda path,**_: (read_json(Path(path)/'manifest.json'),items(),{}))
    monkeypatch.setattr(validation,'preflight',lambda _: None)
    monkeypatch.setattr(validation.study,'report',lambda root: Caller(root,read_json(Path(root)/'plan/manifest.json'),call_limit=75).ledger.inspect())
    output=tmp_path/'supplement'
    validation.prepare(prior,output,target=2)
    return output,prior,old,state


def test_prior_hold_is_preserved_and_changed_evidence_blocks(prepared):
    output,prior,old,state=prepared
    scope=validation.check(output)[2]
    assert scope['prior_held_exposure_nano_usd']==poc.money('.01')
    old['budget_nano_usd']=poc.money('.60')
    with pytest.raises(ValueError,match='budget'):
        validation.check(output)
    old['budget_nano_usd']=poc.money('2.84')
    (prior/'calls.jsonl').write_text('changed')
    with pytest.raises(ValueError,match='evidence'):
        validation.check(output)


def test_scoped_execution_and_completed_resume_never_regenerate(prepared):
    output,prior,_,_=prepared
    before=(prior/'calls.jsonl').read_bytes()
    backend=Backend()
    with pytest.raises(ValueError,match='funding'):
        validation.run(output,backend_factory=lambda **_:pytest.fail('unapproved provider'))
    result=validation.run(output,funding_confirmed=True,backend_factory=lambda **_:backend,encoder_factory=lambda *_:Encoder())
    assert result['physical_calls']==len(backend.calls)==75
    assert (prior/'calls.jsonl').read_bytes()==before
    def forbidden(*args,**kwargs):
        pytest.fail('Completed scope regenerated')
    replay=validation.run(output,funding_confirmed=True,backend_factory=forbidden,encoder_factory=forbidden)
    assert replay['physical_calls']==75
    plan=read_json(output/'plan/manifest.json')
    assert set(validation.study._artifacts(output/'run','results',plan))==set(read_json(output/'scope.json')['keys'])
