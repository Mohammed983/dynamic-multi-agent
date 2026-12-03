"""Frozen final-executor interrupted recovery with synthetic responses only."""
from pathlib import Path
import json
import pytest

from test_st_evo_final import fixture_final
from src.arithmetic_data import digest
from src.methods.st_evo import final,study,rate_gate


def quota(s,tmp_path):
    value=rate_gate.policy(tmp_path/'quota.json')
    value['minimum_gap']=0
    s.plan['execution_rate_policy']=value
    return Path(value['state_path'])


def test_interrupted_after_five_committed_responses_reuses_every_slot(fixture_final,tmp_path,monkeypatch):
    s=fixture_final;state_path=quota(s,tmp_path)
    receipt=tmp_path/'smoke_approval.json';final.authorize(s.path,receipt,funding_confirmed=True)
    original=study._Calls.call;responses=[0]
    def interrupt(self,*args,**kwargs):
        value=original(self,*args,**kwargs);responses[0]+=1
        if responses[0]==5:raise RuntimeError('synthetic interruption after durable response')
        return value
    monkeypatch.setattr(study._Calls,'call',interrupt)
    with pytest.raises(RuntimeError,match='after durable response'):
        final.run(s.path,s.root,authorization_file=receipt)
    prefix=(s.root/'calls.jsonl').read_bytes()
    assert len(s.seen)==5 and len(json.loads(state_path.read_text())['leases'])==5
    assert all(row['completed'] is not None for row in json.loads(state_path.read_text())['leases'])
    monkeypatch.setattr(study._Calls,'call',original)
    result=final.run(s.path,s.root,authorization_file=receipt)
    assert result['benchmarks']['humaneval']['correct']==1 and len(s.seen)==13
    assert (s.root/'calls.jsonl').read_bytes().startswith(prefix)
    leases=json.loads(state_path.read_text())['leases']
    assert len(leases)==13 and len({row['slot'] for row in leases})==13
    before={name:digest(s.root/name) for name in ('calls.jsonl','outcomes.jsonl','scores.jsonl')}
    rate_before=state_path.read_bytes()
    monkeypatch.setattr(study,'OpenAIMethodLLM',lambda **kw:pytest.fail('Completed resume constructed a client'))
    final.run(s.path,s.root)
    assert before=={name:digest(s.root/name) for name in before} and state_path.read_bytes()==rate_before


def test_crash_before_outcome_recovers_all_thirteen_without_client_or_quota(fixture_final,tmp_path,monkeypatch):
    s=fixture_final;state_path=quota(s,tmp_path)
    receipt=tmp_path/'smoke_approval.json';final.authorize(s.path,receipt,funding_confirmed=True)
    original=study._outcome
    def interrupt(*args,**kwargs):raise RuntimeError('synthetic interruption before outcome')
    monkeypatch.setattr(study,'_outcome',interrupt)
    with pytest.raises(RuntimeError,match='before outcome'):
        final.run(s.path,s.root,authorization_file=receipt)
    assert len(s.seen)==13 and not (s.root/'outcomes.jsonl').exists()
    calls_before=(s.root/'calls.jsonl').read_bytes();rate_before=state_path.read_bytes()
    monkeypatch.setattr(study,'_outcome',original)
    monkeypatch.setattr(study,'OpenAIMethodLLM',lambda **kw:pytest.fail('Fully committed replay constructed a client'))
    result=final.run(s.path,s.root,authorization_file=receipt)
    assert result['benchmarks']['humaneval']['correct']==1 and len(s.seen)==13
    assert (s.root/'calls.jsonl').read_bytes()==calls_before and state_path.read_bytes()==rate_before
