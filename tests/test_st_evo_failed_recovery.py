"""Unknown failed calls retain their charge and require exact explicit recovery."""
from dataclasses import asdict
import json
from pathlib import Path
import pytest
from src import single_agent_poc as poc
from src.arithmetic_data import digest,object_hash
from src.method_execution import Ledger
from src.method_protocol import MethodRequest,MethodCompletion
from src.methods.st_evo import planning,recovery,study


def cfg():
    c=planning.configuration({'config':poc.configuration(poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')},'75')
    return c|{'minimum_request_interval_seconds':0}


def request():return MethodRequest((dict(role='user',content='Public fixture question'),))


def failed(root,usage=None):
    ledger=Ledger(root,'old',cfg())
    ledger.append('reserved',slot='evaluation/gsm8k/q/final',attempt='lost',parent=None,request_sha256=object_hash(asdict(request())),request=asdict(request()),input_bound=2000,reservation=2000000)
    ledger.append('dispatched',slot='evaluation/gsm8k/q/final',attempt='lost',time=1.)
    ledger.append('failed',slot='evaluation/gsm8k/q/final',attempt='lost',usage=usage,category='provider_or_protocol_error')
    return ledger


def usage():return dict(input_tokens=10,output_tokens=5,cached_input_tokens=0,total_tokens=15)


def test_unknown_failed_disposition_preserves_prior_record_and_full_exposure(tmp_path):
    old=failed(tmp_path);before=old.path.read_bytes();failure_sha=old.events[-1]['sha256']
    with pytest.raises(ValueError,match='explicitly permitted'):old.abandon('lost',evidence_sha256='e'*64,authorization_sha256='a'*64,reason='operator approval')
    ledger=Ledger(tmp_path,'old',cfg(),allow_abandoned=True)
    ledger.abandon('lost',evidence_sha256='e'*64,authorization_sha256='a'*64,reason='operator approval')
    s=ledger.inspect()
    assert ledger.path.read_bytes().startswith(before) and ledger.events[-1]['prior_failure_sha256']==failure_sha
    assert s['physical_calls']==1 and s['unknown_usage_attempts']==1 and s['blocking_unknown_usage_attempts']==0
    assert s['reserved_exposure_nano_usd']==2000000 and s['known_cost_nano_usd']==0
    class Backend:
        calls=0
        def generate_request(self,r):
            self.calls+=1
            return MethodCompletion('answer',usage(),cfg()['model'],'fixture','stop',False,None,.1)
    backend=Backend()
    with pytest.raises(RuntimeError,match='explicit recovery'):ledger.call('evaluation/gsm8k/q/final',request(),backend)
    ledger.call('evaluation/gsm8k/q/final',request(),backend,restart=True)
    assert backend.calls==1 and ledger.inspect()['physical_calls']==2
    assert ledger.inspect()['reserved_exposure_nano_usd']==2000000
    assert ledger.events[-3]['parent']=='lost'


def test_known_failure_cannot_be_retired_to_erase_its_cost(tmp_path):
    failed(tmp_path,usage());ledger=Ledger(tmp_path,'old',cfg(),allow_abandoned=True)
    before=ledger.path.read_bytes();cost=ledger.inspect()['known_cost_nano_usd']
    with pytest.raises(ValueError,match='unknown-usage'):ledger.abandon('lost',evidence_sha256='e'*64,authorization_sha256='a'*64,reason='forged retirement')
    assert ledger.path.read_bytes()==before and ledger.inspect()['known_cost_nano_usd']==cost


def test_unknown_failure_binding_and_default_guard_reject_forgery(tmp_path):
    failed(tmp_path);ledger=Ledger(tmp_path,'old',cfg(),allow_abandoned=True)
    ledger.append('abandoned',slot='evaluation/gsm8k/q/final',attempt='lost',usage=None,evidence_sha256='e'*64,authorization_sha256='a'*64,reason='forged',prior_failure_sha256='f'*64)
    with pytest.raises(ValueError,match='failure binding'):ledger.inspect()


@pytest.mark.parametrize('lost',[False,True])
def test_migrate_evaluation_sibling_or_exact_failed_call_without_generation(tmp_path,monkeypatch,lost):
    oldrun=tmp_path/'oldrun';newrun=tmp_path/'newrun';oldpath=tmp_path/'oldplan';newpath=tmp_path/'newplan'
    items=[dict(key='gsm8k/q',benchmark='gsm8k')]
    old=dict(plan_id='old',phase='evaluation',config=cfg(),recovery_call_allowance=0,files={'embeddings.json':'same'})
    new=old|dict(plan_id='new',recovery_call_allowance=1)
    monkeypatch.setattr(recovery,'check',lambda p,**kw:((old if p==oldpath else new),items,{},{}))
    monkeypatch.setattr(recovery,'_stopped',lambda pid:None)
    if lost:ledger=failed(oldrun)
    else:
        ledger=Ledger(oldrun,'old',cfg())
        class Backend:
            def generate_request(self,r):return MethodCompletion('answer',usage(),cfg()['model'],'fixture','stop',False,None,.1)
        ledger.call('evaluation/gsm8k/q/final',request(),Backend())
    (oldrun/'benchmark_scope.json').write_text(json.dumps(dict(plan_id='old',benchmark='gsm8k',keys=['gsm8k/q'])))
    before=ledger.path.read_bytes();incident=tmp_path/'incident.json'
    evidence=dict(lost_process_pid=123,ambiguous_attempt='lost' if lost else None,ambiguous_slot='evaluation/gsm8k/q/final' if lost else None,ledger_chain_head=ledger.events[-1]['sha256'],preserved_files={'calls.jsonl':digest(ledger.path)})
    if lost:evidence['failed_event_sha256']=ledger.events[-1]['sha256']
    incident.write_text(json.dumps(evidence))
    recovery.stage(oldpath,oldrun,newpath,newrun,incident)
    migrated=Ledger(newrun,'new',cfg(),allow_abandoned=True)
    assert oldrun.joinpath('calls.jsonl').read_bytes()==before
    assert migrated.inspect()['physical_calls']==1
    assert migrated.inspect()['blocking_unknown_usage_attempts']==int(lost)
    assert json.loads((newrun/'benchmark_scope.json').read_text())==dict(plan_id='new',benchmark='gsm8k',keys=['gsm8k/q'])
    assert migrated.events[-1]['migration']['source_event_sha256']==ledger.events[-1]['sha256']
    if lost:
        monkeypatch.setattr(study,'_authorization',lambda *a:None)
        receipt=tmp_path/'recovery_approval.json';receipt.write_text('{}')
        recovery.abandon(newpath,newrun,incident,receipt,stage='smoke')
        result=Ledger(newrun,'new',cfg(),allow_abandoned=True).inspect()
        assert result['blocking_unknown_usage_attempts']==0 and result['unknown_usage_attempts']==1
        assert result['reserved_exposure_nano_usd']==2000000
        assert oldrun.joinpath('calls.jsonl').read_bytes()==before
    else:
        monkeypatch.setattr(study,'_authorization',lambda *a:None)
        receipt=tmp_path/'recovery_approval.json';receipt.write_text('{}')
        with pytest.raises(ValueError,match='binding'):recovery.abandon(newpath,newrun,incident,receipt,stage='smoke')
