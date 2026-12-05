"""A fresh concurrent schedule preserves scientific, accounting and funding scope."""
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import socket

import pytest

from src.arithmetic_data import object_hash
from src.method_execution import Ledger
from src.method_protocol import MethodCompletion
from src.methods.todycomm import parallel_epoch as p
from src.methods.todycomm.contracts import request
from src.methods.todycomm.plan import digest
from src.methods.todycomm.schemas import fingerprint


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*a,**k):pytest.fail('Scheduling preparation attempted networking')
    monkeypatch.setattr(socket.socket,'connect',reject)
    monkeypatch.setattr(socket,'create_connection',reject)
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)


def setup(tmp_path,monkeypatch,*,new_failures=0):
    root=tmp_path/'run';source=tmp_path/'source';source.mkdir()
    (source/'science.py').write_text('frozen scientific source\n')
    cfg=dict(model='fixture',max_output_tokens=2048,minimum_request_interval_seconds=0,
        context_token_limit=128000,budget_nano_usd=100000000,
        pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))
    book=Ledger(root,'origin',cfg);req=request('public only')
    def failed(slot,attempt):
        book.append('reserved',slot=slot,attempt=attempt,parent=None,input_bound=2000,reservation=2000000,request_sha256=object_hash(asdict(req)))
        book.append('dispatched',slot=slot,attempt=attempt,time=1.)
        book.append('failed',slot=slot,attempt=attempt,usage=None,category='explicit synthetic unknown')
    failed('old','old')
    inherited=p.continuation._failures(book.inspect())
    book.append('reserved',slot='old',attempt='old_replacement',parent='old',input_bound=2000,reservation=2000000,request_sha256=object_hash(asdict(req)))
    book.append('dispatched',slot='old',attempt='old_replacement',time=2.)
    book.append('response',slot='old',attempt='old_replacement',completion=asdict(MethodCompletion('#### 6',dict(input_tokens=10,output_tokens=3,total_tokens=13,cached_input_tokens=0),'fixture','id','stop',False,None,.01)))
    for i in range(new_failures):failed('new/'+str(i),'new_'+str(i))
    origin=dict(plan_id='origin',kind='training',source_files={'science.py':digest(source/'science.py')},
        budget_nano_usd=cfg['budget_nano_usd'],max_calls=50,pools_path=str(tmp_path/'pools.json'),
        pools_sha256='pools',encoder_root=str(tmp_path/'encoder'),encoder_identity='encoder',evaluator={},pricing={})
    now=datetime.now(timezone.utc)
    receipt=dict(schema_version=3,plan_id='origin',run_root=str(root.resolve()),budget_nano_usd=cfg['budget_nano_usd'],max_calls=50,
        funding_confirmed=True,issued_at=(now-timedelta(minutes=1)).isoformat(),expires_at=(now+timedelta(days=1)).isoformat())
    receipt['sha256']=fingerprint(receipt)
    receipt_path=tmp_path/'original_receipt.json';receipt_path.write_text(json.dumps(receipt))
    entry=dict(plan_path=str(tmp_path/'previous_plan'),plan_id='previous',authorization_path='prior_receipt',authorization_sha256='prior_sha')
    old_read=p.continuation._read
    monkeypatch.setattr(p.continuation,'_read',lambda path:dict(failure=inherited[-1],failure_dispositions=inherited) if str(path)==entry['plan_path'] else old_read(path))
    monkeypatch.setattr(p.continuation,'_origin',lambda _: (origin,dict(config=cfg)))
    monkeypatch.setattr(p.continuation,'_registry',lambda _: [entry])
    monkeypatch.setattr(p.pools_v2,'check',lambda *a,**k:dict(sha256='pools'))
    monkeypatch.setattr(p,'preflight',lambda *_:None)
    monkeypatch.setattr(p.continuation,'preflight',lambda *_:None)
    monkeypatch.setattr(p,'verify_artifacts',lambda *_:'encoder')
    monkeypatch.setattr(p.continuation,'verify_artifacts',lambda *_:'encoder')
    monkeypatch.setattr(p.live,'_pricing',lambda *_:None)
    return root,source,receipt_path,receipt,book


def test_scheduling_only_handoff_has_no_new_retry_or_budget_allowance_and_preserves_bytes(tmp_path,monkeypatch):
    root,source,receipt_path,original,book=setup(tmp_path,monkeypatch)
    before=(root/'calls.jsonl').read_bytes()
    value=p.prepare(tmp_path/'plan',root,origin_source_root=source,origin_authorization=receipt_path)
    assert value['replacement_failures']==[] and value['retry_scope']=='none_scheduling_only'
    assert value['max_calls']==51 and value['budget_nano_usd']==original['budget_nano_usd']
    assert value['origin_root']==str(root.resolve()) and value['preserved_files']['calls.jsonl']==digest(root/'calls.jsonl')
    receipt=p.authorize(tmp_path/'plan',tmp_path/'receipt',expires_at=original['expires_at'],funding_confirmed=True)
    assert receipt['new_replacement_attempts']==[]
    p.validate_receipt(value,receipt)
    assert (root/'calls.jsonl').read_bytes()==before
    assert p.check(tmp_path/'plan')['execution_concurrency']['total_instance_reserved_tpm']==200000


def test_every_new_unknown_requires_exact_individual_review_and_full_charge_retention(tmp_path,monkeypatch):
    root,source,receipt_path,original,book=setup(tmp_path,monkeypatch,new_failures=2)
    with pytest.raises(ValueError,match='exactly equal'):
        p.prepare(tmp_path/'unnamed',root,origin_source_root=source,origin_authorization=receipt_path)
    value=p.prepare(tmp_path/'named',root,origin_source_root=source,origin_authorization=receipt_path,replace_attempts=['new_0','new_1'])
    assert value['max_calls']==53
    assert len(value['failure_dispositions'])==3
    assert sum(f['retained_reservation_nano_usd'] for f in value['failure_dispositions'])==6000000
    with pytest.raises(ValueError,match='exact new replacement'):
        p.authorize(tmp_path/'named',tmp_path/'bad_receipt',expires_at=original['expires_at'],funding_confirmed=True)
    receipt=p.authorize(tmp_path/'named',tmp_path/'receipt',expires_at=original['expires_at'],funding_confirmed=True,reviewed_attempts=['new_0','new_1'])
    assert receipt['new_replacement_attempts']==['new_0','new_1']
    changed=dict(receipt,new_replacement_attempts=['new_0']);changed['sha256']=fingerprint({k:v for k,v in changed.items() if k!='sha256'})
    with pytest.raises(ValueError,match='scope'):p.validate_receipt(value,changed)


def test_active_writer_or_changed_original_source_blocks_preparation_and_check(tmp_path,monkeypatch):
    root,source,receipt_path,original,book=setup(tmp_path,monkeypatch)
    (root/'writer.lock').touch()
    with pytest.raises(ValueError,match='stopped'):p.prepare(tmp_path/'plan',root,origin_source_root=source,origin_authorization=receipt_path)
    (root/'writer.lock').unlink()
    p.prepare(tmp_path/'plan',root,origin_source_root=source,origin_authorization=receipt_path)
    (source/'science.py').write_text('changed')
    with pytest.raises(ValueError,match='source capsule'):p.check(tmp_path/'plan')


def test_receipt_cannot_expand_worker_allocation_budget_or_original_expiry(tmp_path,monkeypatch):
    root,source,receipt_path,original,book=setup(tmp_path,monkeypatch)
    value=p.prepare(tmp_path/'plan',root,origin_source_root=source,origin_authorization=receipt_path)
    receipt=p.authorize(tmp_path/'plan',tmp_path/'receipt',expires_at=original['expires_at'],funding_confirmed=True)
    for key,new in [('budget_nano_usd',original['budget_nano_usd']+1),('max_calls',52),('execution_concurrency',dict(p.CONCURRENCY,workers=6))]:
        changed=dict(receipt,**{key:new});changed['sha256']=fingerprint({k:v for k,v in changed.items() if k!='sha256'})
        with pytest.raises(ValueError):p.validate_receipt(value,changed)
    with pytest.raises(ValueError,match='original funded receipt'):
        p.authorize(tmp_path/'plan',tmp_path/'extended',expires_at=(datetime.now(timezone.utc)+timedelta(days=2)).isoformat(),funding_confirmed=True)


def test_cli_routes_parallel_scope_without_constructing_a_provider(tmp_path,monkeypatch,capsys):
    from experiments.todycomm import main
    calls=[]
    def prepared(path,root,**kw):calls.append((path,root,kw));return {'fixture':'prepared'}
    monkeypatch.setattr(p,'prepare',prepared)
    monkeypatch.setattr(p.continuation,'summary',lambda v:v)
    main(['prepare-parallel-training','--run-root',str(tmp_path/'run'),
          '--origin-source-root',str(tmp_path/'source'),'--origin-authorization',str(tmp_path/'funding'),
          '--replace-attempt','named-fixture-attempt','--output',str(tmp_path/'plan')])
    assert calls[0][2]['replace_attempts']==['named-fixture-attempt']
    assert json.loads(capsys.readouterr().out)=={'fixture':'prepared'}


def test_machine_lock_requires_one_shared_allocation_for_three_workers(tmp_path,monkeypatch):
    (tmp_path/'configs/todycomm').mkdir(parents=True)
    value=dict(p.CONCURRENCY)
    path=tmp_path/'configs/todycomm/parallel_execution_v1.json';path.write_text(json.dumps(value))
    monkeypatch.setattr(p,'ROOT',tmp_path)
    assert p.configuration()['total_instance_reserved_tpm']==200000
    value['total_instance_reserved_tpm']=600000;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='scheduling lock'):p.configuration()
