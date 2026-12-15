"""Exact unanswered-slot recovery, retained accounting and explicit launch gates."""
from dataclasses import asdict
import json
import threading

import pytest

from src.method_protocol import MethodRequest,MethodCompletion
from src.parallel_eval.broker import Broker,METHODS,MODEL,dumps,request_hash
from src.parallel_eval.failed_recovery import failure,import_reviewed,outcome_hashes
from src.parallel_eval.runner import Calls,authorize


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    def denied(*a,**k):raise AssertionError('Provider network forbidden')
    monkeypatch.setattr(socket.socket,'connect',denied)
    monkeypatch.setattr(socket,'getaddrinfo',denied)


@pytest.fixture
def recovery(tmp_path):
    rows=[dict(method=m,budget=10**9,cap=100) for m in METHODS]
    parent=Broker.create(tmp_path/'parent',dict(plan_id='paid',purpose='final_accuracy_continuation'),rows)
    request=asdict(MethodRequest((dict(role='user',content='public fixture'),)))
    parent.clock=lambda:1000.
    lease=parent.try_admit('dysco','humaneval/fixture/round/0/solve/0',request,1000)
    answer=MethodCompletion('fixture answer',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'saved','stop',False,None,.1)
    parent.finish('dysco','humaneval/fixture/round/0/solve/0',lease,answer)
    parent.clock=lambda:1061.
    slot='humaneval/fixture/round/1/verify/5'
    lease=parent.try_admit('dysco',slot,request,1000)
    parent.halt('dysco','OpenAIError')
    parent.outcome('dysco','gsm8k/complete',dict(prediction='2',invalid=False))
    parent.score('dysco','gsm8k/complete',dict(correct=True))
    review=dict(method='dysco',slot=slot,request_hash=request_hash('dysco',request),lease=lease,reservation_nano_usd=1000*150+2048*600)
    state=parent.status();rows=[]
    with parent.read() as db:
        for method in METHODS:
            n=db.execute('SELECT count(*) FROM calls WHERE method=? AND started IS NOT NULL',(method,)).fetchone()[0]
            rows.append(dict(method=method,**{k:state[method][k] for k in ('budget','cap','known','held')},base_calls=state[method]['base_calls']+n))
    target=Broker.create(tmp_path/'recovery',dict(plan_id='new',purpose='final_accuracy_continuation',replacement_slots=[failure(review)]),rows)
    import_reviewed(parent.root,target,review)
    return parent,target,review,request,answer


def test_import_preserves_responses_outcomes_scores_and_unknown_charge(recovery):
    parent,target,review,request,answer=recovery
    target.verify()
    old=parent.status()['dysco'];new=target.status()['dysco']
    assert new['known']==old['known'] and new['held']==old['held']==review['reservation_nano_usd']
    assert new['cap']==old['cap'] and new['budget']==old['budget']
    assert new['base_calls']==2 and new['committed']==new['scored']==1
    assert outcome_hashes(parent)==outcome_hashes(target)
    assert target.cached('dysco','humaneval/fixture/round/0/solve/0',request)==answer
    assert target.cached('dysco',review['slot'],request) is None
    assert parent.status()['dysco']['halt']=='OpenAIError'
    with parent.read() as db:assert db.execute('SELECT state FROM calls WHERE slot=?',(review['slot'],)).fetchone()[0]=='dispatched'


def test_exact_replacement_keeps_old_hold_and_counts_both_physical_attempts(recovery):
    parent,target,review,request,answer=recovery
    changed=asdict(MethodRequest((dict(role='user',content='different request'),)))
    with pytest.raises(ValueError,match='Replay request changed'):target.cached('dysco',review['slot'],changed)
    target.clock=lambda:2000.
    lease=target.try_admit('dysco',review['slot'],request,1000)
    assert target.status()['dysco']['held']==2*review['reservation_nano_usd']
    target.finish('dysco',review['slot'],lease,answer)
    target.verify()
    assert target.status()['dysco']['held']==review['reservation_nano_usd']
    with target.read() as db:assert target.status()['dysco']['base_calls']+db.execute('SELECT dispatched FROM counts WHERE name="dysco"').fetchone()[0]==3
    assert target.cached('dysco',review['slot'],request)==answer
    with pytest.raises(RuntimeError,match='Duplicate or unresolved'):target.try_admit('dysco',review['slot'],request,1000)


def receipt_for(target,review):
    state=target.status()['dysco']
    packet=dict(schema=2,purpose='final_accuracy_continuation',plan_id='new',active_methods=['dysco'],failures=[failure(review)],
        source={},methods=[dict(method='dysco',budget=state['budget'],cap=state['cap'])])
    return authorize(target.root,packet)


@pytest.mark.parametrize('defect',['allowance','slots','confirmation','budget','cap'])
def test_dispatch_rejects_receipt_scope_changes(recovery,defect):
    parent,target,review,request,answer=recovery
    path=receipt_for(target,review);receipt=json.loads(path.read_text())
    calls=Calls(target,dict(method='dysco'),path,threading.Event())
    calls.guard()
    if defect=='allowance':receipt['new_replacement_allowance']=0
    elif defect=='slots':receipt['exact_slots'][0]['request_hash']='changed'
    elif defect=='confirmation':receipt['exact_replacements_confirmed']=False
    elif defect=='budget':receipt['budgets']['dysco']+=1
    else:receipt['call_caps']['dysco']+=1
    path.write_text(dumps(receipt))
    with pytest.raises(RuntimeError,match='scope mismatch'):calls.guard()


def test_launch_requires_replacement_flag_before_key_loading(tmp_path,monkeypatch):
    from src.parallel_eval import runner
    packet=dict(schema=2,purpose='final_accuracy_continuation',failures=[dict(method='dysco')])
    monkeypatch.setattr(runner,'load',lambda *a:packet)
    with pytest.raises(ValueError,match='confirm-exact-failed-request-replacement'):
        runner.launch(tmp_path,funding=True,key_file=tmp_path/'nonexistent-secret')
    assert not list(tmp_path.glob('*_approval.json'))


def test_new_failure_remains_halted_without_automatic_replacement(recovery):
    parent,target,review,request,answer=recovery
    path=receipt_for(target,review)
    target.halt('dysco','OpenAIError')
    with pytest.raises(RuntimeError,match='admission is halted'):
        Calls(target,dict(method='dysco'),path,threading.Event()).guard()


def test_corrupt_response_is_never_imported(recovery):
    parent,target,review,request,answer=recovery
    with parent.read() as db:
        row=db.execute('SELECT completion FROM calls WHERE state="response"').fetchone()
        h=row['completion'].removeprefix('@sha256:')
    path=parent.root/'evidence'/h[:2]/(h+'.json')
    path.write_text('corrupt')
    rows=[dict(method=m,budget=10**9,cap=100) for m in METHODS]
    empty=Broker.create(parent.root.parent/'bad-import',dict(plan_id='bad'),rows)
    with pytest.raises(RuntimeError,match='Evidence corrupt'):import_reviewed(parent.root,empty,review)


@pytest.mark.parametrize('change',['parent','receipt','cap','review'])
def test_prepared_recovery_rejects_changed_parent_or_scope(recovery,monkeypatch,change):
    from src.arithmetic_data import digest
    from src.parallel_eval import failed_recovery as module
    from src.parallel_eval.recovery import head
    parent,target,review,request,answer=recovery
    monkeypatch.setattr(module,'ROOT',parent.root.parent)
    (parent.root/'plan.json').write_text('{}')
    review=dict(review,parent='parent')
    path=target.root/'recovery_review.json';path.write_text(dumps(review))
    rows=target.identity['initial_methods']
    packet=dict(active_methods=['dysco'],failures=[failure(review)],parent_continuation=dict(new_replacement_allowance=1),methods=rows,
        failure_recovery=dict(review_sha256=digest(path),event_head=head(parent.root),parent_plan_sha256=digest(parent.root/'plan.json'),
            parent_identity_sha256=digest(parent.root/'controller.identity.json'),parent_receipts={},parent_status=parent.status(),
            cumulative_calls={r['method']:r['base_calls'] for r in rows}))
    module.check_binding(target.root,packet)
    if change=='parent':parent.outcome('dysco','gsm8k/new',dict(prediction='3',invalid=False))
    elif change=='receipt':(parent.root/'new_approval.json').write_text('{}')
    elif change=='cap':packet['methods'][0]['cap']+=1
    else:path.write_text('{}')
    with pytest.raises(ValueError):module.check_binding(target.root,packet)
