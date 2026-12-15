"""Method-boundary stop must not interrupt ongoing generation or expand funding."""
import json
import signal
from pathlib import Path
import pytest
from experiments import skip_dysco_timing as s


def test_waits_until_complete_before_signalling(tmp_path,monkeypatch):
    output=tmp_path/'study';control=tmp_path/'control';control.mkdir()
    lock=output/'supervisor/writer.lock';lock.parent.mkdir(parents=True);lock.write_text('123')
    marker=output/'g_designer/complete.json';marker.parent.mkdir()
    plan=dict(original_supervisor_pid=123);signals=[];sleeps=[]
    monkeypatch.setattr(s,'live',lambda pid:True)
    monkeypatch.setattr(s,'validate',lambda *args:output)
    def sleep(seconds):
        assert not signals
        sleeps.append(seconds);marker.write_text('{}')
    def send(pid,sig):
        assert marker.exists() and sleeps
        signals.append((pid,sig));lock.unlink()
    s.boundary(output,control,plan,sleep=sleep,signal_fn=send)
    assert signals==[(123,signal.SIGINT)]
    assert (control/'boundary_drained.json').exists()


def test_does_not_continue_after_prior_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'live',lambda pid:False)
    with pytest.raises(RuntimeError,match='stopped before'):
        s.boundary(tmp_path,tmp_path,dict(original_supervisor_pid=123),signal_fn=lambda *a:pytest.fail('must not signal'))


def test_refuses_if_dysco_already_started(tmp_path,monkeypatch):
    (tmp_path/'dysco').mkdir();(tmp_path/'dysco/started.json').write_text('{}')
    with pytest.raises(RuntimeError,match='DySCo started'):
        s.boundary(tmp_path,tmp_path,dict(original_supervisor_pid=123),signal_fn=lambda *a:pytest.fail('must not signal'))


def test_prepared_scope_reuses_exact_existing_funding(tmp_path,monkeypatch):
    output=tmp_path/'study';output.mkdir();control=output/'handoff'
    (output/'plan.json').write_text(json.dumps(dict(plan_id='fixture',source={})))
    receipt=dict(plan_id='fixture',workers=1,funding_confirmed=True,methods=['todycomm'],
        budgets=dict(todycomm=5_000_000_000),call_caps=dict(todycomm=3456))
    r=output/'funding_receipt.json';r.write_text(json.dumps(receipt));original=r.read_bytes()
    lock=output/'supervisor/writer.lock';lock.parent.mkdir();lock.write_text('123')
    monkeypatch.setattr(s,'live',lambda pid:True)
    p=s.prepare(output,control)
    assert p['new_call_allowance']==p['new_budget_allowance']==0
    assert p['question_workers']==1 and len(p['requested_methods'])==12
    assert 'dysco' not in p['requested_methods'] and p['excluded_methods']==['dysco']
    assert p['todycomm_budget_nano_usd']==5_000_000_000
    assert r.read_bytes()==original
