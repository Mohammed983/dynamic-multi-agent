"""Offline recovery scope and explicit allowance enforcement."""
from decimal import Decimal
import json
from pathlib import Path

import pytest
from src.runtime_timing import serial_recovery_v2 as r


def test_recovery_scope_exactly_seven_reused_six_fresh():
    decision=json.loads((r.ROOT/'configs/single_worker_timing_recovery_20261214_v2.json').read_text())
    assert decision['reused_complete_methods']==list(r.REUSED)
    assert decision['fresh_method_trials']==list(r.ACTIVE)
    assert len(r.REUSED)==7 and len(r.ACTIVE)==6
    assert len(set(r.REUSED)|set(r.ACTIVE))==13
    assert not set(r.REUSED)&set(r.ACTIVE)
    assert r.ACTIVE[0]=='dytopo'
    assert decision['question_workers']==decision['active_methods_at_once']==1
    assert decision['new_unknown_request_replacement_allowance']==0


def test_cannot_launch_without_explicit_new_trial_allowance(tmp_path):
    for funding,restart,budget in [(False,True,Decimal(5)),(True,False,Decimal(5)),(True,True,None),
                                  (True,True,Decimal(0)),(True,True,Decimal('NaN'))]:
        with pytest.raises(ValueError):
            r.launch(tmp_path,funding=funding,restart=restart,budget=budget)
    assert not list(tmp_path.iterdir())


def test_check_binds_parent_evidence_before_any_launch(tmp_path,monkeypatch):
    parent_file=tmp_path/'parent.json';parent_file.write_text('original')
    from src.arithmetic_data import digest,object_hash
    decision={'fixture':True}
    source=tmp_path/'source/configs';source.mkdir(parents=True)
    (source/'single_worker_timing_recovery_20261214_v2.json').write_text(json.dumps(decision))
    recovery=dict(plan_id='p',decision=decision,audit=dict(files={str(parent_file):digest(parent_file)},
        reused_methods=list(r.REUSED),fresh_trial_methods=list(r.ACTIVE)))
    recovery['recovery_id']=object_hash(recovery)
    r.serial.save(tmp_path/'recovery.json',recovery)
    monkeypatch.setattr(r.serial,'check',lambda output:dict(plan_id='p'))
    assert r.check(tmp_path)[1]['recovery_id']==recovery['recovery_id']
    parent_file.write_text('changed')
    with pytest.raises(ValueError,match='Parent evidence changed'):
        r.check(tmp_path)


def test_combined_report_reuses_seven_roots_and_keeps_both_old_costs(tmp_path,monkeypatch):
    parent_report=tmp_path/'parent_report.json'
    roots={m:'/saved/'+m for m in r.REUSED}
    parent_report.write_text(json.dumps(dict(methods={m:dict(primary_eligible=True,groups={}) for m in r.REUSED})))
    recovery=dict(recovery_id='r',audit=dict(parent_report=str(parent_report),reused_evidence=roots,
        parent='/old_recovery',historical_known_nano_usd=1_028_206_050))
    monkeypatch.setattr(r,'check',lambda output:(dict(plan_id='p'),recovery))
    monkeypatch.setattr(r.serial,'summarize',lambda output:(None,dict(methods={m:dict(primary_eligible=False,groups={}) for m in r.ACTIVE})))
    path,result=r.report(tmp_path)
    assert path.exists()
    assert result['historical_known_cost_usd']==1.02820605
    assert result['cumulative_known_cost_usd']==1.02820605
    assert len(result['methods'])==13 and not result['complete']
    assert all(result['methods'][m]['evidence_root']==roots[m] for m in r.REUSED)
    assert result['retained_censored_trial']=='/old_recovery/dytopo'
