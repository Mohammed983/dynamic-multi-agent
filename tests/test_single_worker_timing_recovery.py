"""Offline recovery scope and explicit allowance enforcement."""
from decimal import Decimal
import json
from pathlib import Path

import pytest
from src.runtime_timing import serial_recovery as r


def test_recovery_scope_exactly_six_reused_seven_fresh():
    decision=json.loads((r.ROOT/'configs/single_worker_timing_recovery_20261214_v1.json').read_text())
    assert decision['reused_complete_methods']==list(r.REUSED)
    assert decision['fresh_method_trials']==list(r.ACTIVE)
    assert len(set(r.REUSED)|set(r.ACTIVE))==13
    assert not set(r.REUSED)&set(r.ACTIVE)
    assert r.ACTIVE[0]=='static_sparse'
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
    (source/'single_worker_timing_recovery_20261214_v1.json').write_text(json.dumps(decision))
    recovery=dict(plan_id='p',decision=decision,audit=dict(files={str(parent_file):digest(parent_file)},
        reused_methods=list(r.REUSED),fresh_trial_methods=list(r.ACTIVE)))
    recovery['recovery_id']=object_hash(recovery)
    r.serial.save(tmp_path/'recovery.json',recovery)
    monkeypatch.setattr(r.serial,'check',lambda output:dict(plan_id='p'))
    assert r.check(tmp_path)[1]['recovery_id']==recovery['recovery_id']
    parent_file.write_text('changed')
    with pytest.raises(ValueError,match='Parent evidence changed'):
        r.check(tmp_path)
