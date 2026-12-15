"""Real offline ledger recovery: server failure, whole-method reuse and freshness."""
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import shutil

import pytest

from src.arithmetic_data import ROOT,digest,object_hash
from src.method_protocol import MethodRequest,MethodCompletion
from src.parallel_eval.broker import Broker,METHODS,MODEL
from src.parallel_eval.preparation import write
from src.runtime_timing import recovery,plans,reporting


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    def blocked(*a,**k):raise AssertionError('Recovery attempted network')
    monkeypatch.setattr(socket.socket,'connect',blocked);monkeypatch.setattr(socket,'getaddrinfo',blocked)


def items():
    return [dict(key=f'{b}/{i}',benchmark=b,phase='warmup' if i<4 else 'measured',stratum=i%4,
        stratum_weight=.25,question='public 3+3',answer_format='numeric',option_labels='ABCDE',order=i)
        for b in ('gsm8k','aqua_rat','multi_arith','svamp','mmlu','humaneval') for i in range(24)]


def save_measurement(root,broker,method,rows,session):
    value=dict(prediction='6',invalid=False)
    for item in rows:
        broker.outcome(method,item['key'],value)
        broker.score(method,item['key'],dict(correct=True,outcome_sha256=object_hash(value)))
        trace=dict(method=method,key=item['key'],benchmark=item['benchmark'],phase=item['phase'],stratum=item['stratum'],
            stratum_weight=.25,sample_order=item['order'],session=session,complete=True,cached=False,invalid=False,
            outcome_sha256=object_hash(value),scoring_seconds=.01,started_utc=100.,finished_utc=101.,
            observed_waits=[],exclusive_observed_waits=[],maximum_calls=15,
            steps=[dict(kind='api',seconds=.1,tokens=100,usage=dict(input_tokens=1,output_tokens=1,cached_input_tokens=0))])
        path=root/method/'traces'/f'{object_hash(item["key"])}.json';path.parent.mkdir(parents=True,exist_ok=True);write(path,trace)
        broker.log('scoring',method=method,question_hash=object_hash(item['key']),seconds=.01,evaluator_setup_seconds=0.)
    write(root/method/f'startup_{session}.json',dict(method=method,session=session,startup_seconds=.1,environment={}))


@pytest.fixture
def failed_trial(tmp_path,monkeypatch):
    parent=tmp_path/'parent';parent.mkdir();rows=items();complete=['dytopo','st_evo','agentprune']
    packet=dict(schema=2,purpose='validation_timing',project_root=str(ROOT),output_root=str(parent),
        plan_id='fixture',membership_id='fixture_membership',membership_file='membership.json',
        assets={},active_methods=list(METHODS),benchmark_order=['gsm8k','aqua_rat','multi_arith','svamp','mmlu','humaneval'],
        repair_verification={'path':'fixture'},methods=[dict(method=m,cap=2160,native={},asset_path='fixture') for m in METHODS])
    source=parent/'source/src/runtime_timing';source.mkdir(parents=True)
    shutil.copyfile(ROOT/'src/runtime_timing/runtime.py',source/'runtime.py')
    packet['source']={'src/runtime_timing/runtime.py':digest(source/'runtime.py')}
    write(parent/'plan.json',packet);write(parent/'membership.json',dict(items=rows));write(parent/'public_coverage_audit.json',{})
    broker=Broker.create(parent,dict(plan_id='fixture',purpose='validation_timing'),
        [dict(method=m,cap=2160,budget=10**12) for m in METHODS],pool_rpm=500,pool_tpm=200000)
    for m in complete:save_measurement(parent,broker,m,rows,m+'_clean')
    payload=asdict(MethodRequest((dict(role='user',content='public request'),)))
    result=MethodCompletion('6',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'fixture','stop',False,None,.1)
    for i in range(4):
        broker.clock=lambda i=i:100000.+61*i
        lease=broker.try_admit('g_designer',f'public/{i}',payload,1000)
        assert broker.dispatch('g_designer',f'public/{i}',lease)
        if i<3:broker.finish('g_designer',f'public/{i}',lease,result)
        else:
            broker.log('call_error',method='g_designer',phase='provider',http_status=520,error_type='OpenAIError',lease=lease)
    broker.halt('g_designer','OpenAIError')
    (parent/'g_designer/traces').mkdir(parents=True)
    for i in range(4):write(parent/f'g_designer/traces/{i}.json',dict(complete=False,session='aborted',key=rows[i]['key']))
    write(parent/'g_designer/startup_aborted.json',dict(session='aborted'))
    write(parent/'launch_fixture_timing.json',dict(interrupted=False,methods={**dict.fromkeys(complete,0),'g_designer':1}))
    write(parent/'fixture_approval.json',dict(budgets=dict.fromkeys(METHODS,10**12),expires_at=(datetime.now(timezone.utc)+timedelta(hours=24)).isoformat(),measurement_conditions={}))
    monkeypatch.setattr(plans,'check',lambda root,**kw:json.loads((Path(root)/'plan.json').read_text()))
    monkeypatch.setattr(recovery,'load_membership',lambda _:dict(items=rows))
    monkeypatch.setattr(recovery,'validate_repair_proof',lambda _:None)
    return parent,broker,rows,complete


def prepared_recovery(tmp_path,failed_trial):
    parent,broker,rows,complete=failed_trial;review_dir=tmp_path/'review'
    review=recovery.audit(parent,review_dir)
    policy=dict(review_id=review['review_id'],parent_plan_id='fixture',restart_whole_methods=['g_designer'],request_retries=0,
        reuse_complete_methods=complete,new_trial_methods=['g_designer','dysco','todycomm'],additional_aborted_trial_call_allowance={'g_designer':4})
    path=tmp_path/'policy.json';write(path,policy)
    output=tmp_path/'recovered';packet=recovery.prepare(review_dir,path,output)
    return output,packet,review,review_dir


def test_recovery_keeps_complete_outcomes_and_unknown_charge_without_cached_new_trial(tmp_path,failed_trial):
    from experiments.timing_then_accuracy import state
    parent,old,rows,complete=failed_trial;head_before=recovery.head(parent)
    output,p,review,review_dir=prepared_recovery(tmp_path,failed_trial)
    broker=Broker(output);broker.verify();states=broker.status()
    assert all(states[m]['committed']==states[m]['scored']==144 for m in complete)
    assert all(states[m]['committed']==0 for m in ['g_designer','dysco','todycomm'])
    gd=states['g_designer'];original=old.status()['g_designer']
    assert gd['base_calls']==4 and gd['cap']==2164
    assert gd['held']==original['held']>0 and gd['known']==original['known']>0
    with broker.read() as db:assert db.execute('SELECT count(*) FROM calls WHERE method="g_designer"').fetchone()[0]==0
    assert not list((output/'g_designer/traces').glob('*'))
    assert len(list((parent/'g_designer/traces').glob('*')))==4
    assert recovery.head(parent)==head_before
    assert not list(output.glob('*_approval.json'))
    assert recovery.check_lineage(output,p)['review_id']==review['review_id']
    assert state(output,'timing',p['plan_id'])[0]=='ready'


def test_composed_report_requires_clean_new_trials_and_reports_censored_parent(tmp_path,failed_trial,monkeypatch):
    from experiments.timing_then_accuracy import state
    output,p,review,review_dir=prepared_recovery(tmp_path,failed_trial)
    broker=Broker(output);rows=failed_trial[2]
    for m in ['g_designer','dysco','todycomm']:save_measurement(output,broker,m,rows,m+'_fresh')
    write(output/'launch_new_timing.json',dict(interrupted=False,methods=dict.fromkeys(['g_designer','dysco','todycomm'],0)))
    monkeypatch.setattr(reporting,'check',lambda _:p)
    monkeypatch.setattr(reporting,'load_membership',lambda _:dict(items=rows))
    report=reporting.report(output,output/'estimates.json',draws=2)
    assert set(report['methods'])==set(METHODS)
    assert report['timing_recovery']['aborted_trial']=='g_designer'
    measured=json.loads((output/'validation_timing_report.json').read_text())
    assert measured['methods']['g_designer']['held']==review['status']['g_designer']['held']
    assert 'Cumulative' in measured['accounting_scope']
    assert sum(v['questions'] for benchmarks in measured['benchmarks'].values() for phases in benchmarks.values() for v in phases.values())==864
    assert state(output,'timing',p['plan_id'])[0]=='complete'
    session=json.loads((output/'launch_new_timing.json').read_text());session['methods']['g_designer']=1
    (output/'launch_new_timing.json').write_text(json.dumps(session))
    with pytest.raises(ValueError,match='uninterrupted'):reporting.uninterrupted_launch(output,p)


def test_changed_parent_or_inherited_trace_blocks_reuse(tmp_path,failed_trial):
    output,p,_,_=prepared_recovery(tmp_path,failed_trial)
    f=next((output/'dytopo/traces').glob('*.json'));f.write_text('{}')
    with pytest.raises(ValueError,match='Inherited'):recovery.check_lineage(output,p)


def test_recovery_rejects_widened_attempt_allowance(tmp_path,failed_trial):
    parent,_,_,complete=failed_trial;review_dir=tmp_path/'review';r=recovery.audit(parent,review_dir)
    policy=dict(review_id=r['review_id'],parent_plan_id='fixture',restart_whole_methods=['g_designer'],request_retries=0,
        reuse_complete_methods=complete,new_trial_methods=['g_designer','dysco','todycomm'],additional_aborted_trial_call_allowance={'g_designer':5})
    path=tmp_path/'policy.json';write(path,policy)
    with pytest.raises(ValueError,match='exactly'):recovery.prepare(review_dir,path,tmp_path/'bad')
