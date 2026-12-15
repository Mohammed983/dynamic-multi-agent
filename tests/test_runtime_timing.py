"""Offline validation-role, duration, quota, uncertainty and authorization checks."""
from dataclasses import asdict
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from src.arithmetic_data import object_hash
from src.method_protocol import MethodRequest,MethodCompletion
from src.parallel_eval.broker import Broker,METHODS,MODEL,dumps
from src.parallel_eval.runner import Calls
from src.runtime_timing.estimate import simulate,estimate
from src.runtime_timing.membership import BENCHMARKS
from src.runtime_timing.traces import Recorder,current,recording,Proxy,TimedLock


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    def blocked(*a,**k):raise AssertionError('No provider access in timing tests')
    monkeypatch.setattr(socket.socket,'connect',blocked);monkeypatch.setattr(socket,'getaddrinfo',blocked)


def trajectory(seconds=1.,tokens=100,**kw):
    return dict(steps=[dict(kind='api',seconds=seconds,tokens=tokens)],scoring_seconds=0.,**kw)


def test_four_workers_preserve_overlap_and_minimum_gap():
    t=dict(steps=[dict(kind='local',seconds=1.),dict(kind='api',seconds=3.,tokens=1)],scoring_seconds=0.)
    r=simulate([t]*8)
    assert r['seconds']==pytest.approx(8.36)
    assert r['seconds']<sum(s['seconds'] for s in t['steps'])*8


def test_reserved_token_window_and_long_inflight_requests():
    assert simulate([trajectory(1,100000)]*4)['seconds']==pytest.approx(61.12)
    assert simulate([trajectory(90,100000)]*4)['seconds']==pytest.approx(180.12)


def test_quota_state_carries_across_benchmarks_and_scoring():
    first=simulate([trajectory(1,100000)]*2)
    second=simulate([trajectory(1,100000)]*2,state=first['state'])
    assert first['seconds']+second['seconds']==pytest.approx(61.12)
    assert first['seconds']+second['seconds']>2*first['seconds']


def test_shared_tool_serialization_scoring_and_local_compute():
    q=dict(steps=[dict(kind='tool',resource='tool',seconds=2.),dict(kind='local',seconds=1.)],scoring_seconds=.5)
    r=simulate([q]*4)
    assert r['generation_seconds']==pytest.approx(9.)
    assert r['scoring_seconds']==pytest.approx(2.)
    assert r['seconds']==pytest.approx(11.)


def test_scorer_startup_is_charged_once_per_block_not_per_resampled_question():
    q=dict(steps=[dict(kind='api',seconds=1.,tokens=10)],scoring_seconds=.5,scorer_setup_seconds=2.,needs_evaluator=True)
    result=simulate([q]*4)
    assert result['scoring_seconds']==4.
    assert result['scorer_setup_seconds']==2.
    assert result['seconds']==pytest.approx(5.36)
    invalid=dict(q,needs_evaluator=False)
    assert simulate([invalid]*4)['scorer_setup_seconds']==0.


def traces():
    rows=[]
    for b in BENCHMARKS:
        for h in range(4):
            rows.append(dict(method='fixture',key=f'{b}/warm{h}',benchmark=b,phase='warmup',stratum=h,stratum_weight=.25,
                complete=True,cached=False,invalid=False,session='one',**trajectory(1+h*.2)))
            for j in range(5):
                rows.append(dict(method='fixture',key=f'{b}/{h}/{j}',benchmark=b,phase='measured',stratum=h,stratum_weight=.25,
                    complete=True,cached=False,invalid=j==0,session='one',**trajectory(1+h*.2+j*.3)))
    return rows


def test_stratified_bootstrap_reproducible_and_counts_benchmarks_separately():
    rows=traces();r=estimate(rows,draws=24,startup={'fixture':2.})
    assert r==estimate(rows,draws=24,startup={'fixture':2.})
    assert r['target_counts']['humaneval']==80
    method=r['methods']['fixture'];assert len(method['benchmarks'])==6
    assert method['full_580_estimated_seconds']==pytest.approx(sum(b['estimated_seconds'] for b in method['benchmarks'].values())+2)
    lo,hi=method['conditional_mean_interval_95'];assert hi>lo>0
    assert method['benchmarks']['gsm8k']['observed_invalid']==4


def test_identical_methods_use_paired_bootstrap_draws():
    a=traces();b=[dict(r,method='same') for r in a];r=estimate(a+b,draws=8)
    assert r['methods']['fixture']==r['methods']['same']


def test_wave_sensitivity_carries_previous_benchmark_quota_and_cold_prefix():
    rows=traces()
    for row in rows:row['steps']=[dict(kind='api',seconds=1.,tokens=100000)]
    result=estimate(rows,draws=4)
    benchmarks=result['methods']['fixture']['benchmarks']
    assert benchmarks['aqua_rat']['estimated_seconds']>benchmarks['gsm8k']['estimated_seconds']
    for value in benchmarks.values():
        assert value['session_wave_sensitivity_interval_95']==pytest.approx([value['estimated_seconds']]*2)


@pytest.mark.parametrize('change',['missing','cached','censored','warmup'])
def test_missing_or_censored_evidence_never_becomes_zero_duration(change):
    rows=traces()
    if change=='missing':rows.pop()
    elif change=='warmup':rows[0]['complete']=False
    elif change=='cached':rows[-1]['cached']=True
    else:rows[-1]['complete']=False
    with pytest.raises(ValueError):estimate(rows,draws=4)


def test_infeasible_token_request_is_reported():
    with pytest.raises(ValueError,match='infeasible'):simulate([trajectory(tokens=200001)])


def test_maximum_call_scenario_preserves_linked_per_call_work_and_ceiling():
    from src.runtime_timing.estimate import maximum_call_scenario,lower_bound
    row=dict(maximum_calls=3,scoring_seconds=.5,steps=[dict(kind='local',seconds=.2),
        dict(kind='api',seconds=1.,tokens=100),dict(kind='local',seconds=.1)])
    future=maximum_call_scenario([row]*4)
    assert all(sum(s['kind']=='api' for s in r['steps'])==3 for r in future)
    assert simulate(future)['seconds']>=lower_bound(future)
    assert maximum_call_scenario([dict(row,maximum_calls=None)]) is None


def test_account_contention_infeasibility_is_a_scenario_not_missing_estimate():
    rows=traces()
    for row in rows:
        row['maximum_calls']=1
        row['steps'][0]['tokens']=120000
    result=estimate(rows,draws=2)
    benchmark=result['methods']['fixture']['benchmarks']['gsm8k']
    assert benchmark['estimated_seconds']>0
    assert benchmark['sensitivity_seconds']['unrelated_account_activity_leaves_half_capacity'] is None
    assert 'infeasible' in benchmark['scenario_infeasibility_or_missing']['unrelated_account_activity_leaves_half_capacity']


def test_measurement_environment_allowlists_settings_and_marks_unknown_activity(monkeypatch):
    from src.runtime_timing.environment import measurement_environment
    monkeypatch.setenv('OPENAI_API_KEY','must-never-be-serialized')
    result=measurement_environment(None,{'cache_state':'warm'})
    assert result['conditions']['cache_state']=='warm'
    assert result['conditions']['known_unrelated_account_activity']=='unknown'
    assert 'must-never-be-serialized' not in json.dumps(result)


def test_recorder_excludes_observed_quota_wait_from_service_steps():
    item=dict(key='gsm8k/fixture',benchmark='gsm8k',phase='measured',stratum=0,stratum_weight=.25)
    r=Recorder(item,'fixture','session');token=current.set(r)
    try:
        with recording('admission'):time.sleep(.002)
        with recording('api',tokens=10):time.sleep(.002)
    finally:current.reset(token)
    result=r.finish(complete=True)
    assert result['observed_waits'][0]['kind']=='admission'
    assert all(s['kind']!='admission' for s in result['steps'])
    assert any(s['kind']=='api' and s['tokens']==10 for s in result['steps'])
    assert result['finished_utc']>=result['started_utc']


def test_instrumentation_forwards_exact_encoder_and_tool_inputs():
    class Encoder:
        identity='pinned'
        def encode(self,value):return [len(value)]
    proxy=Proxy(Encoder(),'encoder')
    assert proxy.identity=='pinned' and proxy.encode('public')==[6]
    assert Proxy(lambda a,b:a+b,'tool')(2,3)==5


def test_shared_gdesigner_encoder_wait_is_observed_once_and_excluded_from_service():
    from types import SimpleNamespace
    from src.runtime_timing.traces import instrument
    requested=threading.Event();underlying=threading.Lock()
    class Lock:
        def acquire(self):requested.set();return underlying.acquire()
        def release(self):underlying.release()
    class Inner:
        def encode(self,text):time.sleep(.002);return text
    class Locked:
        def __init__(self):self.lock=Lock();self.encoder=Inner()
        def encode(self,text):
            with self.lock:return self.encoder.encode(text)
    encoder=Locked();adapter=SimpleNamespace(method='g_designer',assets={'a':(None,None,encoder),'b':(None,None,encoder)})
    instrument(adapter)
    assert isinstance(encoder.lock,TimedLock) and isinstance(encoder.encoder,Proxy)
    assert isinstance(encoder.encoder.value,Inner)
    result=[];underlying.acquire()
    def encode():
        recorder=Recorder(dict(key='fixture',benchmark='gsm8k'),'g_designer','fixture');token=current.set(recorder)
        try:assert encoder.encode('public')=='public'
        finally:current.reset(token)
        result.append(recorder.finish(complete=True))
    thread=threading.Thread(target=encode);thread.start()
    try:
        assert requested.wait(5);time.sleep(.02)
    finally:underlying.release();thread.join(5)
    assert not thread.is_alive()
    trace=result[0]
    assert sum(s['seconds'] for s in trace['exclusive_observed_waits'] if s['kind']=='lock_wait')>=.02
    assert sum(s['seconds'] for s in trace['steps'] if s['kind']=='encoder')<.02


def create_calls(tmp_path,*,purpose='validation_timing',expires=True):
    b=Broker.create(tmp_path,dict(plan_id='fixture',purpose='validation_timing'),[dict(method=m,cap=100,budget=10**9) for m in METHODS])
    r=dict(plan_id='fixture',output=str(tmp_path.resolve()),funding_confirmed=True,purpose=purpose,
        methods=['dytopo'],workers=4,new_replacement_allowance=0,model=MODEL,rpm=500,reserved_tpm=200000,budgets={'dytopo':10**9},call_caps={'dytopo':100},
        expires_at=(datetime.now(timezone.utc)+timedelta(hours=1 if expires else -1)).isoformat())
    receipt=tmp_path/'fixture_receipt.json';receipt.write_text(dumps(r))
    class Backend:
        def generate_request(self,req):return MethodCompletion('6',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'fixture','stop',False,None,.001)
        def close(self):pass
    row=dict(method='dytopo',native={},selected_keys=['gsm8k/fixture'],workers=4,purpose='validation_timing')
    return b,Calls(b,row,receipt,threading.Event(),factory=Backend)


@pytest.mark.parametrize('purpose,expires',[('final_accuracy_continuation',True),('validation_timing',False)])
def test_receipt_role_and_expiry_reject_before_reservation(tmp_path,purpose,expires):
    b,calls=create_calls(tmp_path,purpose=purpose,expires=expires)
    with pytest.raises(RuntimeError):calls('gsm8k/fixture/round/0/worker/Solver',MethodRequest((dict(role='user',content='3+3'),)))
    assert b.status()['dytopo']['held']==0
    with b.read() as db:assert db.execute('SELECT count(*) FROM calls').fetchone()[0]==0


def test_calls_capture_actual_api_and_storage_without_hidden_data(tmp_path):
    b,calls=create_calls(tmp_path);r=Recorder(dict(key='gsm8k/fixture',benchmark='gsm8k'),'dytopo','session');token=current.set(r)
    from src.runtime_timing.traces import instrument_broker
    instrument_broker(b)
    try:
        result=calls('gsm8k/fixture/round/0/worker/Solver',MethodRequest((dict(role='user',content='3+3'),)))
    finally:current.reset(token);calls.close()
    assert result.text=='6';trace=r.finish(complete=True)
    assert sum(s['kind']=='api' for s in trace['steps'])==1
    assert any(s['kind']=='storage' for s in trace['steps'])
    assert any(s['kind']=='db_read' for s in trace['steps'])
    assert b.status()['dytopo']['held']==0;b.verify()


def test_unfunded_timing_launch_creates_no_receipt_or_provider(tmp_path):
    from src.runtime_timing.runtime import launch
    with pytest.raises(ValueError,match='funding'):launch(tmp_path,tmp_path/'missing.json')
    assert not list(tmp_path.glob('*approval*')) and not (tmp_path/'controller.sqlite3').exists()


def test_offline_mode_rejects_provider_construction_before_reading_key(tmp_path,monkeypatch):
    b,calls=create_calls(tmp_path);calls.factory=None
    monkeypatch.setenv('DMA_OFFLINE_VERIFY','1')
    def forbidden(*a):raise AssertionError('Offline construction tried to read a key')
    monkeypatch.setattr('src.parallel_eval.launch_support.load_key',forbidden)
    with pytest.raises(RuntimeError,match='disabled'):calls.create()


def test_frozen_membership_exact_ids_roles_and_no_reference_fields():
    from src.runtime_timing.membership import load,DEFAULT
    if not DEFAULT.exists():pytest.skip('Local frozen timing membership not prepared')
    m=load();assert len(m['items'])==144
    assert all(r['split']=='validation' and 'reference' not in r and 'test' not in r for r in m['items'])
    for b in BENCHMARKS:
        rows=[r for r in m['items'] if r['benchmark']==b]
        assert sum(r['phase']=='warmup' for r in rows)==4
        assert sum(r['phase']=='measured' for r in rows)==20
    assert all(c['key_overlap']==c['question_group_overlap']==0 for c in m['role_audit']['checks'].values())


def test_public_coverage_discloses_subject_gaps_without_changing_sample(monkeypatch):
    from src.runtime_timing import coverage
    parent=[];development=[]
    for benchmark in BENCHMARKS:
        development.append(dict(key=benchmark+'/validation',benchmark=benchmark,question='public fixture',phase='measured',
            provenance={'subject':'one'},reference='must-not-appear-in-audit'))
        parent.extend(dict(key=benchmark+'/'+str(j),benchmark=benchmark,question='public target '*n,provenance={'subject':subject})
            for j,n,subject in ((0,1,'one'),(1,10,'two')))
    selected=dict(items=development,membership_id='fixture');before=json.dumps(selected,sort_keys=True)
    monkeypatch.setattr(coverage.final_test_sample,'select',lambda rows:rows)
    report=coverage.summarize(selected,parent,development)
    assert report['target_subjects_absent_from_measured_sample']==['two']
    assert report['mmlu_subjects']['fixed_test_target']['known_subjects']==2
    assert not report['membership_or_methods_changed'] and not report['reference_values_used']
    assert 'must-not-appear-in-audit' not in json.dumps(report)
    assert json.dumps(selected,sort_keys=True)==before


def test_complete_scripted_validation_lifecycle_and_scoring(tmp_path,monkeypatch):
    import itertools
    from src.runtime_timing import runtime
    rows=[]
    for b in BENCHMARKS:
        for phase,n in [('warmup',4),('measured',20)]:
            for j in range(n):rows.append(dict(key=f'{b}/{phase}/{j}',item_id=f'{phase}/{j}',benchmark=b,question='3+3',
                split='validation',answer_format='numeric',option_labels='ABCDE',phase=phase,order=j,stratum=j%4,stratum_weight=.25))
    native=dict(config=dict(rounds=1),evaluator={})
    row=dict(method='dytopo',native=native,native_path='fixture',asset_path='fixture',purpose='validation_timing',
        scoring_split='validation',selected_keys=[r['key'] for r in rows],workers=4)
    monkeypatch.setattr(runtime,'check',lambda *a:dict(methods=[row]))
    monkeypatch.setattr(runtime,'load_membership',lambda *a:dict(items=rows))
    monkeypatch.setattr(runtime,'load_frozen_cohort',lambda *a:({},rows,{r['key']:'6' for r in rows}))
    monkeypatch.setattr('src.code_evaluator.preflight',lambda *a:None)
    b=Broker.create(tmp_path,dict(plan_id='fixture',purpose='validation_timing'),[dict(method=m,cap=1000,budget=10**12) for m in METHODS])
    ticks=itertools.count(1000,61);b.clock=lambda:next(ticks)
    monkeypatch.setattr(runtime,'Broker',lambda *a:b)
    receipt=tmp_path/'offline_fixture_receipt.json';receipt.write_text(dumps(dict(plan_id='fixture',purpose='validation_timing',output=str(tmp_path.resolve()),
        funding_confirmed=True,methods=['dytopo'],workers=4,new_replacement_allowance=0,model=MODEL,rpm=500,reserved_tpm=200000,budgets={'dytopo':10**12},call_caps={'dytopo':1000},
        expires_at=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())))
    class Backend:
        def generate_request(self,req):return MethodCompletion('6',dict(input_tokens=1,output_tokens=1,total_tokens=2,cached_input_tokens=0),MODEL,'fixture','stop',False,None,.001)
        def close(self):pass
    class Adapter:
        def __init__(self,*a):pass
        def execute(self,item,calls):
            calls(item['key']+'/round/0/worker/Solver',MethodRequest((dict(role='user',content=item['question']),)))
            return dict(prediction='6',invalid=False,raw=dict(fixture=True))
    result=runtime.run_worker(tmp_path,'dytopo',receipt,adapter_factory=Adapter,
        call_factory=lambda *a:Calls(*a,factory=Backend))
    assert result['committed']==result['scored']==144
    assert len(list((tmp_path/'dytopo/traces').glob('*.json')))==144
    from src.runtime_timing import reporting
    packet=dict(plan_id='fixture',membership_id='fixture_membership',active_methods=['dytopo'],benchmark_order=list(BENCHMARKS))
    monkeypatch.setattr(reporting,'check',lambda *a:packet)
    monkeypatch.setattr(reporting,'load_membership',lambda *a:dict(items=rows))
    (tmp_path/'launch_fixture_timing.json').write_text(dumps(dict(interrupted=False,methods={'dytopo':0},started=time.time()-120,finished=time.time(),elapsed_seconds=120)))
    report=reporting.report(tmp_path,tmp_path/'fixture_runtime_estimates.json',draws=4)
    assert report['provider_calls_made']==0 and report['methods']['dytopo']['full_580_estimated_seconds']>0
    measured=json.loads((tmp_path/'validation_timing_report.json').read_text())
    assert sum(p['questions'] for b in measured['benchmarks']['dytopo'].values() for p in b.values())==144
    before=b.status()
    class Forbidden:
        def __init__(self,*a):raise AssertionError('Completed work constructed a provider')
    # Completed runtime adapters can still initialize for the worker's fixed
    # preflight, but every completed question is skipped with no provider call.
    runtime.run_worker(tmp_path,'dytopo',receipt,adapter_factory=Adapter,call_factory=Forbidden)
    assert b.status()==before


@pytest.mark.parametrize('state',['missing','interrupted','failed_scoring','incomplete_methods','resumed'])
def test_interrupted_or_resumed_trial_never_becomes_fresh_after_scoring_recovery(tmp_path,state):
    from src.runtime_timing.reporting import uninterrupted_launch
    packet=dict(active_methods=['dytopo','st_evo']);session=dict(interrupted=False,methods={'dytopo':0,'st_evo':0})
    if state=='interrupted':session['interrupted']=True
    elif state=='failed_scoring':session['methods']['st_evo']=1
    elif state=='incomplete_methods':session['methods'].pop('st_evo')
    if state!='missing':(tmp_path/'launch_first_timing.json').write_text(dumps(session))
    if state=='resumed':(tmp_path/'launch_second_timing.json').write_text(dumps(dict(interrupted=False,methods={})))
    with pytest.raises(ValueError,match='uninterrupted'):uninterrupted_launch(tmp_path,packet)


def test_verified_capsule_executes_its_code_and_rejects_tampering(tmp_path):
    import hashlib
    import shutil
    import subprocess
    import sys
    from src.arithmetic_data import ROOT
    capsule=tmp_path/'source';(capsule/'src').mkdir(parents=True);(capsule/'experiments').mkdir()
    for f in ['src/__init__.py','experiments/__init__.py']:(capsule/f).write_text('')
    (capsule/'src/arithmetic_data.py').write_text('from pathlib import Path\nROOT=Path("unused")\n')
    (capsule/'experiments/runtime_timing.py').write_text('from src.arithmetic_data import ROOT\nprint("verified_capsule", str(ROOT))\n')
    shutil.copyfile(ROOT/'experiments/frozen_launch.py',capsule/'experiments/frozen_launch.py')
    source={str(f.relative_to(capsule)):hashlib.sha256(f.read_bytes()).hexdigest() for f in capsule.rglob('*.py')}
    (tmp_path/'plan.json').write_text(dumps(dict(source=source,project_root='/fixture/project')))
    command=[sys.executable,str(capsule/'experiments/frozen_launch.py'),'--output',str(tmp_path),'--module','experiments.runtime_timing','--','run']
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode==0 and 'verified_capsule /fixture/project' in result.stdout
    (capsule/'experiments/runtime_timing.py').write_text('raise RuntimeError("tampered")')
    result=subprocess.run(command,capture_output=True,text=True)
    assert result.returncode!=0 and 'Capsule bytes changed' in result.stderr


def test_inherited_frozen_environment_cannot_skip_reexec_of_workspace_code(tmp_path,monkeypatch):
    from src.parallel_eval.launch_support import ensure_frozen
    import os
    (tmp_path/'source').mkdir()
    (tmp_path/'plan.json').write_text(dumps(dict(schema=2,source={})))
    monkeypatch.setenv('DMA_FROZEN_ROOT',str(tmp_path/'source'))
    invoked=[];monkeypatch.setattr(os,'execv',lambda executable,argv:invoked.append(argv))
    ensure_frozen(tmp_path,'experiments.runtime_timing',['worker'])
    assert len(invoked)==1 and str(tmp_path/'source/experiments/frozen_launch.py') in invoked[0]


def test_frozen_capsule_binds_native_data_before_pool_imports(tmp_path):
    import hashlib
    import shutil
    import subprocess
    import sys
    from src.arithmetic_data import ROOT
    project=tmp_path/'project';cohort=project/'results/gpt4o_mini_poc_v1/plan'
    cohort.mkdir(parents=True);(cohort/'manifest.json').write_text('original data')
    output=tmp_path/'packet';capsule=output/'source'
    for directory in ['src/methods/todycomm','experiments']:(capsule/directory).mkdir(parents=True)
    for name in ['src','src/methods','src/methods/todycomm','experiments']:
        (capsule/name/'__init__.py').write_text('')
    (capsule/'src/arithmetic_data.py').write_text('from pathlib import Path\nROOT=Path(__file__).resolve().parents[1]\n')
    (capsule/'src/methods/todycomm/plan.py').write_text(
        'from pathlib import Path\nROOT=Path(__file__).resolve().parents[3]\n'
        'DEFAULT_COHORT=ROOT/"results/gpt4o_mini_poc_v1/plan"\n')
    (capsule/'src/methods/todycomm/pools.py').write_text(
        'from .plan import ROOT,DEFAULT_COHORT\n'
        'def check():\n    return (DEFAULT_COHORT/"manifest.json").read_text()\n')
    (capsule/'experiments/runtime_timing_offline.py').write_text(
        'from src.methods.todycomm import pools\n'
        'print(pools.check(), pools.ROOT, __file__)\n')
    shutil.copyfile(ROOT/'experiments/frozen_launch.py',capsule/'experiments/frozen_launch.py')
    source={str(f.relative_to(capsule)):hashlib.sha256(f.read_bytes()).hexdigest() for f in capsule.rglob('*.py')}
    (output/'plan.json').write_text(dumps(dict(source=source,project_root=str(project))))
    result=subprocess.run([sys.executable,str(capsule/'experiments/frozen_launch.py'),'--output',str(output),
        '--module','experiments.runtime_timing_offline','--','check'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert 'original data '+str(project) in result.stdout
    assert str(capsule/'experiments/runtime_timing_offline.py') in result.stdout


def test_question_order_pairing_is_stable_when_files_finish_in_different_orders():
    a=traces();b=[dict(r,method='same') for r in reversed(a)]
    r=estimate(a+b,draws=8)
    assert r['methods']['fixture']==r['methods']['same']


def test_exclusive_spans_separate_database_wait_from_transaction_service(tmp_path):
    from src.runtime_timing.traces import instrument_broker
    b=Broker.create(tmp_path,dict(plan_id='fixture'),[dict(method=m,cap=10,budget=10**9) for m in METHODS])
    instrument_broker(b);r=Recorder(dict(key='gsm8k/fixture',benchmark='gsm8k'),'fixture','session');token=current.set(r)
    try:
        with recording('storage'):
            b.outcome('dytopo','gsm8k/fixture',dict(prediction='6'))
    finally:current.reset(token)
    value=r.finish(complete=True)
    assert any(s['kind']=='db' and s['resource']=='db' for s in value['steps'])
    assert any(s['kind']=='db_wait' for s in value['observed_waits'])
    assert sum(s['seconds'] for s in value['steps'])+sum(s['seconds'] for s in value['exclusive_observed_waits'])==pytest.approx(value['seconds'],abs=.001)


def test_stop_after_dispatch_barrier_never_invokes_provider(tmp_path,monkeypatch):
    b,calls=create_calls(tmp_path);original=b.dispatch;invoked=[]
    class Backend:
        def generate_request(self,*a):invoked.append(1);raise AssertionError('Provider must not run after stop')
        def close(self):pass
    calls.factory=Backend
    def dispatch(*args):
        result=original(*args)
        if result:calls.stopped.set()
        return result
    monkeypatch.setattr(b,'dispatch',dispatch)
    with pytest.raises(RuntimeError,match='stop requested'):
        calls('gsm8k/fixture/round/0/worker/Solver',MethodRequest((dict(role='user',content='3+3'),)))
    assert invoked==[] and b.status()['dytopo']['held']>0
    with pytest.raises(RuntimeError,match='Unresolved dispatch'):b.verify()


def test_global_unsafe_halt_rejects_before_client_or_admission(tmp_path):
    b,calls=create_calls(tmp_path);b.halt('st_evo','unsafe_fixture',global_stop=True)
    with pytest.raises(RuntimeError,match='halted'):
        calls('gsm8k/fixture/round/0/worker/Solver',MethodRequest((dict(role='user',content='3+3'),)))
    assert calls.client is None and b.status()['dytopo']['held']==0
