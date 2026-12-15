"""Offline terminal handoff and phase gates; no native providers or paid calls."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time

import pytest

from experiments import timing_then_accuracy as q


STUB = r'''
import argparse,json,os,sqlite3,socket
from pathlib import Path
def denied(*a,**k):raise AssertionError('offline fixture attempted network')
socket.socket.connect=denied;socket.getaddrinfo=denied
assert not os.environ.get('OPENAI_API_KEY'), 'key must not be inherited by orchestration'
p=argparse.ArgumentParser();p.add_argument('--output');p.add_argument('--module');a,rest=p.parse_known_args()
root=Path(a.output);command=rest[1] if rest[:1]==['--'] else rest[0]
with (root/'fixture_commands.jsonl').open('a') as f:f.write(json.dumps({'module':a.module,'command':command})+'\n')
if (root/'fixture_fail').exists():raise SystemExit(7)
if command=='run':
 plan=json.loads((root/'plan.json').read_text());target=144 if plan['purpose']=='validation_timing' else 580
 db=sqlite3.connect(root/'controller.sqlite3')
 if target==144:
  db.executescript('CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE methods(name TEXT PRIMARY KEY,base_calls INTEGER,known INTEGER,held INTEGER,halt TEXT); CREATE TABLE counts(name TEXT PRIMARY KEY,committed INTEGER,scored INTEGER,dispatched INTEGER); CREATE TABLE calls(state TEXT);')
  identity={'plan_id':plan['plan_id'],'purpose':plan['purpose']}
  db.execute('INSERT INTO meta VALUES(?,?)',('identity',json.dumps(identity)));db.execute('INSERT INTO meta VALUES(?,?)',('global_halt','null'))
  for m in plan['active_methods']:
   db.execute('INSERT INTO methods VALUES(?,?,?,?,?)',(m,0,0,0,None));db.execute('INSERT INTO counts VALUES(?,?,?,?)',(m,0,0,0))
 else:identity=json.loads(db.execute('SELECT value FROM meta WHERE key="identity"').fetchone()[0])
 changed=[r[0] for r in db.execute('SELECT name FROM counts WHERE committed<?',(target,))]
 db.execute('UPDATE counts SET committed=?,scored=? WHERE committed<?',(target,target,target));db.commit();db.close()
 (root/'controller.identity.json').write_text(json.dumps(identity))
 (root/'fixture_generated_methods.json').write_text(json.dumps(changed))
 launch={'interrupted':False,'methods':{m:0 for m in plan['active_methods']}} if target==144 else {'interrupted':False,'method_windows':{m:{'exit_code':0} for m in changed}}
 (root/'launch_fixture_timing.json').write_text(json.dumps(launch))
else:
 out=Path(rest[rest.index('--report')+1]);out.write_text(json.dumps({'complete':True,'fixture':True,'provider_calls_made':0}))
 if command=='estimate':out.with_name('validation_timing_report.json').write_text(json.dumps({'fixture':True,'provider_calls_made':0}))
print('fixture stage finished; provider_calls_made=0')
'''


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    def denied(*a, **k):
        raise AssertionError('No network allowed')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    monkeypatch.setattr(socket, 'getaddrinfo', denied)


def database(root, packet, *, complete=False):
    db = sqlite3.connect(root/'controller.sqlite3')
    db.executescript('''CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE methods(name TEXT PRIMARY KEY,base_calls INTEGER,known INTEGER,held INTEGER,halt TEXT);
        CREATE TABLE counts(name TEXT PRIMARY KEY,committed INTEGER,scored INTEGER,dispatched INTEGER);
        CREATE TABLE calls(state TEXT);''')
    ident = dict(plan_id=packet['plan_id'],purpose=packet['purpose'])
    db.execute('INSERT INTO meta VALUES(?,?)', ('identity', json.dumps(ident)))
    db.execute('INSERT INTO meta VALUES(?,?)', ('global_halt','null'))
    initial = dict(dytopo=168,st_evo=580,agentprune=580,g_designer=123,dysco=30,todycomm=440)
    timing = packet['purpose']=='validation_timing'; target = 144 if timing else 580
    for m in q.METHODS:
        n = target if complete else 0 if timing else initial[m]
        db.execute('INSERT INTO methods VALUES(?,?,?,?,?)', (m,0,100,10 if not timing else 0,None))
        db.execute('INSERT INTO counts VALUES(?,?,?,?)', (m,n,n,0))
    db.commit();db.close();(root/'controller.identity.json').write_text(json.dumps(ident))


@pytest.fixture
def prepared(tmp_path):
    project = tmp_path/'project'; project.mkdir()
    for name in q.SOURCES:
        target = project/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(q.ROOT/name,target)
    packets = {}
    for kind, purpose in [('timing','validation_timing'), ('accuracy','final_accuracy_continuation')]:
        root = project/kind; (root/'source/experiments').mkdir(parents=True)
        stub = root/'source/experiments/frozen_launch.py';stub.write_text(STUB)
        active = list(q.METHODS) if kind=='timing' else ['dytopo','g_designer','dysco','todycomm']
        p = dict(schema=2,purpose=purpose,project_root=str(project),output_root=str(root),workers_per_method=4,
            source={'experiments/frozen_launch.py':q.digest(stub)},active_methods=active,
            methods=[dict(method=m,cap=100000,budget=10**12) for m in q.METHODS])
        p['plan_id']=q.identity(p);q.write(root/'plan.json',p);q.write(root/'prepared.json',dict(plan_id=p['plan_id']))
        packets[kind]=(root,p)
    tr,tp=packets['timing'];ar,ap=packets['accuracy'];database(ar,ap)
    decision=project/'decision.json';q.write(decision,dict(plan_id=tp['plan_id'],purpose='validation_timing',
        expires_at=(datetime.now(timezone.utc)+timedelta(hours=24)).isoformat()))
    output=project/'pipeline';packet=q.prepare(output,tr,ar,decision,project/'.env')
    return output,packet,packets


def timing_complete(root,p):
    database(root,p,complete=True)
    q.write(root/'launch_fixture_timing.json',dict(interrupted=False,methods=dict.fromkeys(q.METHODS,0)))


def test_unfunded_pipeline_never_executes_or_writes_run_events(prepared,monkeypatch):
    output,_,_=prepared
    monkeypatch.setattr(q.subprocess,'Popen',lambda *a,**k:pytest.fail('Unfunded child launched'))
    with pytest.raises(ValueError,match='funding-confirmed'):
        q.run(output,funding=False)
    assert not (output/'events.jsonl').exists()


def test_full_scripted_chain_and_repeat_preserve_completed_methods_and_keys(prepared,monkeypatch):
    output,packet,packets=prepared
    monkeypatch.setenv('OPENAI_API_KEY','sk-never-log-this-secret')
    original_sleep=time.sleep;monkeypatch.setattr(q.time,'sleep',lambda _:original_sleep(.005))
    assert q.run(output,funding=True,poll_seconds=1)==0
    assert q.read(output/'status.json')['event']=='complete'
    assert q.read(output/'parallel_accuracy_completion.json')['complete']
    ar,_=packets['accuracy'];assert set(q.read(ar/'fixture_generated_methods.json'))=={'dytopo','g_designer','dysco','todycomm'}
    tr,_=packets['timing'];before={r:(r/'fixture_commands.jsonl').read_bytes() for r in [tr,ar]}
    assert q.run(output,funding=True,poll_seconds=1)==0
    assert all((r/'fixture_commands.jsonl').read_bytes()==v for r,v in before.items())
    assert 'sk-never-log-this-secret' not in ''.join(f.read_text() for f in output.glob('*.log'))


def test_attaches_running_timing_without_launching_or_signaling_it(prepared,monkeypatch):
    output,packet,_=prepared;p=q.Pipeline(output,packet,poll_seconds=1)
    snapshots=iter([('running',dict(methods=[])),('complete',dict(methods=[]))])
    monkeypatch.setattr(q,'state',lambda *a:next(snapshots));monkeypatch.setattr(q.time,'sleep',lambda _:None)
    monkeypatch.setattr(p,'execute',lambda *a,**k:pytest.fail('Live timing relaunched'))
    p.generation('timing')


@pytest.mark.parametrize('problem',['halt','interrupted','nonzero','partial','missing_scores','held','stale_lock'])
def test_timing_failures_block_accuracy_and_replacements(prepared,problem,monkeypatch):
    output,packet,packets=prepared;root,p=packets['timing'];timing_complete(root,p)
    launch=q.read(root/'launch_fixture_timing.json')
    if problem=='interrupted':launch['interrupted']=True
    if problem=='nonzero':launch['methods']['dytopo']=1
    q.write(root/'launch_fixture_timing.json',launch,replace=True)
    db=sqlite3.connect(root/'controller.sqlite3')
    if problem=='halt':db.execute('UPDATE methods SET halt="fixture_failure" WHERE name="dytopo"')
    if problem=='held':db.execute('UPDATE methods SET held=100 WHERE name="dytopo"')
    if problem=='missing_scores':db.execute('UPDATE counts SET scored=143 WHERE name="dytopo"')
    if problem=='partial':
        (root/'launch_fixture_timing.json').unlink();db.execute('UPDATE counts SET dispatched=1 WHERE name="dytopo"')
    db.commit();db.close()
    if problem=='stale_lock':
        (root/'supervisor').mkdir();(root/'supervisor/writer.lock').write_text('999999999')
    pipeline=q.Pipeline(output,packet);monkeypatch.setattr(pipeline,'execute',lambda *a,**k:pytest.fail('Failed timing started downstream work'))
    with pytest.raises(RuntimeError,match='review'):
        pipeline.run()


def test_estimator_failure_never_starts_accuracy(prepared,monkeypatch):
    output,packet,packets=prepared;root,p=packets['timing'];timing_complete(root,p)
    (root/'fixture_fail').write_text('stop estimator')
    original_sleep=time.sleep;monkeypatch.setattr(q.time,'sleep',lambda _:original_sleep(.005))
    with pytest.raises(RuntimeError,match='no automatic retry'):
        q.run(output,funding=True,poll_seconds=1)
    assert not (packets['accuracy'][0]/'fixture_commands.jsonl').exists()
    assert q.read(output/'status.json')['event']=='stopped'


def test_partial_report_is_preserved_and_not_overwritten(prepared):
    output,packet,packets=prepared;root,p=packets['timing'];timing_complete(root,p)
    report=output/'standalone_runtime_estimates.json';report.write_text('partial evidence')
    with pytest.raises(RuntimeError,match='preserve'):
        q.Pipeline(output,packet).run()
    assert report.read_text()=='partial evidence'


def test_source_and_root_tampering_and_duplicate_coordinator_rejected(prepared):
    output,packet,_=prepared
    with q.exclusive(output):
        with pytest.raises(FileExistsError):
            with q.exclusive(output):pass
    clone=output.parent/'copy';shutil.copytree(output,clone)
    with pytest.raises(ValueError,match='identity'):
        q.load(clone)
    script=output/'source/experiments/timing_then_accuracy.py';script.chmod(0o644);script.write_text('tampered')
    with pytest.raises(ValueError,match='source capsule'):
        q.load(output)


def test_interrupt_only_signals_owned_child_once(prepared,monkeypatch):
    output,packet,_=prepared;p=q.Pipeline(output,packet);signals=[]
    p.interrupt();assert p.stopped and not signals
    class Child:
        pid=42
        def poll(self):return None
        def send_signal(self,s):signals.append(s)
    p.child=Child();p.interrupt();p.interrupt()
    assert signals==[q.signal.SIGINT]


def test_unpublished_initial_controller_is_not_read_as_corrupt(prepared):
    _,_,packets=prepared;root,_=packets['timing']
    (root/'controller.sqlite3').touch();(root/'supervisor').mkdir();(root/'supervisor/writer.lock').write_text('')
    s=q.snapshot(root)
    assert s['initializing'] and not s['exists'] and s['supervisor_lock']


def test_failure_summary_shows_http_status_and_omits_raw_provider_payload(prepared):
    _,_,packets=prepared;root,_=packets['accuracy'];folder=root/'telemetry';folder.mkdir()
    (folder/'fixture.jsonl').write_text(json.dumps(dict(operation='call_error',phase='provider',method='g_designer',
        http_status=520,utc=10,raw_payload='sk-must-never-appear'))+'\n')
    detail=q.failure_detail(root,dict(methods=[dict(name='g_designer',halt='OpenAIError')]))
    assert 'HTTP 520' in detail and 'g_designer/run.log' in detail
    assert 'sk-must-never-appear' not in detail
