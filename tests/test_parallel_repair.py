"""No-provider storage, crash, actual-dispatch and large-history regressions."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import sqlite3
import threading
import time

import pytest

from src.parallel_eval.broker import Broker,METHODS,MODEL,dumps,request_hash
from src.method_protocol import MethodCompletion


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from experiments.parallel_sample_580_offline import disable_network
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    import socket
    def denied(*a,**k):raise AssertionError('Provider network forbidden')
    monkeypatch.setattr(socket.socket,'connect',denied);monkeypatch.setattr(socket,'getaddrinfo',denied)


def create(tmp_path):
    return Broker.create(tmp_path,{'plan_id':'fixture'},[dict(method=m,budget=10**12,cap=10**6) for m in METHODS])


def payload():return dict(messages=[dict(role='user',content='3+3')])


def response(**kw):
    return MethodCompletion(**(dict(text='6',usage=dict(input_tokens=3,output_tokens=1,total_tokens=4,cached_input_tokens=0),model=MODEL,request_id='fixture',finish_reason='stop',refusal=False,logprobs=None,latency=.01)|kw))


def test_read_paths_do_not_request_writer_lock(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000
    lease=b.try_admit('dytopo','a',payload(),1000);b.finish('dytopo','a',lease,response())
    db=sqlite3.connect(b.path);db.execute('BEGIN IMMEDIATE')
    start=time.perf_counter()
    assert Broker(tmp_path).pool()==[2500,1000000]
    assert b.cached('dytopo','a',payload()).text=='6'
    assert b.status()['dytopo']['committed']==0
    assert time.perf_counter()-start<.5
    db.rollback();db.close()


def test_connection_setup_busy_is_retried_and_included_in_timing(tmp_path):
    b=create(tmp_path);holder=sqlite3.connect(b.path,check_same_thread=False)
    holder.execute('PRAGMA locking_mode=EXCLUSIVE');holder.execute('BEGIN IMMEDIATE')
    release=threading.Timer(.08,lambda:(holder.rollback(),holder.close()));release.start()
    try:
        with b.tx('setup_retry_fixture') as db:assert db.execute('SELECT 1').fetchone()[0]==1
    finally:release.join()
    rows=[json.loads(line) for f in (tmp_path/'telemetry').glob('*.jsonl') for line in f.open()]
    timing=next(r for r in rows if r.get('sql_operation')=='setup_retry_fixture' and r['operation']=='db_transaction')
    assert timing['setup_busy_attempts']>0 and timing['setup_wait_seconds']>.01
    assert timing['lock_seconds']>.01
    assert not any(r['operation']=='db_error' for r in rows)


def test_grouped_rate_window_matches_call_level_accounting_at_boundaries(tmp_path):
    b=create(tmp_path);clock=[1000.];b.clock=lambda:clock[0];pending=[]
    for method in METHODS:
        for i in range(8):
            clock[0]+=2.;slot=method+'/'+str(i);lease=b.try_admit(method,slot,payload(),1000+i)
            assert lease
            if i%2:b.finish(method,slot,lease,response())
            else:pending.append((method,slot,lease))
    for now in (clock[0],clock[0]+59.99,clock[0]+60.,clock[0]+120.):
        with b.read() as db:
            active=b.active(db,now);stats=b.window_stats(db,now)
        for method in METHODS:
            rows=[r for r in active if r['method']==method]
            assert stats.get(method,{}).get('n',0)==len(rows)
            assert stats.get(method,{}).get('tokens',0)==sum(r['tokens'] for r in rows)
            releases=[r['started']+60 for r in rows if r['started']+60>now]
            assert stats.get(method,{}).get('next_release')==(min(releases) if releases else None)
    for method,slot,lease in pending:b.finish(method,slot,lease,response())
    b.verify();b.close()


def test_bulk_trace_is_outside_hot_rows_and_missing_blob_blocks_replay(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000
    lease=b.try_admit('dytopo','a',payload(),1000)
    value=response(logprobs=[{'fixture':'x'*1000000}]);b.finish('dytopo','a',lease,value);b.verify()
    with b.read() as db:
        row=db.execute('SELECT request,completion FROM calls').fetchone()
        assert len(row['completion'])<100 and row['completion'].startswith('@sha256:')
        plans=list(db.execute('EXPLAIN QUERY PLAN SELECT method,tokens,started FROM calls WHERE started>?',(0,)))
        assert any('INDEX' in r[3] for r in plans)
    assert b.cached('dytopo','a',payload())==value
    h=row['completion'][8:];(tmp_path/'evidence'/h[:2]/(h+'.json')).unlink()
    with pytest.raises(RuntimeError,match='Missing paid evidence'):b.cached('dytopo','a',payload())


def test_paid_response_inbox_survives_commit_failure_and_reconciles_once(tmp_path,monkeypatch):
    b=create(tmp_path);b.clock=lambda:1000;lease=b.try_admit('dytopo','a',payload(),1000)
    original=b.tx
    @contextmanager
    def broken(operation='write'):
        if operation=='finish':raise sqlite3.OperationalError('fixture busy')
        with original(operation) as db:yield db
    monkeypatch.setattr(b,'tx',broken)
    with pytest.raises(sqlite3.OperationalError):b.finish('dytopo','a',lease,response())
    assert list((tmp_path/'inbox').glob('*.json')) and b.status()['dytopo']['held']>0
    monkeypatch.setattr(b,'tx',original)
    b.reconcile_inbox();before=b.status();b.reconcile_inbox();assert b.status()==before
    with b.read() as db:
        events=[json.loads(r[0]) for r in db.execute('SELECT body FROM events')]
        assert sum(r['kind']=='response' for r in events)==1
    b.verify()


def test_actual_dispatch_refresh_and_ambiguous_cancellation_guard(tmp_path):
    b=create(tmp_path);clock=[1000.];b.clock=lambda:clock[0]
    lease=b.try_admit('dytopo','a',payload(),1000);clock[0]+=120
    assert b.dispatch('dytopo','a',lease)
    with b.read() as db:assert db.execute('SELECT started FROM calls').fetchone()[0]==1120
    with pytest.raises(RuntimeError,match='already recorded'):b.dispatch('dytopo','a',lease)
    with pytest.raises(RuntimeError,match='Cannot cancel'):b.cancel_admission('dytopo','a',lease)
    b.finish('dytopo','a',lease,response());clock[0]+=.2
    lease=b.try_admit('dytopo','b',payload(),1000);b.cancel_admission('dytopo','b',lease)
    assert b.status()['dytopo']['held']==0
    with b.read() as db:assert db.execute('SELECT dispatched FROM counts WHERE name="dytopo"').fetchone()[0]==1
    b.verify()


def test_scores_are_bound_and_idempotent(tmp_path):
    b=create(tmp_path);b.outcome('dytopo','a',dict(prediction='6'))
    b.score('dytopo','a',dict(correct=True));before=None
    with b.read() as db:before=db.execute('SELECT count(*) FROM events').fetchone()[0]
    b.score('dytopo','a',dict(correct=True))
    with b.read() as db:assert db.execute('SELECT count(*) FROM events').fetchone()[0]==before
    with b.tx() as db:db.execute('UPDATE outcomes SET score=?',(dumps(dict(correct=False)),))
    with pytest.raises(RuntimeError,match='Score/event'):b.verify()


def test_unknown_usage_and_incomplete_tool_fail_closed(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000;lease=b.try_admit('dytopo','a',payload(),1000)
    with pytest.raises(RuntimeError,match='violation'):b.finish('dytopo','a',lease,response(usage=None))
    assert b.status()['dytopo']['held']>0
    with pytest.raises(RuntimeError,match='halted'):b.try_admit('st_evo','b',payload(),1000)
    with pytest.raises(RuntimeError,match='Unresolved dispatch'):b.verify()


def test_telemetry_never_includes_request_content(tmp_path):
    b=create(tmp_path);b.clock=lambda:1000
    secret={'messages':[{'role':'user','content':'SECRET_FIXTURE_CONTENT'}]}
    lease=b.try_admit('dytopo','private_slot',secret,1000);b.finish('dytopo','private_slot',lease,response())
    logs=''.join(p.read_text() for p in (tmp_path/'telemetry').glob('*.jsonl'))
    assert 'SECRET_FIXTURE_CONTENT' not in logs and 'private_slot' not in logs
    assert 'lock_seconds' in logs and 'db_commit' in logs


def test_failed_local_tool_intent_is_never_executed_twice(tmp_path):
    b=create(tmp_path);calls=[]
    def tool():calls.append(1);raise RuntimeError('fixture interruption')
    with pytest.raises(RuntimeError):b.memo('g_designer','fixture/tool/1',{'fixture':True},tool)
    with pytest.raises(RuntimeError,match='unresolved'):b.memo('g_designer','fixture/tool/1',{'fixture':True},tool)
    assert calls==[1]
    with pytest.raises(RuntimeError,match='local/tool'):b.verify()


def test_backward_clock_blocks_before_new_reservation(tmp_path):
    b=create(tmp_path);clock=[1000.];b.clock=lambda:clock[0]
    lease=b.try_admit('dytopo','a',payload(),1000);b.finish('dytopo','a',lease,response())
    clock[0]-=1
    with pytest.raises(RuntimeError,match='backwards'):b.try_admit('st_evo','b',payload(),1000)
    assert b.status()['st_evo']['held']==0


def test_scoring_leases_are_exclusive_and_dead_owner_recovery_is_scoring_only(tmp_path,monkeypatch):
    from src.parallel_eval.scoring import recover_dead_scorers
    import os
    b=create(tmp_path);b.outcome('dytopo','a',dict(prediction='6'))
    lease=b.claim_score('dytopo','a');assert lease and b.claim_score('dytopo','a') is None
    with pytest.raises(RuntimeError,match='active'):recover_dead_scorers(b)
    def dead(*a):raise ProcessLookupError()
    monkeypatch.setattr(os,'kill',dead)
    assert recover_dead_scorers(b)==1
    assert b.status()['dytopo']['known']==b.status()['dytopo']['held']==0
    b.score('dytopo','a',dict(correct=True));assert b.claim_score('dytopo','a') is None
    b.verify()


def _crash_at(root,phase):
    import os
    from contextlib import contextmanager
    from experiments.parallel_sample_580_offline import disable_network
    disable_network();b=Broker(root,clock=lambda:1000.)
    lease=b.try_admit('dytopo','crash',payload(),1000)
    if phase=='admitted':os._exit(17)
    b.dispatch('dytopo','crash',lease)
    if phase=='dispatched':os._exit(17)
    if phase=='inbox':
        original=b.tx
        @contextmanager
        def interrupted(operation='write'):
            if operation=='finish':os._exit(17)
            with original(operation) as db:yield db
        b.tx=interrupted
    b.finish('dytopo','crash',lease,response())
    os._exit(17)


@pytest.mark.parametrize('phase',['admitted','dispatched','inbox','committed'])
def test_process_death_preserves_unknown_holds_and_response_recovery(tmp_path,phase):
    import multiprocessing
    b=create(tmp_path);ctx=multiprocessing.get_context('spawn')
    p=ctx.Process(target=_crash_at,args=(tmp_path,phase));p.start();p.join(20)
    assert p.exitcode==17
    if phase in ('admitted','dispatched'):
        with pytest.raises(RuntimeError,match='Unresolved dispatch'):b.verify()
        assert b.status()['dytopo']['held']>0
    else:
        if phase=='inbox':
            with pytest.raises(RuntimeError,match='Unresolved dispatch'):b.verify()
            b.reconcile_inbox()
        b.verify();assert b.cached('dytopo','crash',payload()).text=='6'
        assert b.status()['dytopo']['held']==0
    with b.read() as db:assert db.execute('SELECT dispatched FROM counts WHERE name="dytopo"').fetchone()[0]==1


def test_disk_full_on_accounting_preserves_a_paid_response_inbox(tmp_path,monkeypatch):
    import errno
    b=create(tmp_path);b.clock=lambda:1000.;lease=b.try_admit('dytopo','a',payload(),1000)
    original=b.tx
    @contextmanager
    def full(operation='write'):
        if operation=='finish':raise OSError(errno.ENOSPC,'fixture disk full')
        with original(operation) as db:yield db
    monkeypatch.setattr(b,'tx',full)
    with pytest.raises(OSError):b.finish('dytopo','a',lease,response())
    assert list((tmp_path/'inbox').glob('*.json')) and b.status()['dytopo']['held']>0
    monkeypatch.setattr(b,'tx',original);b.reconcile_inbox();b.verify()


def test_legacy_write_rejection_publishes_no_evidence(tmp_path):
    b=create(tmp_path);identity=dict(b.identity);identity.pop('controller_schema')
    with b.tx() as db:db.execute('UPDATE meta SET value=? WHERE key="identity"',(dumps(identity),))
    (tmp_path/'controller.identity.json').write_text(dumps(identity)+'\n')
    old=Broker(tmp_path,clock=lambda:1000.)
    before={str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*')}
    with pytest.raises(RuntimeError,match='read-only'):old.encode({'private':'fixture'})
    with pytest.raises(RuntimeError,match='read-only'):old.try_admit('dytopo','a',payload(),1000)
    with pytest.raises(RuntimeError,match='read-only'):old.finish('dytopo','a','fixture',response())
    after={str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*')}
    assert after==before
