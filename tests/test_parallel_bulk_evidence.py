"""Large post-commit evidence under concurrent admission and numeric scoring."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import itertools
import json
import threading
import time

from src.parallel_eval.broker import Broker,METHODS,MODEL
from src.method_protocol import MethodCompletion,MethodRequest


def test_bulk_outcomes_and_memos_do_not_drop_concurrent_calls_or_scores(tmp_path,monkeypatch,record_property):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    def blocked(*a,**k):raise AssertionError('No provider access in bulk evidence fixture')
    monkeypatch.setattr(socket.socket,'connect',blocked);monkeypatch.setattr(socket,'getaddrinfo',blocked)
    broker=Broker.create(tmp_path,dict(plan_id='offline_bulk_fixture',fixture=True),
        [dict(method=m,cap=100,budget=10**12) for m in METHODS])
    ticks=itertools.count(1000.,61.);broker.clock=lambda:next(ticks)
    done=threading.Event();scoring_errors=[]
    request=asdict(MethodRequest((dict(role='user',content='Public fixture: 3+3'),)))
    response=MethodCompletion('6',dict(input_tokens=10,output_tokens=1,total_tokens=11,cached_input_tokens=0),
        MODEL,'fixture','stop',False,[dict(fixture_padding='x'*131072)],.001)
    def score():
        try:
            while True:
                with broker.read() as db:rows=list(db.execute('SELECT method,key,sha256 FROM outcomes WHERE score IS NULL'))
                for row in rows:broker.score(row['method'],row['key'],dict(correct=True,fixture=True,outcome_sha256=row['sha256']))
                if done.is_set() and not rows:break
                if not rows:time.sleep(.001)
        except BaseException as exc:scoring_errors.append(type(exc).__name__)
    scorer=threading.Thread(target=score);scorer.start()
    def generate(method):
        for i in range(4):
            key=f'fixture/{method}/{i}';lease=broker.try_admit(method,key,request,1000)
            assert lease and broker.dispatch(method,key,lease)
            broker.finish(method,key,lease,response)
            broker.memo(method,key+'/local',dict(fixture=True),lambda:dict(value=6,padding='x'*262144))
            broker.outcome(method,key,dict(prediction='6',invalid=False,fixture=True,padding='x'*2_000_000))
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(generate,METHODS[:4]))
    finally:done.set();scorer.join(15)
    assert not scorer.is_alive() and not scoring_errors
    status=broker.status()
    assert all(status[m]['committed']==status[m]['scored']==4 and status[m]['held']==0 for m in METHODS[:4])
    broker.verify()
    with broker.read() as db:
        assert db.execute('SELECT max(length(completion)) FROM calls').fetchone()[0]<100
        assert db.execute('SELECT min(length(value)) FROM outcomes').fetchone()[0]>2_000_000
    hold=[json.loads(line)['seconds'] for file in (tmp_path/'telemetry').glob('*.jsonl') for line in file.open()
          if json.loads(line)['operation']=='db_transaction']
    record_property('largest_fixture_outcome_bytes',2_000_000)
    record_property('largest_fixture_memo_bytes',262144)
    record_property('maximum_transaction_hold_seconds',max(hold))
    record_property('provider_calls_made',0)
