"""Incremental accounting must equal the fully replayed shared journal."""
from copy import deepcopy
from dataclasses import asdict
import socket

import pytest

from src.method_execution import Ledger
from src.method_protocol import MethodCompletion
from src.openai_client import OpenAIError
from src.methods.todycomm.cached_ledger import CachedAccountingLedger
from src.methods.todycomm.contracts import request


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def reject(*a,**k):
        pytest.fail('Accounting regression attempted networking')
    monkeypatch.setattr(socket.socket,'connect',reject)
    monkeypatch.setattr(socket,'create_connection',reject)
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)


def config():
    return dict(model='gpt-4o-mini-2024-07-18',max_output_tokens=2048,
        minimum_request_interval_seconds=0,context_token_limit=128000,budget_nano_usd=100000000,
        pricing=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600))


def completion(usage='known',model='gpt-4o-mini-2024-07-18'):
    measured=(dict(input_tokens=20,output_tokens=3,total_tokens=23,cached_input_tokens=4)
              if usage=='known' else usage)
    return asdict(MethodCompletion('#### 6',measured,model,'fixture','stop',False,None,.01))


def test_cache_matches_full_replay_after_every_transition_and_restart(tmp_path):
    ledger=CachedAccountingLedger(tmp_path,'identity',config())
    def append(kind,**kw):
        ledger.append(kind,**kw)
        assert ledger.inspect()==Ledger.inspect(ledger)
        assert ledger.inspect()==Ledger(tmp_path,'identity',config()).inspect()
    def start(slot,attempt,parent=None,bound=100):
        append('reserved',slot=slot,attempt=attempt,parent=parent,reservation=500000,input_bound=bound)
        append('dispatched',slot=slot,attempt=attempt,time=1.)
    start('first','a')
    append('response',slot='first',attempt='a',completion=completion())
    start('retry','b')
    append('failed',slot='retry',attempt='b',usage=None,category='fixture_unknown')
    held=ledger.inspect()['reserved_exposure_nano_usd']
    start('retry','c',parent='b')
    append('response',slot='retry',attempt='c',completion=completion())
    assert ledger.inspect()['reserved_exposure_nano_usd']==held
    start('known_failure','d')
    append('failed',slot='known_failure',attempt='d',usage=completion()['usage'],category='fixture_known')
    start('unknown_response','e')
    append('response',slot='unknown_response',attempt='e',completion=completion(None))
    start('bound','f',bound=1)
    append('response',slot='bound',attempt='f',completion=completion(model='wrong-model'))
    state=ledger.inspect()
    assert state['unknown_usage_attempts']==2 and state['blocking_unknown_usage_attempts']==2
    assert state['bound_violations']==['bound'] and state['model_errors']==['bound']
    assert CachedAccountingLedger(tmp_path,'identity',config()).inspect()==state


def test_invalid_append_does_not_change_cache_or_durable_bytes(tmp_path):
    ledger=CachedAccountingLedger(tmp_path,'identity',config())
    before=deepcopy(ledger.inspect())
    with pytest.raises(ValueError,match='transition'):
        ledger.append('dispatched',slot='missing',attempt='missing',time=0.)
    assert not ledger.path.exists() and ledger.inspect()==before
    ledger.append('reserved',slot='a',attempt='a',parent=None,reservation=100,input_bound=100)
    raw=ledger.path.read_bytes(); before=deepcopy(ledger.inspect())
    with pytest.raises(ValueError,match='reservation'):
        ledger.append('reserved',slot='a',attempt='b',parent='a',reservation=100,input_bound=100)
    assert ledger.path.read_bytes()==raw and ledger.inspect()==before
    ledger.append('dispatched',slot='a',attempt='a',time=0.)
    raw=ledger.path.read_bytes(); before=deepcopy(ledger.inspect())
    with pytest.raises(ValueError):
        ledger.append('failed',slot='a',attempt='a',usage={'input_tokens':True})
    assert ledger.path.read_bytes()==raw and ledger.inspect()==before


def test_runtime_calls_do_not_rescan_historical_completions(tmp_path,monkeypatch):
    ledger=CachedAccountingLedger(tmp_path,'identity',config())
    class Backend:
        last_response=None
        calls=0
        def generate_request(self,req):
            self.calls+=1
            return MethodCompletion(**completion())
    backend=Backend()
    original=Ledger.inspect
    monkeypatch.setattr(Ledger,'inspect',lambda *_:pytest.fail('Cached request rescanned all prior completions'))
    for i in range(8):
        ledger.call(str(i),request('public'),backend)
    ledger.call('0',request('public'),backend)
    assert backend.calls==8
    assert ledger.inspect()['physical_calls']==8
    assert ledger.inspect()==original(ledger)


def test_restart_rechecks_chain_and_never_accepts_tampered_cache(tmp_path):
    ledger=CachedAccountingLedger(tmp_path,'identity',config())
    ledger.append('reserved',slot='a',attempt='a',parent=None,reservation=100,input_bound=100)
    ledger.path.write_text(ledger.path.read_text().replace('"reservation": 100','"reservation": 0'))
    with pytest.raises(ValueError,match='hash chain'):
        CachedAccountingLedger(tmp_path,'identity',config())


def test_safe_openai_failure_category_and_status_are_preserved(tmp_path):
    class Failed:
        last_response=None
        def generate_request(self,req):
            raise OpenAIError('connection_or_timeout')
    ledger=CachedAccountingLedger(tmp_path,'identity',config())
    with pytest.raises(RuntimeError,match='failed'):
        ledger.call('slot',request('public'),Failed())
    assert ledger.events[-1]['provider_error_category']=='connection_or_timeout'
    assert ledger.inspect()['unknown_usage_attempts']==1
    assert ledger.inspect()==Ledger.inspect(ledger)
