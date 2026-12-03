from dataclasses import replace
import pytest
from src.methods.agentprune.config import Config
from src.methods.agentprune.final_pacing import FinalRateGate, initialize


@pytest.fixture
def gate(tmp_path):
    config=Config(scheduling_profile='seven_instance_reserved_v1',minimum_interval_seconds=30.,
                  requests_per_minute=2,reserved_tokens_per_minute=10000)
    # A two-RPM profile requires >=30s between starts.
    config=replace(config,minimum_interval_seconds=30.)
    initialize(tmp_path,'synthetic-run',config)
    now=[100.]
    def sleep(seconds):now[0]+=seconds
    return tmp_path,config,now,FinalRateGate(tmp_path,'synthetic-run',config,clock=lambda:now[0],sleep=sleep)


def test_pacing_reload_keeps_request_and_token_reservations(gate):
    root,cfg,now,limiter=gate
    limiter.admit('x',lambda:None)
    limiter.admit('x',lambda:None)
    assert now[0]>=130
    replay=FinalRateGate(root,'synthetic-run',cfg,clock=lambda:now[0],sleep=lambda seconds:now.__setitem__(0,now[0]+seconds))
    replay.admit('x',lambda:None)
    assert now[0]>=160
    assert replay.count==3


def test_token_allowance_waits_even_when_requests_allow_more(tmp_path):
    config=Config(scheduling_profile='seven_instance_reserved_v1',minimum_interval_seconds=.12,
                  reserved_tokens_per_minute=6000)
    initialize(tmp_path,'synthetic',config);now=[0.]
    limiter=FinalRateGate(tmp_path,'synthetic',config,clock=lambda:now[0],sleep=lambda x:now.__setitem__(0,now[0]+x))
    limiter.admit('x',lambda:None);limiter.admit('x',lambda:None)
    assert now[0]>=60


@pytest.mark.parametrize('damage',['missing','empty','head'])
def test_history_damage_fails_closed(gate,damage):
    root,config,now,limiter=gate;limiter.admit('x',lambda:None)
    if damage=='missing':(root/'rate_reservations.jsonl').unlink()
    elif damage=='empty':(root/'rate_reservations.jsonl').write_bytes(b'')
    else:(root/'rate_head.json').write_text('{}')
    with pytest.raises(ValueError):
        limiter.admit('x',lambda:None)
    with pytest.raises(ValueError):
        FinalRateGate(root,'synthetic-run',config)
