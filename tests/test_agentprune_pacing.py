"""Deterministic dual-limit admission: no wall-clock waits or provider calls."""
import json
import pytest
from src.methods.agentprune.config import Config
from src.methods.agentprune.pacing import RateGate


class Clock:
    def __init__(self):
        self.now = 1000.
        self.waits = []
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


def config(**values):
    return Config(scheduling_profile='seven_instance_reserved_v1', minimum_interval_seconds=.12, **values)


def test_request_gap_and_token_window_survive_backend_recreation(tmp_path):
    clock = Clock()
    cfg = config(reserved_tokens_per_minute=7000)
    gate = RateGate(tmp_path, 'study', cfg, clock=clock, sleep=clock.sleep)
    gate.admit('', lambda: None)  # 3072 tokens, including maximum output.
    gate.admit('', lambda: None)
    assert .12 <= clock.now-1000 < .121
    # Reopening for another stage/process must retain the recent reservations.
    reopened = RateGate(tmp_path, 'study', cfg, clock=clock, sleep=clock.sleep)
    reopened.admit('', lambda: None)
    assert clock.now >= 1060
    rows = [json.loads(x) for x in (tmp_path/'rate_reservations.jsonl').read_text().splitlines()]
    assert len(rows) == 3 and all(r['tokens'] == 3072 for r in rows)
    for row in rows:
        recent = [r for r in rows if row['time']-60 < r['time'] <= row['time']]
        assert sum(r['tokens'] for r in recent) <= 7000


def test_guard_is_rechecked_after_token_wait(tmp_path):
    clock = Clock();gate = RateGate(tmp_path, 'study', config(reserved_tokens_per_minute=7000), clock=clock, sleep=clock.sleep)
    gate.admit('', lambda: None);gate.admit('', lambda: None)
    before = (tmp_path/'rate_reservations.jsonl').read_bytes()
    def expired():
        if clock.now > 1001:
            raise RuntimeError('authorization expired')
    with pytest.raises(RuntimeError, match='expired'):
        gate.admit('', expired)
    assert (tmp_path/'rate_reservations.jsonl').read_bytes() == before


def test_corrupt_history_wrong_binding_and_clock_rollback_fail_closed(tmp_path):
    clock = Clock();gate = RateGate(tmp_path, 'study', config(), clock=clock, sleep=clock.sleep)
    gate.admit('', lambda: None)
    other = RateGate(tmp_path, 'other-study', config(), clock=clock, sleep=clock.sleep)
    with pytest.raises(ValueError, match='identity'):
        other.admit('', lambda: None)
    clock.now -= 1
    with pytest.raises(RuntimeError, match='Clock'):
        gate.admit('', lambda: None)
    path = tmp_path/'rate_reservations.jsonl'
    path.write_bytes(path.read_bytes()+b'{')
    with pytest.raises(ValueError, match='Partial'):
        gate.admit('', lambda: None)


def test_oversized_request_and_share_overruns_rejected(tmp_path):
    clock=Clock();gate=RateGate(tmp_path, 'study', config(reserved_tokens_per_minute=3072), clock=clock, sleep=clock.sleep)
    with pytest.raises(RuntimeError, match='One request'):
        gate.admit('x', lambda: None)
    assert not (tmp_path/'rate_reservations.jsonl').exists()
    for values in ({'requests_per_minute':501}, {'reserved_tokens_per_minute':200001}):
        with pytest.raises(ValueError):
            config(**values)
    with pytest.raises(ValueError):
        Config(scheduling_profile='seven_instance_reserved_v1', minimum_interval_seconds=.01)
