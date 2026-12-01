import pytest
from src.code_journal import ContinuationJournalBackend
from src.execution import read_rows
from src.llm_client import Completion


class Backend:
    model = 'fixture'
    simulated = True
    last_response = {'usage': {'total_token_count': 999}}

    def generate(self, prompt):
        if prompt == 'fail':
            raise RuntimeError('secret provider detail')
        return Completion('#### 1', 2, 3, 0.)


def journal(tmp_path, agents=1):
    return ContinuationJournalBackend(Backend(), tmp_path / 'calls.jsonl', execution_id='execution',
        pair_id='pair', task_id='task', attempt_id='attempt', item_id='item', snapshot_id='snapshot',
        side='with', edges=[(0, 1)], completed_round=3, agents=agents)


def test_slots_and_overflow(tmp_path):
    backend = journal(tmp_path)
    backend.generate('ok')
    backend.validate_completion()
    rows = read_rows(tmp_path / 'calls.jsonl')
    assert [r['event'] for r in rows] == ['request_started', 'call_completed']
    assert all(r['round'] == 4 and r['agent_id'] == 0 for r in rows)
    assert rows[-1]['usage'] is None
    with pytest.raises(ValueError):
        backend.generate('overflow')
    assert len(read_rows(tmp_path / 'calls.jsonl')) == 2


def test_failure_does_not_inherit_stale_usage(tmp_path):
    backend = journal(tmp_path)
    with pytest.raises(RuntimeError):
        backend.generate('fail')
    rows = read_rows(tmp_path / 'calls.jsonl')
    assert rows[-1]['usage'] is None
    assert 'secret' not in str(rows)


def test_missing_slots(tmp_path):
    with pytest.raises(ValueError):
        journal(tmp_path).validate_completion()
