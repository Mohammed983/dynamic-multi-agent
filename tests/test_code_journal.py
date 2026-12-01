"""Shared offline failure-evidence contract for whole questions and continuations."""
from copy import deepcopy
from dataclasses import asdict

import pytest

from src.code_journal import CodeJournalBackend, ContinuationJournalBackend
from src.execution import read_rows
from src.llm_client import Completion


USAGE = {'prompt_token_count': 10, 'candidates_token_count': 3,
         'thoughts_token_count': 2, 'cached_content_token_count': 4,
         'total_token_count': 15, 'details': {'counts': [3, 2]}}
CURRENT = {**USAGE, 'prompt_token_count': 20, 'total_token_count': 25}
COMPLETION = Completion('#### 6', 10, 5, .01)


def make_journal(kind, backend, path, *, agents=2, resume=False):
    if kind == 'whole':
        wrapper = CodeJournalBackend(backend, path, agents, 1, resume=resume)
        wrapper.start_question('item', 'ring')
        return wrapper
    return ContinuationJournalBackend(backend, path, execution_id='execution',
        pair_id='pair', task_id='task', attempt_id='attempt', item_id='item',
        snapshot_id='snapshot', side='with', edges=[(0, 1)], completed_round=1,
        agents=agents)


@pytest.fixture(params=['whole', 'continuation'])
def adapter(request):
    return request.param


class Backend:
    model, simulated = 'fixture', True

    def __init__(self):
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        self.last_response = {'usage': deepcopy(USAGE), 'model_version': 'fixture-v1'}
        return COMPLETION


@pytest.mark.parametrize('boundary', ['same-wrapper', 'new-question', 'new-wrapper'])
def test_success_then_stale_failure(adapter, tmp_path, boundary):
    raw = Backend()
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal(adapter, raw, path)
    assert wrapper.generate('success') is COMPLETION
    success = read_rows(path)[-1]
    assert success['completion'] == asdict(COMPLETION)
    assert success['usage'] == USAGE
    assert success['stage'] == 'reasoning' and success['agent_id'] == 0
    assert success['round'] == (1 if adapter == 'whole' else 2)
    if adapter == 'continuation':
        assert success['model_version'] == 'fixture-v1'
    if boundary == 'new-wrapper':
        wrapper = make_journal(adapter, raw, path, resume=True)
    elif boundary == 'new-question' and adapter == 'whole':
        wrapper.start_question('next-item', 'ring')

    def fail(prompt):
        raw.calls += 1
        raise RuntimeError('PRIVATE provider detail')
    raw.generate = fail
    with pytest.raises(RuntimeError):
        wrapper.generate('failure')
    rows = read_rows(path)
    assert [r['event'] for r in rows] == [
        'request_started', 'call_completed', 'request_started', 'call_failed']
    assert rows[-1]['usage'] is None
    assert rows[1] == success and raw.calls == 2
    assert 'PRIVATE' not in path.read_text()


@pytest.mark.parametrize('mode,known', [
    ('absent', False), ('null', False), ('empty', False), ('non-dict', False),
    ('unchanged', False), ('cleared', False), ('metadata-only', False),
    ('equal-nested-replacement', False), ('new-response-old-usage', False),
    ('fresh-equal', True), ('fresh-current', True), ('replace-usage', True),
    ('mutate-usage', True), ('nested-mutation', True),
    ('populate-null', True), ('populate-missing', True),
])
@pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
def test_failure_evidence_matrix(adapter, tmp_path, mode, known, error_type):
    raw = Backend()
    if mode != 'absent':
        raw.last_response = {'usage': deepcopy(USAGE)}
    if mode == 'null':
        raw.last_response = None
    elif mode == 'empty':
        raw.last_response = {}
    elif mode == 'non-dict':
        raw.last_response = 'not response evidence'
    elif mode == 'populate-null':
        raw.last_response['usage'] = None
    elif mode == 'populate-missing':
        raw.last_response = {}
    error = error_type('PRIVATE provider detail')
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal(adapter, raw, path)

    def fail(prompt):
        raw.calls += 1
        # The durable start must exist before any backend action.
        assert read_rows(path)[-1]['event'] == 'request_started'
        if mode == 'cleared':
            raw.last_response = None
        elif mode == 'metadata-only':
            raw.last_response.update(text='changed', latency=42, model_version='v2')
        elif mode == 'equal-nested-replacement':
            raw.last_response['usage'] = deepcopy(USAGE)
        elif mode == 'new-response-old-usage':
            raw.last_response = dict(raw.last_response)
        elif mode == 'fresh-equal':
            raw.last_response = {'usage': deepcopy(USAGE)}
        elif mode == 'fresh-current':
            raw.last_response = {'usage': deepcopy(CURRENT)}
        elif mode in {'replace-usage', 'populate-null', 'populate-missing'}:
            raw.last_response['usage'] = deepcopy(CURRENT)
        elif mode == 'mutate-usage':
            raw.last_response['usage'].update(deepcopy(CURRENT))
        elif mode == 'nested-mutation':
            raw.last_response['usage']['details']['counts'][0] = 99
        raise error

    raw.generate = fail
    with pytest.raises(error_type) as caught:
        wrapper.generate('public prompt')
    assert caught.value is error
    rows = read_rows(path)
    assert [r['event'] for r in rows] == ['request_started', 'call_failed']
    assert rows[0]['call_id'] == rows[1]['call_id']
    assert rows[1]['error_type'] == error_type.__name__
    assert raw.calls == 1 and 'PRIVATE' not in path.read_text()
    if known:
        assert rows[1]['usage'] == raw.last_response['usage']
        frozen = path.read_bytes()
        raw.last_response['usage']['details']['counts'].append(123)
        assert path.read_bytes() == frozen
    else:
        assert rows[1]['usage'] is None


@pytest.mark.parametrize('usage,known', [
    (None, False), ({}, False), ({'total_token_count': 15}, False),
    ({**USAGE, 'prompt_token_count': -1}, False),
    ({**USAGE, 'candidates_token_count': True}, False),
    ({**USAGE, 'total_token_count': '15'}, False),
    ({**USAGE, 'thoughts_token_count': None}, False),
    ({**USAGE, 'thoughts_token_count': False}, False),
    ({**USAGE, 'details': object()}, False),
    ({**USAGE, 'details': float('nan')}, False),
    ({k: v for k, v in USAGE.items() if k != 'thoughts_token_count'}, True),
    (dict(prompt_token_count=0, candidates_token_count=0, total_token_count=0), True),
])
def test_failed_usage_requires_valid_serializable_counts(adapter, tmp_path, usage, known):
    raw = Backend()
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal(adapter, raw, path)
    def fail(prompt):
        raw.last_response = {'usage': usage}
        raise RuntimeError('PRIVATE')
    raw.generate = fail
    with pytest.raises(RuntimeError, match='PRIVATE'):
        wrapper.generate('public')
    assert read_rows(path)[-1]['usage'] == (usage if known else None)


@pytest.mark.parametrize('when', ['before', 'after'])
@pytest.mark.parametrize('observation_error', [ValueError, KeyboardInterrupt])
def test_unobservable_response_preserves_original_failure(adapter, tmp_path, when, observation_error):
    class Unobservable(Backend):
        @property
        def last_response(self):
            if (when == 'before' and self.calls == 0) or (when == 'after' and self.calls):
                raise observation_error('PRIVATE observation error')
            return {'usage': deepcopy(USAGE)}

        def generate(self, prompt):
            self.calls += 1
            raise KeyboardInterrupt('original failure')

    raw = Unobservable()
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal(adapter, raw, path)
    with pytest.raises(KeyboardInterrupt, match='original failure'):
        wrapper.generate('public')
    assert raw.calls == 1
    assert read_rows(path)[-1]['usage'] is None
    assert 'PRIVATE' not in path.read_text()


def test_unserializable_prior_usage_is_unknown(adapter, tmp_path):
    raw = Backend()
    raw.last_response = {'usage': {**USAGE, 'details': object()}}
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal(adapter, raw, path)
    def fail(prompt):
        raw.last_response = {'usage': deepcopy(CURRENT)}
        raise RuntimeError('original failure')
    raw.generate = fail
    with pytest.raises(RuntimeError, match='original failure'):
        wrapper.generate('public')
    assert read_rows(path)[-1]['usage'] is None


@pytest.mark.parametrize('unserializable_prior', [False, True])
def test_successful_in_place_response_keeps_existing_metadata_policy(adapter, tmp_path, unserializable_prior):
    raw = Backend()
    raw.last_response = {'usage': deepcopy(USAGE), 'model_version': 'old'}
    if unserializable_prior:
        raw.last_response['usage']['details'] = object()
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal(adapter, raw, path)
    def succeed(prompt):
        raw.last_response.update(usage=deepcopy(CURRENT), model_version='new')
        return COMPLETION
    raw.generate = succeed
    assert wrapper.generate('public') is COMPLETION
    event = read_rows(path)[-1]
    assert event['completion'] == asdict(COMPLETION)
    assert event['usage'] == (CURRENT if adapter == 'whole' else None)
    if adapter == 'continuation':
        assert event['model_version'] is None


def test_failed_synthesis_does_not_reuse_reasoning_usage(tmp_path):
    raw = Backend()
    path = tmp_path / 'calls.jsonl'
    wrapper = make_journal('whole', raw, path, agents=1)
    wrapper.generate('reasoning')
    def fail(prompt):
        raise RuntimeError('synthesis failure')
    raw.generate = fail
    with pytest.raises(RuntimeError):
        wrapper.generate('synthesis')
    failure = read_rows(path)[-1]
    assert failure['stage'] == 'synthesis'
    assert failure['agent_id'] is None and failure['round'] is None
    assert failure['usage'] is None
