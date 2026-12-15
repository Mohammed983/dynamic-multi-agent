from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket

import pytest

from src import self_consistency_humaneval as sc
from src.method_protocol import MethodCompletion

PROMPT = 'def f():\n    """Return six."""\n'


def completion(code='    return 6', reason='stop'):
    return MethodCompletion('Thinking\n```python\n'+code+'\n```',
        dict(input_tokens=4, output_tokens=4, total_tokens=8, cached_input_tokens=0),
        'gpt-4o-mini-2024-07-18', 'fixture', reason, False, None, 0.)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(socket, 'create_connection', lambda *a, **kw: pytest.fail('Network forbidden'))
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **kw: pytest.fail('DNS forbidden'))


def test_strict_body_and_metadata():
    assert sc.parse_sample(PROMPT, completion())['status'] == 'valid'
    assert sc.parse_sample(PROMPT, completion('        return 6'))['status'] == 'would_rewrite_body'
    assert sc.parse_sample(PROMPT, completion('    return 6\nprint(1)'))['status'] == 'body_scope_invalid'
    assert sc.parse_sample(PROMPT, completion('    def helper():\n        return 6\n    return helper()'))['status'] == 'valid'
    for reason in ['length', 'content_filter']:
        assert sc.parse_sample(PROMPT, completion(reason=reason))['code'] is None
    for reason in [None, 'unknown', 'tool_calls']:
        with pytest.raises(RuntimeError):
            sc.parse_sample(PROMPT, completion(reason=reason))
    assert sc.parse_sample(PROMPT, replace(completion(), refusal=True))['status'] == 'refusal'
    assert sc.parse_sample(PROMPT, replace(completion(), text='```python\n    return 6\n``` trailing'))['status'] == 'invalid_envelope'


def test_multiline_literal_bytes_are_not_repaired():
    code = '        return """a\n        b"""'
    assert sc.parse_sample(PROMPT, completion(code))['status'] == 'would_rewrite_body'
    code = '    return """a\n        b"""'
    assert sc.parse_sample(PROMPT, completion(code))['code'] == code


def test_plurality_and_all_fallbacks():
    a = sc.parse_sample(PROMPT, completion())
    b = sc.parse_sample(PROMPT, completion('    return 7'))
    invalid = sc.parse_sample(PROMPT, completion(reason='length'))
    assert sc.select([a, b, b])['selected'] == 1
    assert sc.select([a, b])['reason'] == 'all_distinct'
    assert sc.select([a, a, b, b])['reason'] == 'tied_plurality'
    assert sc.select([a, a, b, b])['selected'] == 0
    assert sc.select([invalid, a])['reason'] == 'single_valid'
    assert sc.select([invalid]*5)['reason'] == 'no_valid'
    assert sc.select([a])['support_all'] == 1
    comments = sc.parse_sample(PROMPT, completion('    # same AST\n    return 6'))
    assert comments['ast_key'] == a['ast_key']


def packet(tmp_path, monkeypatch, k=2):
    # Synthetic public-only packet exercises lifecycle without executing final code.
    config = __import__('yaml').safe_load((sc.ROOT/sc.LOCK).read_text())
    item = dict(key='humaneval/toy', task_id='toy', question=PROMPT)
    task = dict(task_id='toy', prompt=PROMPT, test='HIDDEN', entry_point='f')
    private = tmp_path/'private.jsonl'
    private.write_text(json.dumps(task)+'\n')
    plan = dict(contract=sc.CONTRACT, config=config, samples=k, items=[item], call_cap=k,
                budget_nano_usd=10**9, scope='validation_smoke', split='validation',
                evaluator={}, evaluator_file=str(private), evaluator_file_hash=sc.digest(private),
                evaluator_task_hashes={'toy': sc.object_hash(task)})
    monkeypatch.setattr(sc, 'check', lambda folder: plan)
    return plan, tmp_path/'plan', tmp_path/'run', tmp_path/'receipt.json'


def test_commit_replay_scoring_and_tampering(tmp_path, monkeypatch):
    plan, folder, root, receipt = packet(tmp_path, monkeypatch)
    sc.authorize(folder, root, receipt, funding_confirmed=True, allocation_confirmed=True)
    calls = []
    class Live:
        def generate_request(self, request):
            calls.append(request)
            return completion()
    first = sc.generate(folder, root, receipt, Live)
    assert first['physical_calls'] == 2 and first['accuracy'] is None
    assert calls[0] == calls[1]
    assert sc.generate(folder, root, receipt, lambda: pytest.fail('No provider during replay')) == first
    class Evaluator:
        def evaluate(self, task, code):
            return dict(passed=True, status='passed', program_sha256=hashlib.sha256((task['prompt']+code).encode()).hexdigest())
    scored = sc.score(folder, root, Evaluator())
    assert scored['accuracy'] == 1
    assert sc.score(folder, root, object()) == scored
    path = next((root/'scores').glob('*.json'))
    value = sc.read(path)
    value['task_hash'] = 'bad'
    sc.save(path, sc.sealed({k:v for k,v in value.items() if k!='sha256'}))
    with pytest.raises(ValueError, match='Stale'):
        sc.report(folder, root)


def test_partial_resume_and_deleted_journal(tmp_path, monkeypatch):
    plan, folder, root, receipt = packet(tmp_path, monkeypatch)
    sc.authorize(folder, root, receipt, funding_confirmed=True, allocation_confirmed=True)
    class Live:
        count = 0
        def generate_request(self, request):
            self.count += 1
            if self.count == 2:
                raise KeyboardInterrupt()
            return completion()
    with pytest.raises(KeyboardInterrupt):
        sc.generate(folder, root, receipt, Live)
    # Ambiguous dispatch cannot become an invalid vote or be retried.
    with pytest.raises(RuntimeError):
        sc.generate(folder, root, receipt, lambda: pytest.fail('No retry'))
    (root/'calls.jsonl').write_text('')
    with pytest.raises(ValueError, match='lost committed'):
        sc.report(folder, root)


def test_rate_window_and_root_receipt(tmp_path, monkeypatch):
    plan, folder, root, receipt = packet(tmp_path, monkeypatch)
    sc.authorize(folder, root, receipt, funding_confirmed=True, allocation_confirmed=True)
    with pytest.raises(ValueError):
        sc.receipt_guard(receipt, plan, tmp_path/'other')
    now = [10.]
    plan['config']['reserved_tokens_per_minute'] = 100
    pacer = sc.Pacer(plan, lambda: None, lambda: now[0], lambda n: now.__setitem__(0, now[0]+n))
    pacer.wait([dict(event='dispatched', time=9., reserved_rate_tokens=80)], 40)
    assert now[0] >= 69.


@pytest.mark.parametrize('scope,k,calls', [('validation_smoke',5,10), ('validation_24',5,120), ('humaneval_test_80',5,400)])
def test_real_offline_packet_membership_and_public_check(tmp_path, monkeypatch, scope, k, calls):
    folder = tmp_path/'packet'
    plan = sc.prepare(folder, scope, k, 10**9, datetime.now(timezone.utc).isoformat())
    assert plan['call_cap'] == calls
    assert len(plan['prompts']) == calls//k
    assert plan['maximum_cost_nano_usd'] > 0
    private = Path(plan['evaluator_file'])
    original = Path.open
    def guarded(path, *args, **kwargs):
        if path == private:
            pytest.fail('Private evaluator accessed during public-only check')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    assert sc.check(folder) == plan
    snapshot = folder/'source'/sc.LOCK
    snapshot.write_text('changed')
    with pytest.raises(ValueError, match='Source changed'):
        sc.check(folder)


def test_safe_response_commit_recovery(tmp_path, monkeypatch):
    plan, folder, root, receipt = packet(tmp_path, monkeypatch)
    sc.authorize(folder, root, receipt, funding_confirmed=True, allocation_confirmed=True)
    original = sc.parse_sample
    def interrupted(*args):
        raise KeyboardInterrupt()
    monkeypatch.setattr(sc, 'parse_sample', interrupted)
    class Live:
        count = 0
        def generate_request(self, request):
            self.count += 1
            return completion()
    live = Live()
    with pytest.raises(KeyboardInterrupt):
        sc.generate(folder, root, receipt, lambda: live)
    assert live.count == 1
    monkeypatch.setattr(sc, 'parse_sample', original)
    result = sc.generate(folder, root, receipt, lambda: live)
    assert result['physical_calls'] == 2 and live.count == 2


def test_unknown_metadata_in_partial_run_blocks_resume(tmp_path, monkeypatch):
    plan, folder, root, receipt = packet(tmp_path, monkeypatch)
    sc.authorize(folder, root, receipt, funding_confirmed=True, allocation_confirmed=True)
    class Live:
        def generate_request(self, request):
            return completion(reason=None)
    with pytest.raises(RuntimeError, match='terminal metadata'):
        sc.generate(folder, root, receipt, Live)
    with pytest.raises(RuntimeError, match='terminal metadata'):
        sc.generate(folder, root, receipt, lambda: pytest.fail('No retry'))


@pytest.mark.skipif(__import__('os').environ.get('RUN_HUMANEVAL_CONTAINERS') != '1', reason='Explicit Docker integration required')
def test_selected_program_container_integration(tmp_path, monkeypatch):
    plan, folder, root, receipt = packet(tmp_path, monkeypatch)
    task = dict(task_id='toy', prompt=PROMPT, test='def check(candidate):\n    assert candidate() == 6\n', entry_point='f')
    private = Path(plan['evaluator_file'])
    private.write_text(json.dumps(task)+'\n')
    plan['evaluator_file_hash'] = sc.digest(private)
    plan['evaluator_task_hashes']['toy'] = sc.object_hash(task)
    plan['evaluator'] = __import__('yaml').safe_load((sc.ROOT/'configs/humaneval.yaml').read_text())['evaluator']
    sc.authorize(folder, root, receipt, funding_confirmed=True, allocation_confirmed=True)
    class Live:
        count = 0
        def generate_request(self, request):
            self.count += 1
            return completion()
    live = Live()
    sc.generate(folder, root, receipt, lambda: live)
    assert sc.score(folder, root)['accuracy'] == 1
    assert live.count == 2
    assert len(list((root/'scoring_attempts'/'toy').glob('*.json'))) == 1
