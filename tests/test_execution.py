"""Offline failure injection for execution evidence and explicit recovery."""
from types import SimpleNamespace
import json
import pytest
from src.code_journal import JournalBackend
from src.execution import Execution, inspect_execution, read_rows, paths
from src.llm_client import Completion
from src.pilot import append_jsonl


class Backend:
    model, simulated = 'fixture', False
    def __init__(self, error=None, usage=None):
        self.error, self.calls = error, 0
        self.last_response = {'usage': usage}
    def generate(self, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return Completion('#### 6', 10, 2, .01)


def setup(tmp_path, answer_format='numeric'):
    output = tmp_path / 'run.jsonl'
    config = {'agents': 1, 'rounds': 1, 'backend': 'gemini', 'model': 'fixture', 'topology': 'ring'}
    items = [SimpleNamespace(item_id=i) for i in ('one', 'two')]
    return output, config, items, 'plan-hash', answer_format


def journal(execution, backend):
    return JournalBackend(backend, execution.files['calls'], 1, 1,
                          execution_id=execution.manifest['execution_id'], resume=True)


def finish(execution, item, *, commit=True):
    attempt = execution.start(item)
    backend = journal(execution, Backend())
    backend.start_question(item, 'ring', attempt)
    for _ in range(execution.manifest['calls_per_question']):
        backend.generate('public prompt')
    row = {'item_id': item, 'attempt_id': attempt, 'execution_id': execution.manifest['execution_id'],
           'plan_sha256': 'plan-hash', 'config': execution.config}
    if commit:
        execution.commit(row)
    return row


@pytest.mark.parametrize('answer_format', ['numeric', 'option', 'code'])
def test_complete_and_resume_without_duplicate_results(tmp_path, answer_format):
    args = setup(tmp_path, answer_format)
    run = Execution(*args)
    finish(run, 'one')
    finish(run, 'two')
    run.close()
    report = inspect_execution(args[0])
    assert report['generation_status'] == 'complete'
    count = 4 if answer_format == 'code' else 2
    assert report['completed_calls'] == count
    assert report['known_tokens']['total_tokens'] == 12 * count
    assert report['unknown_usage_attempts'] == report['unclosed_sessions'] == 0
    run = Execution(*args, resume=True)
    assert run.completed == {'one', 'two'}
    run.close()
    assert len(read_rows(args[0])) == 2


@pytest.mark.parametrize('error,usage,unknown', [
    (RuntimeError('secret'), None, 1),
    (KeyboardInterrupt(), None, 1),
    (RuntimeError('truncated'), {'prompt_token_count': 20, 'candidates_token_count': 3,
                              'thoughts_token_count': 2, 'total_token_count': 25}, 0)])
def test_failed_attempt_retained_on_explicit_restart(tmp_path, error, usage, unknown):
    args = setup(tmp_path)
    run = Execution(*args)
    finish(run, 'one')
    attempt = run.start('two')
    backend = journal(run, Backend(error, usage))
    backend.start_question('two', 'ring', attempt)
    with pytest.raises(type(error)):
        backend.generate('public prompt')
    run.event('question_failed', item_id='two', attempt_id=attempt, error_type=type(error).__name__)
    run.close()
    before = inspect_execution(args[0])
    assert before['item_statuses'] == {'one': 'completed', 'two': 'failed'}
    assert before['unknown_usage_attempts'] == unknown
    assert 'secret' not in paths(args[0])['calls'].read_text()
    with pytest.raises(ValueError, match='restart-item'):
        Execution(*args, resume=True)
    assert not paths(args[0])['lock'].exists()
    run = Execution(*args, resume=True, restart_items=['two'])
    assert run.completed == {'one'}
    finish(run, 'two')
    run.close()
    report = inspect_execution(args[0])
    assert report['attempted_calls'] == 3
    assert report['failed_calls'] == 1 and report['completed_questions'] == 2
    assert report['known_tokens']['total_tokens'] == 24 + (25 if usage else 0)


def test_unresolved_start_and_commit_before_progress_crash(tmp_path):
    args = setup(tmp_path)
    run = Execution(*args)
    row = finish(run, 'one', commit=False)
    append_jsonl(run.output, row)  # Crash after result append, before commit event.
    attempt = run.start('two')
    append_jsonl(run.files['calls'], {'execution_id': run.manifest['execution_id'], 'attempt_id': attempt,
        'item_id': 'two', 'topology': 'ring', 'call_id': 'lost', 'call_index': 0, 'event': 'request_started'})
    run.close()
    report = inspect_execution(run.output)
    assert report['item_statuses'] == {'one': 'completed', 'two': 'ambiguous'}
    assert report['unknown_usage_attempts'] == report['unresolved_request_starts'] == 1
    resumed = Execution(*args, resume=True, restart_items=['two'])
    assert resumed.completed == {'one'}
    finish(resumed, 'two')
    resumed.close()
    assert inspect_execution(args[0])['completed_questions'] == 2


def test_lock_mismatch_and_partial_evidence(tmp_path):
    args = setup(tmp_path)
    run = Execution(*args)
    with pytest.raises(FileExistsError):
        Execution(*args, resume=True)
    assert run.files['lock'].exists()
    finish(run, 'one')
    run.close()
    changed = list(args)
    changed[3] = 'changed-plan'
    with pytest.raises(ValueError, match='identity'):
        Execution(*changed, resume=True)
    with run.files['calls'].open('ab') as handle:
        handle.write(b'{"partial":')
    original = run.files['calls'].read_bytes()
    with pytest.raises(ValueError, match='Incomplete final line'):
        Execution(*args, resume=True)
    assert run.files['calls'].read_bytes() == original
    assert not run.files['lock'].exists()


def test_duplicate_and_tampered_result_rejected(tmp_path):
    args = setup(tmp_path)
    run = Execution(*args)
    row = finish(run, 'one')
    run.close()
    original = run.output.read_bytes()
    append_jsonl(run.output, row)
    with pytest.raises(ValueError, match='Duplicate'):
        inspect_execution(run.output)
    row['prediction'] = 'tampered'
    run.output.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='conflicts'):
        inspect_execution(run.output)
    run.output.write_bytes(original)
    assert inspect_execution(run.output)['completed_questions'] == 1
