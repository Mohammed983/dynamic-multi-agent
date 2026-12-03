"""Plan-bound execution evidence and conservative question-boundary recovery.

Inspection is offline. Journals are authoritative; no cache authorizes a replay.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid
from time import perf_counter

from .pilot import append_jsonl


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    # Stream physical JSONL records so detailed top-logprob journals do not need
    # additional full-file byte buffers alongside the decoded evidence.
    with path.open('rb') as handle:
        for line in handle:
            if not line.endswith(b'\n'):
                raise ValueError(f'Incomplete final line in {path}; preserve evidence and resolve manually.')
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'Invalid JSONL evidence: {path}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'Expected JSON objects: {path}')
            rows.append(row)
    return rows


def paths(output):
    output = Path(output)
    return {name: output.with_suffix(suffix) for name, suffix in (
        ('manifest', '.execution.json'), ('calls', '.calls.jsonl'),
        ('progress', '.progress.jsonl'), ('lock', '.lock'))}


def inspect_execution(output):
    """Reconcile immutable identity, attempts, calls, and committed question rows."""
    output = Path(output)
    files = paths(output)
    manifest = json.loads(files['manifest'].read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported execution schema.')
    expected = manifest['item_ids']
    expected_set = set(expected)
    config_sha256 = fingerprint(manifest['config'])
    if len(expected_set) != len(expected):
        raise ValueError('Duplicate manifest item IDs.')
    calls, progress, results = (read_rows(files['calls']), read_rows(files['progress']), read_rows(output))
    attempts, states, terminals, sessions, latest = {}, {}, {}, {}, {}
    last_session_outcome = None
    for event in progress:
        if event.get('execution_id') != manifest['execution_id']:
            raise ValueError('Progress execution identity differs.')
        kind = event['event']
        if kind == 'session_started':
            if event['session_id'] in sessions:
                raise ValueError('Repeated session start.')
            sessions[event['session_id']] = None
        elif kind == 'session_stopped':
            if event['session_id'] not in sessions or sessions[event['session_id']] is not None:
                raise ValueError('Unmatched session stop.')
            sessions[event['session_id']] = event['elapsed_seconds']
            last_session_outcome = event.get('outcome')
        elif kind == 'question_started':
            attempt = event['attempt_id']
            if attempt in attempts or event['item_id'] not in expected_set:
                raise ValueError('Invalid or repeated question attempt.')
            if event.get('previous_attempt_id') != latest.get(event['item_id']):
                raise ValueError('Broken question restart linkage.')
            attempts[attempt] = event
            latest[event['item_id']] = attempt
        elif kind in {'question_failed', 'question_committed'}:
            attempt = event.get('attempt_id')
            if attempt not in attempts or event.get('item_id') != attempts[attempt]['item_id'] or attempt in terminals:
                raise ValueError('Unmatched question terminal event.')
            terminals[attempt] = event
        else:
            raise ValueError('Unknown progress event.')
    counts, completed_by_attempt = Counter(), Counter()
    call_ids = set()
    totals = Counter()
    for event in calls:
        attempt, call_id = event.get('attempt_id'), event.get('call_id')
        if (event.get('execution_id') != manifest['execution_id'] or attempt not in attempts
                or event.get('item_id') != attempts[attempt]['item_id']
                or event.get('topology') != manifest['config']['topology']):
            raise ValueError('Call identity differs from execution.')
        index = event.get('call_index')
        if type(index) is not int or not 0 <= index < manifest['calls_per_question']:
            raise ValueError('Invalid call slot.')
        key = (attempt, index)
        kind = event['event']
        if kind == 'request_started':
            if key in states or not call_id or call_id in call_ids:
                raise ValueError('Repeated or invalid request start.')
            call_ids.add(call_id)
            states[key] = (call_id, kind)
            counts['attempted_calls'] += 1
        elif kind in {'call_completed', 'call_failed'}:
            if states.get(key) != (call_id, 'request_started'):
                raise ValueError('Unmatched or repeated call outcome.')
            states[key] = (call_id, kind)
            counts['completed_calls' if kind == 'call_completed' else 'failed_calls'] += 1
            if kind == 'call_completed':
                completed_by_attempt[attempt] += 1
                completion = event['completion']
                usage = {'input_tokens': completion['input_tokens'], 'output_tokens': completion['output_tokens']}
                usage['total_tokens'] = sum(usage.values())
            else:
                raw = event.get('usage')
                usage = None if raw is None else {
                    'input_tokens': raw['prompt_token_count'],
                    'output_tokens': raw['candidates_token_count'] + raw.get('thoughts_token_count', 0),
                    'total_tokens': raw['total_token_count']}
            if usage is None:
                counts['unknown_usage_attempts'] += 1
            else:
                if any(type(v) is not int or v < 0 for v in usage.values()):
                    raise ValueError('Invalid token accounting.')
                totals.update(usage)
            totals['request_elapsed_seconds'] += event.get('elapsed_seconds', event.get('latency', 0))
        else:
            raise ValueError('Unknown call event.')
    unresolved = sum(state == 'request_started' for _, state in states.values())
    counts['unknown_usage_attempts'] += unresolved
    committed = {}
    for result in results:
        item, attempt = result.get('item_id'), result.get('attempt_id')
        if (item not in expected_set or item in committed or attempt not in attempts
                or attempts[attempt]['item_id'] != item
                or result.get('execution_id') != manifest['execution_id']
                or result.get('plan_sha256') != manifest['plan_sha256']
                or fingerprint(result.get('config')) != config_sha256):
            raise ValueError('Duplicate or incompatible completed result.')
        if completed_by_attempt[attempt] != manifest['calls_per_question']:
            raise ValueError('Completed result lacks complete request evidence.')
        terminal = terminals.get(attempt)
        if terminal and (terminal['event'] != 'question_committed' or terminal['result_sha256'] != fingerprint(result)):
            raise ValueError('Result conflicts with progress evidence.')
        committed[item] = result
    for attempt, event in terminals.items():
        if event['event'] == 'question_committed' and committed.get(event['item_id'], {}).get('attempt_id') != attempt:
            raise ValueError('Committed question is missing its result.')
    statuses = {}
    for item in expected:
        prior = latest.get(item)
        if item in committed:
            statuses[item] = 'completed'
        elif not prior:
            statuses[item] = 'not_started'
        else:
            terminal = terminals.get(prior, {})
            statuses[item] = 'failed' if terminal.get('event') == 'question_failed' else 'ambiguous'
    return {'schema_version': 1, 'execution_id': manifest['execution_id'],
            'plan_sha256': manifest['plan_sha256'], 'planned_questions': len(expected),
            'completed_questions': len(committed), 'item_statuses': statuses,
            'planned_calls': len(expected) * manifest['calls_per_question'],
            **{key: counts[key] for key in ('attempted_calls', 'completed_calls', 'failed_calls', 'unknown_usage_attempts')},
            'unresolved_request_starts': unresolved,
            'known_tokens': {key: totals[key] for key in ('input_tokens', 'output_tokens', 'total_tokens')},
            'request_elapsed_seconds': totals['request_elapsed_seconds'],
            'closed_session_wall_seconds': sum(v for v in sessions.values() if v is not None),
            'unclosed_sessions': sum(v is None for v in sessions.values()),
            'last_session_outcome': last_session_outcome,
            'accounting_note': 'Calls are backend invocation attempts; pre-provider rejection may be included. Unknown usage is never zero. Request elapsed time includes pacing.',
            'token_usage_kind': manifest['token_usage_kind'],
            'generation_status': 'complete' if len(committed) == len(expected) else 'incomplete',
            'evaluation_status': 'separate_isolated_evaluation' if manifest['answer_format'] == 'code' else 'scored_in_results',
            'lock_present': files['lock'].exists()}


class Execution:
    """One exclusive writer. Recovery explicitly restarts whole incomplete questions."""
    def __init__(self, output, config, items, plan_sha256, answer_format, *, resume=False, restart_items=()):
        self.output, self.files = Path(output), paths(output)
        self.session_id, self.error_type = None, None
        if len(set([self.output, *self.files.values()])) != 5:
            raise ValueError('Output collides with a reserved sidecar path.')
        self.config, self.attempts = config, {}
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.lock_fd = os.open(self.files['lock'], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(self.lock_fd, json.dumps({'pid': os.getpid(), 'created_at': now()}).encode())
            os.fsync(self.lock_fd)
            identity = {'schema_version': 1, 'plan_sha256': plan_sha256, 'config': config,
                        'item_ids': [i.item_id for i in items], 'answer_format': answer_format,
                        'calls_per_question': config['agents'] * config['rounds'] + int(answer_format == 'code'),
                        'token_usage_kind': 'whitespace_estimate' if config['backend'] == 'mock' else 'provider_reported'}
            if resume:
                manifest = json.loads(self.files['manifest'].read_text())
                if any(fingerprint(manifest.get(k)) != fingerprint(v) for k, v in identity.items()):
                    raise ValueError('Resume differs from frozen execution identity.')
                self.manifest = manifest
                report = inspect_execution(self.output)
                needs_restart = {i for i, s in report['item_statuses'].items() if s in {'failed', 'ambiguous'}}
                if set(restart_items) != needs_restart:
                    raise ValueError(f'Explicit --restart-item required for exactly: {sorted(needs_restart)}')
                self.completed = {i for i, s in report['item_statuses'].items() if s == 'completed'}
                for event in read_rows(self.files['progress']):
                    if event['event'] == 'question_started':
                        self.attempts[event['item_id']] = event['attempt_id']
            else:
                if restart_items:
                    raise ValueError('--restart-item requires --resume.')
                if self.output.exists() or any(self.files[k].exists() for k in ('manifest', 'calls', 'progress')):
                    raise ValueError('Execution artifacts exist; use fresh output or explicit resume.')
                self.manifest = {**identity, 'execution_id': str(uuid.uuid4()), 'created_at': now()}
                with self.files['manifest'].open('x', encoding='utf-8') as handle:
                    json.dump(self.manifest, handle, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
                with self.output.open('x'):
                    pass
                self.completed = set()
            self.session_id, self.started = str(uuid.uuid4()), perf_counter()
            self.event('session_started', session_id=self.session_id)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.error_type = exc_type.__name__ if exc_type else None
        self.close()

    def close(self):
        if self.lock_fd is not None:
            try:
                if self.session_id is not None:
                    self.event('session_stopped', session_id=self.session_id, elapsed_seconds=perf_counter() - self.started,
                               outcome='failed_or_interrupted' if self.error_type else 'closed', error_type=self.error_type)
            finally:
                os.close(self.lock_fd)
                self.lock_fd = None
                self.files['lock'].unlink()

    def event(self, kind, **fields):
        append_jsonl(self.files['progress'], {'event': kind, 'execution_id': self.manifest['execution_id'],
                                             'timestamp': now(), **fields})

    def start(self, item):
        previous = self.attempts.get(item)
        attempt = str(uuid.uuid4())
        self.event('question_started', item_id=item, attempt_id=attempt, previous_attempt_id=previous)
        self.attempts[item] = attempt
        return attempt

    def commit(self, result):
        append_jsonl(self.output, result)
        self.event('question_committed', item_id=result['item_id'], attempt_id=result['attempt_id'],
                   result_sha256=fingerprint(result))
