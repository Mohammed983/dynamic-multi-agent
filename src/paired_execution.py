"""Durable paired artifacts and conservative branch reconciliation."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import errno
import json
import os
from pathlib import Path
import tempfile
import uuid
from .paired_plan import digest
from .execution import now
from .pilot import append_jsonl


def read_json(path):
    def unique(pairs):
        value = {}
        for k, v in pairs:
            if k in value:
                raise ValueError('Duplicate JSON key.')
            value[k] = v
        return value
    return json.loads(Path(path).read_text(), object_pairs_hook=unique,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON.')))


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'Incomplete final line in {path}; preserve evidence.')
    def unique(pairs):
        value = {}
        for key, v in pairs:
            if key in value:
                raise ValueError('Duplicate JSONL key.')
            value[key] = v
        return value
    rows = [json.loads(line, object_pairs_hook=unique, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSONL.'))) for line in raw.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError('Expected JSONL objects.')
    return rows


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in {errno.EINVAL, errno.ENOTSUP}:
                raise
    finally:
        os.close(fd)


def ensure_journal(path):
    path = Path(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    sync_directory(path.parent)


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        sync_directory(path.parent)
    finally:
        os.unlink(temporary)


@contextmanager
def writer(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sync_directory(root.parent)
    lock = root / 'writer.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, json.dumps({'pid': os.getpid(), 'created_at': now()}).encode())
        os.fsync(fd)
        yield
    finally:
        os.close(fd)
        lock.unlink()
        sync_directory(root)


def bind(root, name, value, resume):
    path = Path(root) / name
    if path.exists():
        if not resume or read_json(path) != value:
            raise ValueError('Existing or incompatible ' + name)
    else:
        if resume:
            raise ValueError('Missing ' + name)
        publish(path, value)


def tasks(collection, inventory):
    result = []
    for pair in collection['design']['pairs']:
        source = next(x for x in inventory['sources'] if x['item_id'] == pair['item_id'])
        identity = {**pair, 'collection_id': collection['collection_id'],
                    'inventory_id': inventory['inventory_id'], 'snapshot_id': source['snapshot_id']}
        pair_id = digest(identity)
        for side in pair['sides']:
            edges = sorted(pair['context'] + ([pair['edge']] if side == 'with' else []))
            result.append({**identity, 'pair_id': pair_id, 'side': side, 'edges': edges,
                           'task_id': digest({'pair_id': pair_id, 'side': side})})
    return result


def reconcile(root, manifest):
    root = Path(root)
    planned = {t['task_id']: t for t in manifest['tasks']}
    attempts, latest, terminals = {}, {}, {}
    for event in read_rows(root / 'progress.jsonl'):
        if event.get('execution_id') != manifest['execution_id']:
            raise ValueError('Foreign progress identity.')
        task, attempt = event.get('task_id'), event.get('attempt_id')
        if task not in planned:
            raise ValueError('Unknown branch task.')
        if event['event'] == 'attempt_started':
            if attempt in attempts or not attempt or event.get('previous_attempt_id') != latest.get(task):
                raise ValueError('Broken branch restart linkage.')
            prior = latest.get(task)
            if prior and terminals.get(prior, {}).get('event') == 'branch_committed':
                raise ValueError('Attempt supersedes committed generation.')
            attempts[attempt] = task
            latest[task] = attempt
        elif event['event'] in {'branch_failed', 'branch_committed'}:
            if attempts.get(attempt) != task or attempt in terminals:
                raise ValueError('Unmatched branch terminal.')
            terminals[attempt] = event
        else:
            raise ValueError('Unknown progress event.')
    slots, call_ids, completed, evidence = {}, set(), {}, {}
    known = dict(input_tokens=0, output_tokens=0, total_tokens=0)
    unknown = 0
    synthesis = bool(manifest.get('include_synthesis'))
    expected = manifest['agents'] + (1 if synthesis else 0)
    for event in read_rows(root / 'calls.jsonl'):
        task, attempt, index = event.get('task_id'), event.get('attempt_id'), event.get('call_index')
        if attempts.get(attempt) != task or event.get('execution_id') != manifest['execution_id']:
            raise ValueError('Foreign call identity.')
        t = planned[task]
        if any(event.get(k) != t[k] for k in ('pair_id', 'item_id', 'snapshot_id', 'side', 'edges')):
            raise ValueError('Call task binding mismatch.')
        if type(index) is not int or not 0 <= index < expected:
            raise ValueError('Invalid continuation slot.')
        if synthesis and index == manifest['agents']:
            if event.get('stage') != 'synthesis' or event.get('round') is not None or event.get('agent_id') is not None:
                raise ValueError('Invalid continuation synthesis slot.')
        elif event.get('round') != 2 or event.get('agent_id') != index or event.get('stage') != 'reasoning':
            raise ValueError('Invalid continuation slot.')
        key = (attempt, index)
        if event['event'] == 'request_started':
            if key in slots or event['call_id'] in call_ids:
                raise ValueError('Repeated request start.')
            call_ids.add(event['call_id'])
            slots[key] = event
        elif event['event'] in {'call_completed', 'call_failed'}:
            start = slots.get(key)
            if not start or start['event'] != 'request_started' or any(event.get(k) != v for k, v in start.items() if k not in {'event', 'timestamp'}):
                raise ValueError('Unmatched call outcome.')
            slots[key] = event
            if event['event'] == 'call_completed':
                completed.setdefault(attempt, set()).add(index)
                evidence[key] = event
                c = event['completion']
                usage = {'input_tokens': c['input_tokens'], 'output_tokens': c['output_tokens'],
                         'total_tokens': c['input_tokens'] + c['output_tokens']}
            else:
                raw = event.get('usage')
                usage = None if raw is None else {'input_tokens': raw['prompt_token_count'],
                    'output_tokens': raw['candidates_token_count'] + raw.get('thoughts_token_count', 0),
                    'total_tokens': raw['total_token_count']}
            if usage is None:
                unknown += 1
            else:
                if any(type(v) is not int or v < 0 for v in usage.values()):
                    raise ValueError('Invalid usage.')
                for k in known:
                    known[k] += usage[k]
        else:
            raise ValueError('Unknown call event.')
    unresolved = sum(e['event'] == 'request_started' for e in slots.values())
    results, states = {}, {}
    branch_dir = root / 'branches'
    if branch_dir.exists() and any(p.name not in {k + '.json' for k in planned} for p in branch_dir.iterdir() if not p.name.startswith('.')):
        raise ValueError('Foreign branch artifact.')
    expected_slots = set(range(expected))
    for task in planned:
        path = branch_dir / (task + '.json')
        attempt = latest.get(task)
        terminal = terminals.get(attempt, {})
        if path.exists():
            result = read_json(path)
            if result.get('task_id') != task or result.get('attempt_id') != attempt or result.get('task') != planned[task] or completed.get(attempt) != expected_slots:
                raise ValueError('Branch result lacks matching complete evidence.')
            if terminal and (terminal['event'] != 'branch_committed' or terminal['result_digest'] != digest(result)):
                raise ValueError('Conflicting branch commit.')
            results[task] = result
            states[task] = 'completed'
        elif terminal.get('event') == 'branch_committed':
            raise ValueError('Committed result missing.')
        else:
            states[task] = 'not_started' if attempt is None else ('failed' if terminal.get('event') == 'branch_failed' else 'ambiguous')
    return dict(states=states, results=results, latest=latest, terminals=terminals, evidence=evidence,
                known_tokens=known, unknown_usage_attempts=unknown + unresolved,
                attempted_calls=len(slots), unresolved_request_starts=unresolved)


def execute(root, manifest, snapshot_for, backend_factory, *, resume=False, restart=(), locked=False):
    """Validate all recovery choices before constructing a provider."""
    from .code_journal import ContinuationJournalBackend
    from .runner import continue_question
    with (nullcontext() if locked else writer(root)):
        bind(root, 'execution.json', manifest, resume)
        for name in ('calls.jsonl', 'progress.jsonl', 'sessions.jsonl'):
            ensure_journal(Path(root) / name)
        report = reconcile(root, manifest)
        needed = {k for k, s in report['states'].items() if s in {'failed', 'ambiguous'}}
        if len(set(restart)) != len(restart) or set(restart) != needed or (restart and not resume):
            raise ValueError(f'Explicit --restart-branch required for exactly {sorted(needed)}')
        for task, result in report['results'].items():
            if result['attempt_id'] not in report['terminals']:
                append_jsonl(Path(root) / 'progress.jsonl', dict(event='branch_committed', execution_id=manifest['execution_id'],
                    task_id=task, attempt_id=result['attempt_id'], result_digest=digest(result), timestamp=now()))
        pending = [t for t in manifest['tasks'] if report['states'][t['task_id']] != 'completed']
        if not pending:
            return
        backend = backend_factory()
        try:
            from .snapshots import backend_descriptor
            descriptor = backend_descriptor(backend)
            append_jsonl(Path(root) / 'sessions.jsonl', dict(session_id=str(uuid.uuid4()), timestamp=now(), backend=descriptor))
            for t in pending:
                task, attempt = t['task_id'], str(uuid.uuid4())
                base = dict(execution_id=manifest['execution_id'], task_id=task, attempt_id=attempt)
                append_jsonl(Path(root) / 'progress.jsonl', dict(**base, event='attempt_started',
                    previous_attempt_id=report['latest'].get(task), timestamp=now()))
                journal = ContinuationJournalBackend(backend, Path(root) / 'calls.jsonl', **base,
                    pair_id=t['pair_id'], item_id=t['item_id'], snapshot_id=t['snapshot_id'], side=t['side'],
                    edges=t['edges'], completed_round=1, agents=manifest['agents'],
                    include_synthesis=bool(manifest.get('include_synthesis')))
                try:
                    result = continue_question(snapshot_for(t), journal, 1, topology='static_sparse', sparse_edges=t['edges'])
                    journal.validate_completion()
                except BaseException as exc:
                    append_jsonl(Path(root) / 'progress.jsonl', dict(**base, event='branch_failed', error_type=type(exc).__name__, timestamp=now()))
                    raise
                artifact = dict(**base, task=t, result=result)
                publish(Path(root) / 'branches' / (task + '.json'), artifact)
                append_jsonl(Path(root) / 'progress.jsonl', dict(**base, event='branch_committed', result_digest=digest(artifact), timestamp=now()))
        finally:
            if hasattr(backend, 'close'):
                backend.close()
