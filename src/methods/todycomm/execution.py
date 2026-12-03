"""Method-owned offline journal. No live API path, implicit replay, or stale lock cleanup."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import uuid

from .schemas import canonical, fingerprint, integer, finite

RATES = {'input': 150, 'cached_input': 75, 'output': 600}


def valid_usage(usage):
    return (isinstance(usage, dict) and set(usage) ==
            {'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens'} and
            all(type(v) is int and v >= 0 for v in usage.values()) and
            usage['input_tokens'] + usage['output_tokens'] == usage['total_tokens'] and
            usage['cached_input_tokens'] <= usage['input_tokens'])


def cost(usage, rates):
    if not valid_usage(usage):
        raise ValueError('Unknown or invalid usage must not be priced as zero.')
    return ((usage['input_tokens'] - usage['cached_input_tokens']) * rates['input'] +
            usage['cached_input_tokens'] * rates['cached_input'] + usage['output_tokens'] * rates['output'])


def read_events(root):
    path = Path(root) / 'events.jsonl'
    raw = path.read_bytes()
    if not raw or not raw.endswith(b'\n'):
        raise ValueError('Empty/incomplete journal; preserve evidence.')
    events, previous = [], None
    for line in raw.splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or row.get('previous_hash') != previous:
            raise ValueError('Broken journal chain.')
        content = {k: v for k, v in row.items() if k != 'hash'}
        if fingerprint(content) != row.get('hash'):
            raise ValueError('Journal event hash mismatch.')
        previous = row['hash']
        events.append(row)
    return events


def inspect(root):
    events = read_events(root)
    header = events[0]
    if header.get('event') != 'header' or header.get('schema_version') != 1 or header.get('simulated') is not True:
        raise ValueError('Expected an offline TodyComm journal.')
    rates = header['rates']
    if set(rates) != set(RATES) or any(type(v) is not int or v <= 0 for v in rates.values()) or rates['cached_input'] > rates['input']:
        raise ValueError('Invalid journal rates.')
    integer(header['budget_nano_usd'], 'budget_nano_usd', 1)
    integer(header['max_calls'], 'max_calls', 1)
    calls, episodes, known, tokens, unknown, unsafe = {}, {}, 0, dict(input_tokens=0, output_tokens=0, cached_input_tokens=0), 0, False
    for row in events[1:]:
        kind = row.get('event')
        if kind == 'reserved':
            if row['call_id'] in calls:
                raise ValueError('Repeated call reservation.')
            integer(row['reservation_nano_usd'], 'reservation', 1)
            integer(row['input_token_bound'], 'input token bound', 1)
            integer(row['max_output_tokens'], 'max output tokens', 1)
            if (fingerprint(row['prompt']) != row['prompt_sha256'] or
                    row['input_token_bound'] != len(row['prompt'].encode('utf-8')) + 1024 or
                    row['reservation_nano_usd'] != row['input_token_bound'] * rates['input'] + row['max_output_tokens'] * rates['output']):
                raise ValueError('Request reservation/prompt identity mismatch.')
            calls[row['call_id']] = {'reservation': row, 'state': 'reserved'}
        elif kind in {'request_started', 'response', 'request_failed'}:
            call = calls.get(row['call_id'])
            expected = 'reserved' if kind == 'request_started' else 'request_started'
            if call is None or call['state'] != expected:
                raise ValueError('Unmatched request event.')
            call['state'] = kind
            if kind != 'request_started':
                call['terminal'] = row
                if kind == 'response':
                    completion = row['completion']
                    if set(completion) != {'text', 'input_tokens', 'output_tokens', 'latency'} or not isinstance(completion['text'], str):
                        raise ValueError('Invalid committed completion.')
                    finite(completion['latency'], 'latency', 0)
                    if valid_usage(row.get('usage')) and (completion['input_tokens'] != row['usage']['input_tokens'] or
                                                         completion['output_tokens'] != row['usage']['output_tokens']):
                        unsafe = True
        elif kind == 'episode_committed':
            key = row['result']['task']['key']
            if key in episodes:
                raise ValueError('Duplicate committed episode.')
            ids = row['call_ids']
            if (len(ids) != len(set(ids)) or any(i not in calls or calls[i]['state'] != 'response' or
                    calls[i]['reservation']['context']['task_key'] != key for i in ids) or
                    len(ids) != row['result']['logical_calls'] or
                    set(ids) != {i for i, c in calls.items() if c['reservation']['context']['task_key'] == key} or
                    row['result'].get('simulated') is not True or row['result'].get('physical_api_attempts') != 0):
                raise ValueError('Episode lacks committed call evidence.')
            episodes[key] = row['result']
        else:
            raise ValueError('Unknown journal event.')
    unresolved = 0
    for call in calls.values():
        terminal = call.get('terminal', {})
        usage = terminal.get('usage')
        if valid_usage(usage):
            amount = cost(usage, rates)
            known += amount
            for key in tokens:
                tokens[key] += usage[key]
            reserved = call['reservation']
            if (amount > reserved['reservation_nano_usd'] or usage['input_tokens'] > reserved['input_token_bound'] or
                    usage['output_tokens'] > reserved['max_output_tokens']):
                unsafe = True
        else:
            unresolved += call['reservation']['reservation_nano_usd']
            unknown += 1
        if terminal.get('model_mismatch') or call['state'] != 'response':
            unsafe = True
    dispatched = sum(c['state'] != 'reserved' for c in calls.values())
    if len(calls) > header['max_calls'] or known + unresolved > header['budget_nano_usd']:
        unsafe = True
    return dict(identity=header['identity'], simulated=True, physical_api_attempts=0,
                simulated_dispatches=dispatched, reserved_calls=len(calls),
                completed_calls=sum(c['state'] == 'response' for c in calls.values()),
                failed_calls=sum(c['state'] == 'request_failed' for c in calls.values()),
                ambiguous_calls=sum(c['state'] == 'request_started' for c in calls.values()),
                unknown_usage_calls=unknown, known_tokens=tokens,
                known_cost_nano_usd=known, unresolved_reservation_nano_usd=unresolved,
                remaining_nano_usd=header['budget_nano_usd'] - known - unresolved,
                cost_kind='synthetic_pricing_estimate', unsafe_to_continue=unsafe,
                episodes=episodes, max_calls=header['max_calls'], rates=rates,
                last_hash=events[-1]['hash'])


@contextmanager
def writer(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'writer.lock'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


class Journal:
    """Use only inside writer(). Existing journals are read-only: no automatic replay."""
    def __init__(self, root, identity, *, budget_nano_usd, max_calls, rates=None):
        self.root = Path(root)
        if not (self.root / 'writer.lock').exists():
            raise ValueError('Acquire the exclusive journal writer first.')
        self.path = self.root / 'events.jsonl'
        if self.path.exists():
            raise ValueError('Journal exists; inspect/score offline instead of replaying generation.')
        integer(budget_nano_usd, 'budget_nano_usd', 1)
        integer(max_calls, 'max_calls', 1)
        rates = dict(RATES if rates is None else rates)
        if set(rates) != set(RATES) or any(type(v) is not int or v <= 0 for v in rates.values()) or rates['cached_input'] > rates['input']:
            raise ValueError('Invalid token rates.')
        self.last_hash = None
        self.call_ids = []
        self.append('header', schema_version=1, identity=identity, simulated=True,
                    budget_nano_usd=budget_nano_usd, max_calls=max_calls, rates=rates)

    def append(self, kind, **fields):
        row = dict(event=kind, previous_hash=self.last_hash, **fields)
        row['hash'] = fingerprint(row)
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(canonical(row) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        self.last_hash = row['hash']

    def call(self, backend, prompt, *, context, max_output_tokens):
        if getattr(backend, 'simulated', None) is not True:
            raise ValueError('Live TodyComm dispatch is blocked; only explicit offline backends are accepted.')
        state = inspect(self.root)
        if state['unsafe_to_continue'] or state['unknown_usage_calls']:
            raise ValueError('Unresolved call evidence blocks further dispatch.')
        if state['reserved_calls'] >= state['max_calls']:
            raise ValueError('Call cap reached before dispatch.')
        bound = len(prompt.encode('utf-8')) + 1024
        integer(max_output_tokens, 'max_output_tokens', 1)
        reservation = bound * state['rates']['input'] + max_output_tokens * state['rates']['output']
        if reservation > state['remaining_nano_usd']:
            raise ValueError('Budget cap reached before dispatch.')
        call_id = str(uuid.uuid4())
        self.append('reserved', call_id=call_id, context=context, prompt=prompt,
                    prompt_sha256=fingerprint(prompt), input_token_bound=bound,
                    max_output_tokens=max_output_tokens, reservation_nano_usd=reservation)
        self.append('request_started', call_id=call_id)
        self.call_ids.append(call_id)
        # Each fixture invocation must publish fresh detached metadata. Clear it
        # before dispatch so a failed call cannot inherit a previous call's usage.
        if hasattr(backend, 'last_response'):
            backend.last_response = None
        try:
            completion = backend.generate(prompt)
        except BaseException:
            metadata = getattr(backend, 'last_response', None) or {}
            self.append('request_failed', call_id=call_id, usage=metadata.get('usage'), category='offline_backend_failure')
            raise RuntimeError('Offline generation failed; inspect preserved evidence. No automatic retry.') from None
        metadata = getattr(backend, 'last_response', None) or {}
        # Write returned data before usage validation. This answer must not be
        # replaced by another generation when inspection/scoring fails.
        self.append('response', call_id=call_id, completion=asdict(completion),
                    usage=metadata.get('usage'), finish_reason=metadata.get('finish_reason'),
                    refusal=bool(metadata.get('refusal')), returned_model=metadata.get('returned_model'),
                    model_mismatch=metadata.get('returned_model') != backend.model)
        after = inspect(self.root)
        if after['unsafe_to_continue'] or after['unknown_usage_calls']:
            raise RuntimeError('Response preserved; usage/model evidence blocks further generation.')
        return completion, metadata, call_id

    def commit(self, result, call_ids):
        if inspect(self.root)['unsafe_to_continue']:
            raise ValueError('Cannot commit an unsafe episode.')
        self.append('episode_committed', result=result, call_ids=list(call_ids))
