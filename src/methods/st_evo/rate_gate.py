"""Process-shared rate reservations for fresh ST-EVO plans; no provider access."""
from contextlib import contextmanager
from functools import lru_cache
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import time
import uuid

from ...arithmetic_data import digest, object_hash
from ... import single_agent_poc as poc


def policy(state_path):
    shared = poc.ROOT/'configs/openai_rate_limits.json'
    tokenizer = poc.ROOT/'configs/st_evo_tokenizer.json'
    data = json.loads(shared.read_text())
    budget = data['per_instance_planning_budget']
    state_path = Path(state_path).resolve()
    if not state_path.is_absolute():
        raise ValueError('Rate state must be absolute.')
    result = dict(schema_version=2, window_basis='actual_dispatch', model=data['model'], requests_per_minute=budget['requests_per_minute'],
                  tokens_per_minute=budget['reserved_tokens_per_minute'],
                  minimum_gap=budget['request_only_minimum_start_gap_seconds'],
                  state_path=str(state_path), stop_path=str(state_path.parent/'STOP_REQUESTED.json'),
                  shared_policy_path=str(shared), shared_policy_sha256=digest(shared),
                  tokenizer_path=str(tokenizer), tokenizer_sha256=digest(tokenizer))
    validate_policy(result)
    return result


def validate_policy(value):
    # Legacy manifests remain readable; dispatch requires a fresh v2 plan.
    if (value['schema_version'] not in (1, 2) or
            (value['schema_version'] == 2 and value.get('window_basis') != 'actual_dispatch') or
            value['model'] != 'gpt-4o-mini-2024-07-18' or
            value['requests_per_minute'] != 500 or value['tokens_per_minute'] != 200000 or
            value['minimum_gap'] != .12 or not Path(value['state_path']).is_absolute() or
            digest(Path(value['shared_policy_path'])) != value['shared_policy_sha256'] or
            digest(Path(value['tokenizer_path'])) != value['tokenizer_sha256']):
        raise ValueError('Shared rate policy identity changed.')
    spec = json.loads(Path(value['tokenizer_path']).read_text())
    if spec['version'] != importlib.metadata.version('tiktoken') or spec['encoding'] != 'o200k_base':
        raise ValueError('Pinned tokenizer version changed.')
    if len(spec['files']) != 1 or any(digest(Path(spec['cache_dir'])/name) != sha for name, sha in spec['files'].items()):
        raise ValueError('Checked local tokenizer asset missing or changed.')


@lru_cache(maxsize=4)
def _encoder(tokenizer_path, expected):
    spec = json.loads(Path(tokenizer_path).read_text())
    if digest(Path(tokenizer_path)) != expected:
        raise ValueError('Tokenizer lock changed.')
    os.environ['TIKTOKEN_CACHE_DIR'] = spec['cache_dir']
    import tiktoken
    return tiktoken.get_encoding(spec['encoding'])


def prompt_bound(value, request):
    encoder = _encoder(value['tokenizer_path'], value['tokenizer_sha256'])
    # Public text-only messages, plus conservative protocol framing allowance.
    return 256 + sum(64 + len(encoder.encode(m['role'], disallowed_special=())) +
                     len(encoder.encode(m['content'], disallowed_special=())) for m in request.messages)


@contextmanager
def _locked(value):
    path = Path(value['state_path'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = object_hash(value)
        state = json.loads(path.read_text()) if path.exists() else dict(policy_sha256=expected, leases=[])
        if state.get('policy_sha256') != expected or not isinstance(state.get('leases'), list):
            raise RuntimeError('Invalid shared rate reservation state.')
        yield state
        temp = path.with_suffix('.tmp')
        with temp.open('w') as handle:
            json.dump(state, handle, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)


def admit(value, request, max_output_tokens, plan_id, slot, guard, *, clock=time.time, sleep=time.sleep):
    if value.get('schema_version') != 2 or value.get('window_basis') != 'actual_dispatch':
        raise RuntimeError('Legacy admission-clock rate policy requires a fresh plan before dispatch.')
    bound = prompt_bound(value, request)
    reserved = bound + max_output_tokens
    if reserved > value['tokens_per_minute']:
        raise RuntimeError('Single request exceeds shared token-rate allowance.')
    while True:
        guard()
        if Path(value['stop_path']).exists():
            raise RuntimeError('Operator stop marker present; no further dispatch.')
        with _locked(value) as state:
            now = clock()
            if state['leases'] and now < state['leases'][-1]['started']:
                raise RuntimeError('Clock moved backwards; shared admission stopped.')
            # Admission can precede actual dispatch by ledger/authorization work.
            # Pending calls never expire. Completed calls expire from dispatch,
            # while cancelled pre-dispatch admissions consume no provider quota.
            active = [x for x in state['leases'] if x['completed'] is None or
                      (x['dispatched_at'] is not None and now-x['dispatched_at'] < 60)]
            gap = value['minimum_gap'] - (now-state['leases'][-1]['started']) if state['leases'] else 0
            if (gap <= 0 and len(active) < value['requests_per_minute'] and
                    reserved + sum(x['reserved_tokens'] for x in active) <= value['tokens_per_minute']):
                lease = dict(id=uuid.uuid4().hex, started=now, completed=None, dispatched_at=None, reserved_tokens=reserved,
                             prompt_bound=bound, plan_id=plan_id, slot=slot)
                state['leases'].append(lease)
                return lease
        sleep(min(1., max(.01, gap)) if gap > 0 else 1.)


def complete(value, lease_id, *, dispatched_at, clock=time.time):
    with _locked(value) as state:
        matches = [x for x in state['leases'] if x['id'] == lease_id]
        if len(matches) != 1 or matches[0]['completed'] is not None:
            raise RuntimeError('Unknown or duplicate completed rate lease.')
        lease = matches[0]
        now = clock()
        if dispatched_at is not None and not lease['started'] <= dispatched_at <= now:
            raise RuntimeError('Actual dispatch time outside rate lease lifetime.')
        lease['dispatched_at'] = dispatched_at
        lease['cancelled_before_dispatch'] = dispatched_at is None
        lease['completed'] = now
