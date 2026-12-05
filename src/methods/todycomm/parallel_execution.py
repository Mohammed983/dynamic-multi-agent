"""Bounded concurrent independent episodes over one durable accounting journal.

Within-question DAG calls remain sequential. Only complete independent episodes
overlap, and an optimizer update waits for the ordered batch to finish.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import threading
import time
import uuid

from ...arithmetic_data import object_hash
from ...method_protocol import MethodCompletion, validate_completion, validate_usage
from .cached_ledger import CachedAccountingLedger
from .schemas import integer


class LockedEncoder:
    def __init__(self, encoder):
        self.encoder = encoder
        self.dimension, self.identity = encoder.dimension, encoder.identity
        self.lock = threading.Lock()

    def encode(self, texts):
        with self.lock:
            return self.encoder.encode(texts)


class WorkerBackends:
    """Separate SDK state and response/usage capture for each worker thread."""
    def __init__(self, factory, *, simulated):
        self.factory, self.simulated = factory, simulated
        self.local = threading.local()
        self.lock, self.instances = threading.Lock(), []

    def current(self):
        if not hasattr(self.local, 'backend'):
            backend = self.factory()
            if getattr(backend, 'simulated', None) is not self.simulated:
                raise ValueError('Worker backend evidence class mismatch.')
            self.local.backend = backend
            with self.lock:
                self.instances.append(backend)
        return self.local.backend

    @property
    def last_response(self):
        return getattr(self.current(), 'last_response', None)

    @last_response.setter
    def last_response(self, value):
        self.current().last_response = value

    def generate_request(self, request):
        return self.current().generate_request(request)

    def close(self):
        for backend in self.instances:
            if hasattr(backend, 'close'):
                backend.close()


def ordered_collect(items, function, *, workers, stop, executor=None):
    """Preserve the scientific batch order, including on exception/recovery."""
    if workers == 1:
        return [function(item) for item in items]
    owned = executor is None
    executor = executor or ThreadPoolExecutor(max_workers=workers, thread_name_prefix='todycomm-episode')
    futures = []
    try:
        futures = [executor.submit(function, item) for item in items]
        return [future.result() for future in futures]
    except BaseException:
        stop()
        for future in futures:
            future.cancel()
        for future in futures:
            try:
                future.result()
            except BaseException:
                pass
        raise
    finally:
        # Running requests finish and commit. Cancellation never erases a charge.
        if owned:
            executor.shutdown(wait=True, cancel_futures=True)


class ConcurrentLedger(CachedAccountingLedger):
    """Atomic budget/rate admission; network I/O never holds the journal lock.

Loading rejects unresolved dispatches. Only this process's explicitly tracked
in-flight attempts may coexist; any new ambiguity prevents further admission.
The old failed records and their complete monetary reservations are retained.
"""
    concurrent_rollouts = True

    def __init__(self, root, identity, config, *, max_calls, workers, scheduling,
                 epoch_identity, acknowledged_failures=(), replacement=None, replacements=(),
                 guard=lambda: None, clock=None):
        integer(workers, 'workers', 1)
        if workers > 3:
            raise ValueError('At most three concurrent rollout workers are supported.')
        integer(max_calls, 'max_calls', 1)
        self.workers, self.max_calls = workers, max_calls
        self.scheduling, self.epoch_identity = dict(scheduling), epoch_identity
        if not isinstance(epoch_identity, str) or not epoch_identity:
            raise ValueError('A nonempty frozen execution identity is required.')
        gap=self.scheduling.get('minimum_start_gap_seconds')
        if type(gap) not in (int,float) or not 0 <= gap <= 60:
            raise ValueError('Invalid dispatch-start gap.')
        for key in ('requests_per_minute', 'reserved_tokens_per_minute'):
            integer(self.scheduling[key], key, 1)
        self.guard, self.clock = guard, clock or time.time
        self.acknowledged = tuple(acknowledged_failures)
        allowed = tuple(replacements) + ((replacement,) if replacement is not None else ())
        self.replacements = {f['slot']: f for f in allowed}
        if len(self.replacements) != len(allowed) or any(f not in self.acknowledged for f in allowed):
            raise ValueError('Replacement list must name distinct retained failures.')
        self.condition = threading.Condition(threading.RLock())
        self.halted = threading.Event()
        self.inflight, self.slot_inflight = set(), {}
        self.starts = deque()
        self.last_start = None
        super().__init__(root, identity, config)
        state = self.inspect()
        allowed = {f['attempt'] for f in self.acknowledged}
        if (any(a['status'] != 'response' and key not in allowed
                for key, a in state['attempts'].items())
                or state['blocking_unknown_usage_attempts'] or state['bound_violations']
                or state['model_errors']):
            raise ValueError('Unresolved or unapproved prior attempt blocks concurrent loading.')
        now = self.clock()
        for event in self.events:
            if event['event'] == 'dispatched':
                self.last_start = event['time']
                if event['time'] > now - 60:
                    row = state['attempts'][event['attempt']]['start']
                    tokens = event.get('reserved_rate_tokens', row['input_bound'] + config['max_output_tokens'])
                    self.starts.append((event['time'], tokens, event['attempt']))

    def inspect(self):
        with self.condition:
            state = dict(super().inspect())
            for failure in self.acknowledged:
                row = state['attempts'].get(failure['attempt'])
                if (row is None or row['status'] != 'failed' or row['outcome'].get('usage') is not None
                        or row['outcome']['sha256'] != failure['failed_event_sha256']
                        or row['start']['slot'] != failure['slot']
                        or row['start']['request_sha256'] != failure['request_sha256']
                        or row['start']['reservation'] != failure['retained_reservation_nano_usd']):
                    raise ValueError('A retained unknown-charge disposition changed.')
            state['blocking_unknown_usage_attempts'] -= len(self.acknowledged)
            return state

    def append(self, kind, **data):
        with self.condition:
            if 'request' in data:
                # Cache and full disk replay use the same JSON-native shape.
                data['request'] = json.loads(json.dumps(data['request']))
            return super().append(kind, **data)

    def stop_new_calls(self):
        with self.condition:
            self.halted.set()
            self.condition.notify_all()

    def _delay(self, tokens):
        now = self.clock()
        if self.last_start is not None and self.last_start > now + 1e-6:
            raise RuntimeError('Clock moved behind a durable dispatch.')
        cfg = self.scheduling
        if tokens > cfg['reserved_tokens_per_minute']:
            raise RuntimeError('One request exceeds the shared instance token allocation.')
        self.starts = deque(s for s in self.starts if s[0] > now - 60 or s[2] in self.inflight)
        wait = max(0., self.last_start + cfg['minimum_start_gap_seconds'] - now) if self.last_start is not None else 0.
        count, used = len(self.starts), sum(s[1] for s in self.starts)
        if count < cfg['requests_per_minute'] and used + tokens <= cfg['reserved_tokens_per_minute']:
            return wait
        # Pending requests remain reserved even beyond 60 seconds. Their durable
        # completion notifies waiters; a response cannot be blocked by rate sleep.
        for at, size, attempt in self.starts:
            if attempt in self.inflight:
                continue
            count -= 1
            used -= size
            if count < cfg['requests_per_minute'] and used + tokens <= cfg['reserved_tokens_per_minute']:
                return max(wait, at + 60 - now)
        return max(wait, .25)

    def call(self, slot, request, backend, *, restart=False, pacing=None):
        hashed = object_hash(asdict(request))
        bound = sum(len(m['content'].encode()) + len(m['role'].encode()) for m in request.messages) + 1024
        tokens = bound + self.config['max_output_tokens']
        price = self.config['pricing']
        maximum = bound * price['input_nano_usd_per_token'] + self.config['max_output_tokens'] * price['output_nano_usd_per_token']
        with self.condition:
            while True:
                state = self.inspect()
                if slot in state['responses']:
                    response = state['responses'][slot]
                    if state['attempts'][response['attempt']]['start']['request_sha256'] != hashed:
                        raise ValueError('Replay prompt differs from committed call.')
                    result = MethodCompletion(**response['completion'])
                    self._check_result(result)
                    return result
                if slot in self.slot_inflight:
                    start = state['attempts'][self.slot_inflight[slot]]['start']
                    if start['request_sha256'] != hashed:
                        self.stop_new_calls()
                        raise ValueError('Concurrent request differs for the same slot.')
                    self.condition.wait(.25)
                    continue
                try:
                    self.guard()
                    if (self.halted.is_set() or state['bound_violations'] or state['model_errors']
                            or state['blocking_unknown_usage_attempts'] != len(self.inflight)
                            or state['unknown_usage_attempts'] != len(self.acknowledged) + len(self.inflight)):
                        raise RuntimeError('Unapproved ambiguity or stop blocks new concurrent dispatch.')
                    if tokens > self.config['context_token_limit']:
                        raise RuntimeError('Workflow context bound exceeded; no dispatch.')
                    if backend is None:
                        raise RuntimeError('No backend for an uncommitted slot.')
                    parent = state['latest'].get(slot)
                    if parent:
                        f = self.replacements.get(slot)
                        if (f is None or parent != f['attempt'] or slot != f['slot']
                                or hashed != f['request_sha256']):
                            raise RuntimeError('No exact failed-slot replacement is authorized.')
                    if len(state['attempts']) >= self.max_calls:
                        raise RuntimeError('Physical-attempt cap reached before dispatch.')
                    if state['known_cost_nano_usd'] + state['reserved_exposure_nano_usd'] + maximum > self.config['budget_nano_usd']:
                        raise RuntimeError('Workflow budget exhausted before dispatch.')
                    delay = self._delay(tokens)
                    if len(self.inflight) >= self.workers or delay > 0:
                        self.condition.wait(min(max(delay, .001), .25))
                        continue
                    attempt = uuid.uuid4().hex
                    self.append('reserved', slot=slot, attempt=attempt, parent=parent,
                                request_sha256=hashed, input_bound=bound, reservation=maximum,
                                request=asdict(request))
                    now = self.clock()
                    self.append('dispatched', slot=slot, attempt=attempt, time=now,
                                execution_epoch=self.epoch_identity, reserved_rate_tokens=tokens)
                    self.starts.append((now, tokens, attempt))
                    self.last_start = now
                    self.inflight.add(attempt)
                    self.slot_inflight[slot] = attempt
                    break
                except BaseException:
                    self.stop_new_calls()
                    raise
        try:
            if hasattr(backend, 'last_response'):
                backend.last_response = None
            result = validate_completion(backend.generate_request(request))
        except Exception as exc:
            last = getattr(backend, 'last_response', None) or {}
            usage = last.get('usage') if validate_usage(last.get('usage')) else None
            details = dict(error_type=type(exc).__name__)
            status = getattr(exc, 'status_code', getattr(exc, 'status', None))
            if type(status) is int and 100 <= status <= 599:
                details['http_status'] = status
            category = getattr(exc, 'category', None)
            if category in {'insufficient_credits', 'authentication', 'quota_or_rate_limit',
                            'invalid_request_or_unavailable_model', 'provider_error', 'connection_or_timeout'}:
                details['provider_error_category'] = category
            with self.condition:
                self.append('failed', slot=slot, attempt=attempt, usage=usage,
                            category='provider_or_protocol_error', **details)
                self.stop_new_calls()
            raise RuntimeError('Workflow request failed; paid evidence preserved for explicit review.') from None
        except BaseException:
            self.stop_new_calls()
            raise
        else:
            with self.condition:
                self.append('response', slot=slot, attempt=attempt, completion=asdict(result))
                self.inflight.discard(attempt)
                self.slot_inflight.pop(slot, None)
                try:
                    if self.inspect()['bound_violations']:
                        raise RuntimeError('Provider token-bound violation; response preserved.')
                    self._check_result(result)
                except BaseException:
                    self.stop_new_calls()
                    raise
                self.condition.notify_all()
            return result
        finally:
            with self.condition:
                self.inflight.discard(attempt)
                self.slot_inflight.pop(slot, None)
                self.condition.notify_all()
