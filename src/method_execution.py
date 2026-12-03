"""Versioned workflow call ledger with conservative reservations and replay.

Each workflow owns its immutable plan. This additive ledger does not reinterpret
the historical POC, paired, or whole-question execution schemas.
"""
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import uuid

from .arithmetic_data import object_hash
from .execution import read_rows
from .method_protocol import MethodCompletion, validate_completion, validate_usage


@contextmanager
def writer(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'writer.lock'
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink()


class Ledger:
    def __init__(self, root, identity, config, *, allow_abandoned=False):
        if type(allow_abandoned) is not bool:
            raise ValueError("Invalid explicit abandonment policy.")
        self.allow_abandoned = allow_abandoned
        self.root, self.identity, self.config = Path(root), identity, config
        self.path = self.root / 'calls.jsonl'
        self.events = read_rows(self.path)
        previous = None
        for event in self.events:
            unsigned = {k: v for k, v in event.items() if k != 'sha256'}
            if (event.get('identity') != identity or event.get('previous') != previous or
                    event.get('sha256') != object_hash(unsigned)):
                raise ValueError('Workflow journal identity/hash chain mismatch.')
            previous = event['sha256']
        self.inspect()

    def append(self, kind, **data):
        event = dict(identity=self.identity, event=kind, previous=self.events[-1]['sha256'] if self.events else None,
                     **data)
        event['sha256'] = object_hash(event)
        self.root.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        self.events.append(event)
        return event

    def cost(self, usage):
        if not validate_usage(usage):
            raise ValueError('Invalid provider token usage.')
        p = self.config['pricing']
        return ((usage['input_tokens'] - usage['cached_input_tokens']) * p['input_nano_usd_per_token'] +
                usage['cached_input_tokens'] * p['cached_input_nano_usd_per_token'] +
                usage['output_tokens'] * p['output_nano_usd_per_token'])

    def inspect(self):
        attempts, latest, completed = {}, {}, {}
        for e in self.events:
            kind, attempt, slot = e['event'], e.get('attempt'), e.get('slot')
            if kind == 'reserved':
                if (not attempt or attempt in attempts or not isinstance(slot, str) or
                        type(e.get('reservation')) is not int or e['reservation'] < 0 or
                        type(e.get('input_bound')) is not int or e['input_bound'] < 0 or
                        e.get('parent') != latest.get(slot) or slot in completed):
                    raise ValueError('Invalid or duplicate workflow reservation.')
                if slot in latest and attempts[latest[slot]]['status'] not in {'failed', 'abandoned'}:
                    raise ValueError('Cannot retry an unresolved workflow dispatch.')
                attempts[attempt] = dict(start=e, status='reserved')
                latest[slot] = attempt
            elif kind in {'dispatched', 'response', 'failed', 'abandoned'}:
                if attempt not in attempts or attempts[attempt]['start']['slot'] != slot:
                    raise ValueError('Unmatched workflow call event.')
                a = attempts[attempt]
                if kind == 'dispatched':
                    if a['status'] != 'reserved':
                        raise ValueError('Duplicate workflow dispatch.')
                else:
                    retiring_failed_unknown = (kind == 'abandoned' and a['status'] == 'failed'
                                               and a['outcome'].get('usage') is None)
                    if a['status'] != 'dispatched' and not retiring_failed_unknown:
                        raise ValueError('Unmatched workflow call outcome.')
                    if retiring_failed_unknown and e.get('prior_failure_sha256') != a['outcome']['sha256']:
                        raise ValueError('Unknown-failure disposition lacks its original failure binding.')
                    if kind == 'abandoned':
                        fields = ('evidence_sha256', 'authorization_sha256')
                        if (not self.allow_abandoned or e.get('usage') is not None
                                or not isinstance(e.get('reason'), str) or not e['reason'].strip()
                                or any(not isinstance(e.get(k), str) or len(e[k]) != 64
                                       or any(c not in '0123456789abcdef' for c in e[k]) for k in fields)):
                            raise ValueError('Unapproved or invalid ambiguous-dispatch abandonment.')
                    if kind == 'response':
                        result = validate_completion(MethodCompletion(**e['completion']))
                        if slot in completed:
                            raise ValueError('Duplicate committed workflow response.')
                        completed[slot] = e
                    a['outcome'] = e
                a['status'] = kind
            else:
                raise ValueError('Unknown workflow event.')
        known = held = physical = unknown = blocking_unknown = 0
        tokens = dict(input_tokens=0, output_tokens=0, total_tokens=0, cached_input_tokens=0)
        violations, model_errors = [], []
        for a in attempts.values():
            physical += a['status'] != 'reserved'
            outcome = a.get('outcome', {})
            if a['status'] == 'response' and outcome['completion']['model'] != self.config['model']:
                model_errors.append(a['start']['slot'])
            usage = outcome.get('completion', {}).get('usage') if a['status'] == 'response' else outcome.get('usage')
            if validate_usage(usage):
                known += self.cost(usage)
                for k in tokens:
                    tokens[k] += usage[k]
                if (usage['input_tokens'] > a['start']['input_bound'] or
                        usage['output_tokens'] > self.config['max_output_tokens']):
                    violations.append(a['start']['slot'])
            else:
                if usage is not None:
                    raise ValueError('Malformed usage in workflow evidence.')
                held += a['start']['reservation']
                unknown += a['status'] != 'reserved'
                blocking_unknown += a['status'] not in {'reserved', 'abandoned'}
        return dict(attempts=attempts, latest=latest, responses=completed, known_cost_nano_usd=known,
                    reserved_exposure_nano_usd=held, unknown_usage_attempts=unknown,
                    blocking_unknown_usage_attempts=blocking_unknown,
                    physical_calls=physical, known_tokens=tokens, bound_violations=violations,
                    model_errors=model_errors)

    def abandon(self, attempt, *, evidence_sha256, authorization_sha256, reason):
        """Explicit operator disposition; unknown usage retains its entire reservation.

        This does not authorize a retry. A matching recovery plan/receipt and exact
        restart slot are still required by the workflow executor.
        """
        state = self.inspect()
        prior = state['attempts'].get(attempt)
        if (not self.allow_abandoned or prior is None or
                (prior['status'] != 'dispatched' and not
                 (prior['status'] == 'failed' and prior['outcome'].get('usage') is None))):
            raise ValueError('Only explicitly permitted unresolved dispatches or unknown-usage failures can be abandoned.')
        binding = ({'prior_failure_sha256': prior['outcome']['sha256']}
                   if prior['status'] == 'failed' else {})
        if (not isinstance(reason, str) or not reason.strip()
                or any(not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v)
                       for v in (evidence_sha256, authorization_sha256))):
            raise ValueError('Abandonment requires immutable evidence and authorization hashes.')
        return self.append('abandoned', slot=state['attempts'][attempt]['start']['slot'], attempt=attempt,
                           usage=None, evidence_sha256=evidence_sha256,
                           authorization_sha256=authorization_sha256, reason=reason, **binding)

    def call(self, slot, request, backend, *, restart=False, pacing=None):
        state = self.inspect()
        request_hash = object_hash(asdict(request))
        if slot in state['responses']:
            response = state['responses'][slot]
            start = state['attempts'][response['attempt']]['start']
            if start['request_sha256'] != request_hash:
                raise ValueError('Replay prompt differs from committed call.')
            result = MethodCompletion(**response['completion'])
            self._check_result(result)
            return result
        if (state['bound_violations'] or state['model_errors'] or state['blocking_unknown_usage_attempts'] or
                any(a['status'] in {'reserved', 'dispatched'} for a in state['attempts'].values())):
            raise RuntimeError('Unknown usage or token-bound violation blocks further dispatch; preserve evidence.')
        parent = state['latest'].get(slot)
        if parent and (not restart or state['attempts'][parent]['status'] not in {'failed', 'abandoned'}):
            raise RuntimeError('Failed/ambiguous slot requires explicit recovery; no automatic retry.')
        if backend is None:
            raise RuntimeError('No authorized backend available for an uncommitted slot.')
        bound = sum(len(m['content'].encode()) + len(m['role'].encode()) for m in request.messages) + 1024
        if bound + self.config['max_output_tokens'] > self.config['context_token_limit']:
            raise RuntimeError('Workflow context bound exceeded; no peer truncation or dispatch.')
        p = self.config['pricing']
        maximum = bound*p['input_nano_usd_per_token'] + self.config['max_output_tokens']*p['output_nano_usd_per_token']
        if state['known_cost_nano_usd'] + state['reserved_exposure_nano_usd'] + maximum > self.config['budget_nano_usd']:
            raise RuntimeError('Workflow budget exhausted before dispatch.')
        attempt = uuid.uuid4().hex
        dispatch = {}
        if pacing is not None:
            # New paced epochs may stop/expire while waiting without leaving an
            # uncharged pre-dispatch reservation. This ledger is single-writer.
            pacing.wait(self.events, bound+self.config['max_output_tokens'])
            dispatch = dict(execution_epoch=pacing.identity,
                            reserved_rate_tokens=bound+self.config['max_output_tokens'])
        self.append('reserved', slot=slot, attempt=attempt, parent=parent, request_sha256=request_hash,
                    input_bound=bound, reservation=maximum, request=asdict(request))
        if pacing is None:
            previous_times = [e['time'] for e in self.events if e['event'] == 'dispatched']
            if previous_times:
                time.sleep(max(0, self.config['minimum_request_interval_seconds'] - (time.time()-previous_times[-1])))
        self.append('dispatched', slot=slot, attempt=attempt, time=time.time(), **dispatch)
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
            if category in {'insufficient_credits','authentication','quota_or_rate_limit',
                            'invalid_request_or_unavailable_model','provider_error','connection_or_timeout'}:
                details['provider_error_category'] = category
            # Never persist exception strings, headers, URLs or credentials.
            self.append('failed', slot=slot, attempt=attempt, usage=usage,
                        category='provider_or_protocol_error', **details)
            raise RuntimeError('Workflow request failed; inspect evidence before explicit recovery.') from None
        self.append('response', slot=slot, attempt=attempt, completion=asdict(result))
        if self.inspect()['bound_violations']:
            raise RuntimeError('Provider token-bound violation; response preserved, dispatch stopped.')
        self._check_result(result)
        return result

    def _check_result(self, result):
        if not validate_usage(result.usage):
            raise RuntimeError('Missing usage; generation preserved, dispatch stopped.')
        if result.model != self.config['model']:
            raise RuntimeError('Provider model identity mismatch; response preserved, dispatch stopped.')
