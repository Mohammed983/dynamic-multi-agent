"""Incremental accounting with full shared-ledger validation on load/recovery."""
from ...method_execution import Ledger
from ...method_protocol import MethodCompletion, validate_completion, validate_usage


class CachedAccountingLedger(Ledger):
    """Single-writer cache; committed events remain the accounting authority.

    Keep the original hash chain and event state machine. Every load validates
    the entire durable journal. Append validates before fsync and updates only
    the corresponding attempt/counters, avoiding repeated full-history scans.
    Internal callers must treat the returned state as read-only.
    """
    def __init__(self, *args, **kwargs):
        self._state = None
        super().__init__(*args, **kwargs)
        self._state = Ledger.inspect(self)

    def inspect(self):
        return self._state if self._state is not None else Ledger.inspect(self)

    def append(self, kind, **data):
        state = self._state
        slot, attempt = data.get('slot'), data.get('attempt')
        usage = None
        if kind == 'reserved':
            latest = state['latest'].get(slot)
            if (not attempt or attempt in state['attempts'] or not isinstance(slot,str)
                    or slot in state['responses'] or data.get('parent') != latest
                    or any(type(data.get(k)) is not int or data[k] < 0 for k in ('reservation','input_bound'))
                    or (latest is not None and state['attempts'][latest]['status'] not in {'failed','abandoned'})):
                raise ValueError('Invalid/duplicate cached reservation.')
        elif kind in {'dispatched','response','failed'}:
            row = state['attempts'].get(attempt)
            expected = 'reserved' if kind == 'dispatched' else 'dispatched'
            if row is None or row['start']['slot'] != slot or row['status'] != expected:
                raise ValueError('Invalid cached call transition.')
            if kind == 'response':
                validate_completion(MethodCompletion(**data['completion']))
                if slot in state['responses']:
                    raise ValueError('Duplicate cached response.')
                usage = data['completion']['usage']
            elif kind == 'failed':
                usage = data.get('usage')
            if usage is not None and not validate_usage(usage):
                raise ValueError('Malformed cached provider usage.')
        else:
            raise ValueError('Unsupported cached event; no implicit disposition.')
        cost = self.cost(usage) if usage is not None else None
        event = super().append(kind, **data)
        if kind == 'reserved':
            state['attempts'][attempt] = dict(start=event,status='reserved')
            state['latest'][slot] = attempt
            state['reserved_exposure_nano_usd'] += event['reservation']
            return event
        row = state['attempts'][attempt]
        row['status'] = kind
        if kind == 'dispatched':
            state['physical_calls'] += 1
            state['unknown_usage_attempts'] += 1
            state['blocking_unknown_usage_attempts'] += 1
            return event
        row['outcome'] = event
        if kind == 'response':
            state['responses'][slot] = event
            if event['completion']['model'] != self.config['model']:
                state['model_errors'].append(slot)
        if usage is not None:
            state['reserved_exposure_nano_usd'] -= row['start']['reservation']
            state['unknown_usage_attempts'] -= 1
            state['blocking_unknown_usage_attempts'] -= 1
            state['known_cost_nano_usd'] += cost
            for name,value in usage.items():
                state['known_tokens'][name] += value
            if usage['input_tokens'] > row['start']['input_bound'] or usage['output_tokens'] > self.config['max_output_tokens']:
                state['bound_violations'].append(slot)
        return event
