"""Hash-chained variable-call ledger with conservative, phase-separated exposure.

Use inside the study's exclusive writer lock. Pending/failed calls never retry
implicitly. Replaying a committed operation validates its exact request bytes.
"""
from pathlib import Path
import time

from ...arithmetic_data import object_hash
from ...execution import now
from ...paired_execution import ensure_journal, read_rows
from ...pilot import append_jsonl
from ...single_agent_poc import _cost

PHASES = ('preparation', 'training', 'evaluation')


class InvalidGeneration(RuntimeError):
    pass


class Journal:
    def __init__(self, root, identity, *, budget, pricing, max_output_tokens=2048,
                 minimum_interval=5.0, max_calls=None):
        if type(budget) is not int or budget <= 0:
            raise ValueError('Positive integer nano-USD budget is required.')
        self.root, self.identity = Path(root), identity
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'events.jsonl'
        ensure_journal(self.path)
        self.budget, self.pricing = budget, pricing
        self.max_output_tokens, self.minimum_interval = max_output_tokens, minimum_interval
        self.max_calls = max_calls
        self.deadline = None
        self.rows, self.starts, self.ends, self.artifacts = [], {}, {}, {}
        self.tool_starts = {}
        self.tool_history, self.tool_retry_keys = [], set()
        self.bound_exceeded = False
        for row in read_rows(self.path):
            self._accept(row)

    def _accept(self, row):
        if (row.get('identity') != self.identity or row.get('sequence') != len(self.rows) or
                row.get('previous') != (self.rows[-1]['sha256'] if self.rows else None) or
                row.get('phase') not in PHASES or
                object_hash({k: v for k, v in row.items() if k != 'sha256'}) != row.get('sha256')):
            raise ValueError('Corrupt or foreign method journal.')
        key, kind = row['key'], row['event']
        if kind == 'started':
            if key in self.starts or key in self.artifacts or type(row.get('reservation')) is not int or row['reservation'] < 0:
                raise ValueError('Duplicate or invalid operation reservation.')
            self.starts[key] = row
        elif kind in {'returned', 'failed'}:
            if key not in self.starts or key in self.ends or row['phase'] != self.starts[key]['phase']:
                raise ValueError('Unmatched terminal method event.')
            cost = self.cost(row.get('usage'))
            usage = row.get('usage')
            if cost is not None and (cost > self.starts[key]['reservation'] or
                    usage['input_tokens'] > self.starts[key]['input_bound'] or
                    usage['output_tokens'] > self.max_output_tokens):
                self.bound_exceeded = True
            self.ends[key] = row
        elif kind == 'artifact':
            if key in self.artifacts or key in self.starts:
                raise ValueError('Duplicate method artifact.')
            self.artifacts[key] = row
        elif kind == 'tool_started':
            if (key in self.tool_starts and key not in self.tool_retry_keys) or key in self.artifacts or key in self.starts:
                raise ValueError('Duplicate public tool operation.')
            self.tool_starts[key] = row
            self.tool_history.append(row)
            self.tool_retry_keys.discard(key)
        elif kind == 'tool_retry_authorized':
            if key not in self.tool_starts or key in self.artifacts or key in self.tool_retry_keys:
                raise ValueError('Only an unresolved public tool can be explicitly retried.')
            self.tool_retry_keys.add(key)
        elif kind == 'tool_returned':
            if key not in self.tool_starts or key in self.artifacts:
                raise ValueError('Unmatched public tool result.')
            start = self.tool_starts[key]
            if row['phase'] != start['phase'] or row['request_hash'] != start['request_hash']:
                raise ValueError('Public tool request changed.')
            self.artifacts[key] = row
        else:
            raise ValueError('Unknown method event.')
        self.rows.append(row)

    def append(self, event, phase, key, **fields):
        row = dict(identity=self.identity, sequence=len(self.rows),
                   previous=self.rows[-1]['sha256'] if self.rows else None,
                   timestamp=now(), event=event, phase=phase, key=key, **fields)
        row['sha256'] = object_hash(row)
        # Durable evidence precedes interpretation, including a provider overrun.
        append_jsonl(self.path, row)
        self._accept(row)
        return row

    def cost(self, usage):
        return _cost({'config': {'pricing': self.pricing}}, usage)

    def accounting(self):
        phases = {p: dict(physical_api_calls=0, known_cost_nano_usd=0,
                         unresolved_reservation_nano_usd=0, input_tokens=0, output_tokens=0,
                         cached_input_tokens=0, tool_operations=0, tool_wall_seconds=0.) for p in PHASES}
        for key, start in self.starts.items():
            row = phases[start['phase']]
            row['physical_api_calls'] += 1
            end = self.ends.get(key, {})
            cost = self.cost(end.get('usage'))
            if cost is None:
                row['unresolved_reservation_nano_usd'] += start['reservation']
            else:
                row['known_cost_nano_usd'] += cost
                for name in ('input_tokens', 'output_tokens', 'cached_input_tokens'):
                    row[name] += end['usage'][name]
        for start in self.tool_history:
            key = start['key']
            phases[start['phase']]['tool_operations'] += 1
            if self.tool_starts[key] == start:
                phases[start['phase']]['tool_wall_seconds'] += self.artifacts.get(key, {}).get('wall_seconds', 0.)
        return phases

    def allow_tool_retry(self, key):
        """Explicit local-tool recovery only; never releases a provider reservation."""
        if key not in self.tool_starts or key in self.artifacts or key in self.tool_retry_keys:
            raise ValueError('Only an unresolved public tool can be explicitly retried.')
        self.append('tool_retry_authorized', self.tool_starts[key]['phase'], key)

    def memo(self, key, payload, calculate, *, phase='evaluation', operation='artifact'):
        request_hash = object_hash(payload)
        if key in self.artifacts:
            row = self.artifacts[key]
            if row['request_hash'] != request_hash or row['phase'] != phase or row['operation'] != operation:
                raise ValueError('Replay request changed.')
            return row['value']
        if key in self.starts:
            raise ValueError('Artifact key conflicts with a physical call.')
        if key in self.tool_starts:
            start = self.tool_starts[key]
            if start['request_hash'] != request_hash or start['phase'] != phase:
                raise ValueError('Replay tool request changed.')
            if key not in self.tool_retry_keys:
                raise RuntimeError('Unresolved public tool execution; inspect before explicit recovery.')
        if operation == 'tool':
            self.append('tool_started', phase, key, request_hash=request_hash, operation=operation)
        before = time.monotonic()
        value = calculate()
        self.append('tool_returned' if operation == 'tool' else 'artifact', phase, key,
                    request_hash=request_hash, operation=operation,
                    value=value, wall_seconds=time.monotonic()-before)
        return value

    def call(self, key, messages, backend, *, phase='evaluation'):
        if phase not in PHASES:
            raise ValueError('Unknown cost phase.')
        if key in self.artifacts or key in self.tool_starts:
            raise ValueError('Physical call key conflicts with an artifact/tool.')
        request_hash = object_hash(messages)
        if key in self.starts:
            if (self.starts[key]['request_hash'] != request_hash or self.starts[key]['phase'] != phase):
                raise ValueError('Replay request changed.')
            row = self.ends.get(key)
            if row is None or row['event'] != 'returned':
                raise RuntimeError('Unresolved/failed dispatch; no automatic retry or resampling.')
        else:
            phases = self.accounting()
            if self.bound_exceeded:
                raise RuntimeError('Provider usage exceeded its frozen reservation; stop dispatch.')
            if any(p['unresolved_reservation_nano_usd'] for p in phases.values()):
                raise RuntimeError('Unknown usage or pending dispatch blocks new requests.')
            if self.max_calls is not None and len(self.starts) >= self.max_calls:
                raise RuntimeError('Physical API-call bound reached.')
            # UTF-8 byte upper bound plus conservative chat framing, uncached.
            bound = sum(len(m['content'].encode('utf-8')) for m in messages) + 1024
            if bound + self.max_output_tokens > 128000:
                raise ValueError('Conservative context bound exceeded.')
            reserve = bound*self.pricing['input_nano_usd_per_token'] + self.max_output_tokens*self.pricing['output_nano_usd_per_token']
            exposure = sum(p['known_cost_nano_usd']+p['unresolved_reservation_nano_usd'] for p in phases.values())
            if exposure + reserve > self.budget:
                raise RuntimeError('Budget cannot reserve the next physical attempt.')
            if self.starts:
                from datetime import datetime, timezone
                last = max(datetime.fromisoformat(r['timestamp']).timestamp() for r in self.starts.values())
                delay = self.minimum_interval - (datetime.now(timezone.utc).timestamp()-last)
                if delay > 0:
                    time.sleep(delay)
            if self.deadline is not None:
                from datetime import datetime, timezone
                if datetime.now(timezone.utc) >= self.deadline:
                    raise RuntimeError('Authorized stage deadline reached before dispatch.')
            self.append('started', phase, key, request_hash=request_hash, messages=messages,
                        reservation=reserve, input_bound=bound)
            try:
                response = backend.generate_messages(messages)
            except Exception as exc:
                metadata = getattr(backend, 'last_response', None) or {}
                self.append('failed', phase, key, category=getattr(exc, 'category', type(exc).__name__),
                            usage=metadata.get('usage'))
                raise RuntimeError('Provider operation failed; attempt preserved, no automatic retry.') from None
            metadata = getattr(backend, 'last_response', None) or {}
            row = self.append('returned', phase, key, text=response.text,
                              usage=metadata.get('usage'), metadata=metadata)
        if self.cost(row.get('usage')) is None:
            raise RuntimeError('Generation preserved but usage is unknown; stop dispatch.')
        if self.bound_exceeded:
            raise RuntimeError('Provider usage exceeded its frozen reservation; generation preserved.')
        meta = row['metadata']
        if meta.get('returned_model') != backend.model:
            raise RuntimeError('Returned model identity differs; generation preserved.')
        if meta.get('refusal') or meta.get('finish_reason') != 'stop':
            raise InvalidGeneration('Completed refusal/truncation/invalid finish; do not regenerate.')
        return row['text']
