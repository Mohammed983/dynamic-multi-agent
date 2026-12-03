"""Append-only physical-attempt ledger with response replay and conservative reservations."""
import json
import os
from pathlib import Path
from .artifacts import identity, seal, verified


class Ledger:
    def __init__(self, root, binding, limits, pricing, output_cap, *, simulated):
        self.path = Path(root)/'calls.jsonl'
        self.binding, self.limits, self.pricing, self.output_cap = binding, limits, pricing, output_cap
        self.simulated = simulated
        self.events, self.calls, self.archived = [], {}, []
        self.previous = None
        if self.path.exists():
            data = self.path.read_bytes()
            if data and not data.endswith(b'\n'):
                raise ValueError('Partial journal; preserve evidence and recover explicitly.')
            for line in data.splitlines():
                row = verified(json.loads(line))
                if row['binding'] != binding or row['previous'] != self.previous or row['simulated'] != simulated:
                    raise ValueError('Journal identity/chain mismatch.')
                self._accept(row)
                self.previous = identity(row)

    def _accept(self, row):
        key, event = row['call_id'], row['event']
        if event == 'dispatch':
            if key in self.calls or row['phase'] not in ('setup', 'evaluation') or type(row.get('reservation')) is not int or row['reservation'] < 0:
                raise ValueError('Duplicate or invalid dispatch.')
            self.calls[key] = dict(dispatch=row, response=None, failure=None)
        elif event == 'restart':
            call = self.calls.get(key)
            if not call or call['response'] or row['phase'] != call['dispatch']['phase']:
                raise ValueError('Only failed or ambiguous uncommitted calls may restart.')
            self.archived.append(self.calls.pop(key))
        elif event in ('response', 'failure'):
            call = self.calls.get(key)
            if not call or call['response'] or call['failure'] or row['phase'] != call['dispatch']['phase']:
                raise ValueError('Orphan or conflicting call outcome.')
            if event == 'response':
                if not isinstance(row.get('text'), str) or row['prompt_sha256'] != call['dispatch']['prompt_sha256']:
                    raise ValueError('Response binding mismatch.')
                usage = row.get('usage')
                if usage is not None:
                    self.cost(usage)
            call[event] = row
        else:
            raise ValueError('Unknown ledger event.')
        self.events.append(row)

    def append(self, **row):
        row = dict(row, binding=self.binding, previous=self.previous, simulated=self.simulated)
        # Validate before committing; a failed write requires reopening the ledger.
        self._accept(row)
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(seal(row), ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.previous = identity(row)

    def cost(self, usage):
        if set(usage) != {'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens'} or any(type(v) is not int or v < 0 for v in usage.values()):
            raise ValueError('Invalid provider usage.')
        i, o, c = usage['input_tokens'], usage['output_tokens'], usage['cached_input_tokens']
        if c > i or i+o != usage['total_tokens']:
            raise ValueError('Invalid provider usage totals.')
        return (i-c)*self.pricing['input'] + c*self.pricing['cached'] + o*self.pricing['output']

    def summary(self, *, arm=None, benchmark=None):
        result = {phase: dict(calls=0, responses=0, known_nano_usd=0, held_nano_usd=0,
                             input_tokens=0, output_tokens=0, cached_input_tokens=0, unknown_usage=0,
                             failures=0, ambiguous=0, refusals=0, truncated=0)
                  for phase in ('setup', 'evaluation')}
        for call in [*self.archived, *self.calls.values()]:
            if arm is not None and not call['dispatch']['call_id'].startswith(f'evaluation/{arm}/'):
                continue
            if benchmark is not None:
                parts = call['dispatch']['call_id'].split('/')
                actual = parts[1] if parts[0] == 'setup' else parts[2] if len(parts) > 2 else None
                if actual != benchmark:
                    continue
            part = result[call['dispatch']['phase']]
            part['calls'] += 1
            response = call['response']
            usage = response.get('usage') if response else None
            if call['failure']:
                part['failures'] += 1
            elif response is None:
                part['ambiguous'] += 1
            if response:
                part['responses'] += 1
                part['refusals'] += response['refusal']
                part['truncated'] += response['finish_reason'] == 'length'
            if usage is None:
                part['held_nano_usd'] += call['dispatch']['reservation']
                part['unknown_usage'] += 1
            else:
                part['known_nano_usd'] += self.cost(usage)
                for key in ('input_tokens', 'output_tokens', 'cached_input_tokens'):
                    part[key] += usage[key]
        return result

    def generate(self, call_id, prompt, phase, backend, *, stage_limit=None, replay_unverified=False):
        prompt_hash = identity(prompt)
        if call_id in self.calls:
            call = self.calls[call_id]
            if call['dispatch']['prompt_sha256'] != prompt_hash or call['dispatch']['phase'] != phase:
                raise ValueError('Replay prompt/phase changed.')
            if call['response']:
                if not replay_unverified and (call['response']['usage'] is None or call['response'].get('halt_reason')):
                    raise RuntimeError('Committed response has unresolved usage/identity; preserve evidence, no regeneration.')
                return call['response']['text']
            raise RuntimeError('Ambiguous/failed request; automatic retry is prohibited. Preserve this study and inspect the call.')
        for prior in self.archived:
            if prior['dispatch']['call_id'] == call_id and (prior['dispatch']['prompt_sha256'] != prompt_hash or prior['dispatch']['phase'] != phase):
                raise ValueError('Restart prompt/phase changed.')
        self._ensure_dispatch_safe()
        if stage_limit is not None:
            prefixes, maximum = stage_limit
            attempted = sum(any(call['dispatch']['call_id'].startswith(prefix) for prefix in prefixes)
                            for call in [*self.archived, *self.calls.values()])
            if attempted >= maximum:
                raise RuntimeError('Bounded smoke physical-attempt cap reached before dispatch.')
        bound = len(prompt.encode()) + 1024
        reserve = bound*self.pricing['input'] + self.output_cap*self.pricing['output']
        summaries = self.summary()
        calls = sum(p['calls'] for p in summaries.values())
        total = sum(p['known_nano_usd']+p['held_nano_usd'] for p in summaries.values())
        part = summaries[phase]
        if (calls >= self.limits['max_calls'] or total+reserve > self.limits['budget_nano_usd'] or
                part['calls'] >= self.limits[phase+'_max_calls'] or
                part['known_nano_usd']+part['held_nano_usd']+reserve > self.limits[phase+'_budget_nano_usd']):
            raise RuntimeError('Study or phase call/cost cap reached before dispatch.')
        self.append(event='dispatch', call_id=call_id, phase=phase, prompt_sha256=prompt_hash,
                    reservation=reserve, input_bound=bound)
        try:
            response = backend.generate(prompt)
        except Exception:
            self.append(event='failure', call_id=call_id, phase=phase, category='backend_failure')
            raise RuntimeError('Backend failed; reservation retained, no retry.') from None
        metadata = getattr(backend, 'last_response', None) or {}
        usage = metadata.get('usage')
        halt = None
        if self.simulated:
            usage = dict(input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                         total_tokens=response.input_tokens+response.output_tokens, cached_input_tokens=0)
        if usage is not None:
            try:
                self.cost(usage)
            except ValueError:
                usage, halt = None, 'invalid_usage'
        if not self.simulated and metadata.get('returned_model') != backend.model:
            halt = 'model_mismatch'
        if usage and (usage['input_tokens'] > bound or usage['output_tokens'] > self.output_cap):
            halt = 'token_bound_exceeded'
        text = response.text
        if not isinstance(text, str):
            text, halt = '', 'invalid_text'
        self.append(event='response', call_id=call_id, phase=phase, prompt_sha256=prompt_hash,
                    text=text, usage=usage, halt_reason=halt,
                    finish_reason=metadata.get('finish_reason'), refusal=bool(metadata.get('refusal')),
                    request_id=metadata.get('request_id'), returned_model=metadata.get('returned_model'),
                    latency=response.latency)
        if halt or usage is None:
            raise RuntimeError('Response preserved, but invalid identity/usage halts dispatch.')
        return text

    def _ensure_dispatch_safe(self):
        # No dispatch after unknown usage, failures, model mismatch or cap overrun.
        for call in self.calls.values():
            response = call['response']
            if (not response or response['usage'] is None or response.get('halt_reason') or
                    self.cost(response['usage']) > call['dispatch']['reservation']):
                raise RuntimeError('Prior unresolved call blocks further dispatch.')

    def restart(self, call_id):
        call = self.calls.get(call_id)
        if not call or call['response']:
            raise ValueError('Restart requires an exact failed/ambiguous call ID; committed answers cannot be regenerated.')
        self.append(event='restart', call_id=call_id, phase=call['dispatch']['phase'])
