"""Final-test ledger: original journal schema, incremental totals and durable head.

The full chain is verified on load. The head rejects missing/emptied/truncated
journals rather than silently regenerating work. No schema migration is implied.
"""
from copy import deepcopy
from .artifacts import read, seal, verified, write
from .ledger import Ledger
from .config import BENCHMARKS


def empty():
    return dict(calls=0, responses=0, known_nano_usd=0, held_nano_usd=0,
                input_tokens=0, output_tokens=0, cached_input_tokens=0,
                unknown_usage=0, failures=0, ambiguous=0, refusals=0, truncated=0)


class FinalLedger(Ledger):
    def __init__(self, root, *args, **kwargs):
        from pathlib import Path
        self.head_path = Path(root)/'journal_head.json'
        if not (Path(root)/'calls.jsonl').is_file() or not self.head_path.is_file():
            raise ValueError('Missing final journal/head; do not regenerate evidence.')
        self.totals = {name: empty() for name in BENCHMARKS}
        self.blocked = set()
        super().__init__(root, *args, **kwargs)
        if verified(read(self.head_path)) != self.head():
            raise ValueError('Final journal/head mismatch; preserve and inspect evidence.')

    def head(self):
        return dict(binding=self.binding, simulated=self.simulated,
                    event_count=len(self.events), previous=self.previous)

    def _part(self, call):
        part = empty()
        if call is None:
            return part
        part['calls'] = 1
        response = call['response']
        usage = response.get('usage') if response else None
        part['failures'] = int(bool(call['failure']))
        part['ambiguous'] = int(not response and not call['failure'])
        if response:
            part['responses'] = 1
            part['refusals'] = int(response['refusal'])
            part['truncated'] = int(response['finish_reason'] == 'length')
        if usage is None:
            part['held_nano_usd'] = call['dispatch']['reservation']
            part['unknown_usage'] = 1
        else:
            part['known_nano_usd'] = self.cost(usage)
            for k in ('input_tokens', 'output_tokens', 'cached_input_tokens'):
                part[k] = usage[k]
        return part

    def _accept(self, row):
        parts = row['call_id'].split('/')
        if (row['phase'] != 'evaluation' or parts[:2] != ['evaluation', 'pruned']
                or len(parts) < 4 or parts[2] not in BENCHMARKS):
            raise ValueError('Final journal permits only pruned evaluation calls.')
        key, name = row['call_id'], parts[2]
        before = self._part(self.calls.get(key))
        super()._accept(row)
        if row['event'] != 'restart':
            after = self._part(self.calls[key])
            for k in before:
                self.totals[name][k] += after[k]-before[k]
        call = self.calls.get(key)
        response = call['response'] if call else None
        if call and (not response or response['usage'] is None or response.get('halt_reason')
                     or self.cost(response['usage']) > call['dispatch']['reservation']
                     or response['finish_reason'] not in ('stop', 'length', 'content_filter')):
            self.blocked.add(key)
        else:
            self.blocked.discard(key)

    def _ensure_dispatch_safe(self):
        if self.blocked:
            raise RuntimeError('Prior unresolved final call blocks dispatch; inspect evidence.')

    def append(self, **row):
        super().append(**row)
        write(self.head_path, seal(self.head()))

    def generate(self, *args, **kwargs):
        text = super().generate(*args, **kwargs)
        if args[0] in self.blocked:
            raise RuntimeError('Committed final response has unresolved metadata; no regeneration.')
        return text

    def summary(self, *, arm=None, benchmark=None):
        result = dict(setup=empty(), evaluation=empty())
        if arm not in (None, 'pruned'):
            return result
        names = BENCHMARKS if benchmark is None else (benchmark,)
        for name in names:
            for k,v in self.totals[name].items():
                result['evaluation'][k] += v
        return deepcopy(result)
