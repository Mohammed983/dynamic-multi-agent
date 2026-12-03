"""DySCo adapter for the shared call ledger, with replay and global guards."""
from pathlib import Path
import time

from ...arithmetic_data import object_hash
from ...method_execution import Ledger
from ...method_protocol import MethodCompletion
from ...openai_client import OpenAILLM
from ...paired_execution import publish, read_json


class Backend(OpenAILLM):
    """No logprobs, JSON mode, extra model, retries, or prompt-role changes."""
    def generate_request(self, request):
        completion = self.generate_messages(list(request.messages))
        meta = self.last_response
        return MethodCompletion(completion.text, meta['usage'], meta.get('returned_model'),
                                meta.get('request_id'), meta.get('finish_reason'),
                                meta.get('refusal', False), None, completion.latency)


def ledger_config(plan, *, simulated=False):
    return dict(plan['generation'], budget_nano_usd=plan['budget_nano_usd'],
                context_token_limit=plan['context_token_limit'],
                # Synthetic fixture calls do not wait or claim measured API latency.
                minimum_request_interval_seconds=0 if simulated else plan['generation']['minimum_request_interval_seconds'])


def inspect_ledger(root, plan, *, simulated=False):
    ledger = Ledger(root, plan['plan_id'], ledger_config(plan, simulated=simulated))
    state = ledger.inspect()
    incompatible = []
    for slot, event in state['responses'].items():
        if event['completion']['model'] != plan['generation']['model']:
            incompatible.append(slot)
    state['model_mismatches'] = incompatible
    state['unresolved_slots'] = [a['start']['slot'] for a in state['attempts'].values()
                                 if a['status'] in {'reserved', 'dispatched'}]
    state['failed_slots'] = [slot for slot, attempt in state['latest'].items()
                             if state['attempts'][attempt]['status'] == 'failed']
    return ledger, state


def artifact(root, namespace, key, identity, value=None):
    path = Path(root) / namespace / (object_hash(key) + '.json')
    if path.exists():
        row = read_json(path)
        if (set(row) != {'identity', 'key', 'value', 'sha256'} or row['identity'] != identity or
                row['key'] != key or row['sha256'] != object_hash(row['value'])):
            raise ValueError('Invalid DySCo artifact binding/hash.')
        if value is not None and row['value'] != value:
            raise ValueError('DySCo replay differs from the committed artifact.')
        return row['value']
    if value is not None:
        publish(path, dict(identity=identity, key=key, value=value, sha256=object_hash(value)))
    return value


class Caller:
    def __init__(self, root, plan, backend_factory, *, simulated=False, call_limit,
                 restart_slots=(), deadline=None):
        self.root, self.plan = Path(root), plan
        self.simulated, self.factory = simulated, backend_factory
        self.backend = None
        self.call_limit, self.deadline = call_limit, deadline
        self.restarts = set(restart_slots)
        self.used_restarts = set()
        self.ledger, _ = inspect_ledger(root, plan, simulated=simulated)

    def call(self, slot, request):
        _, state = inspect_ledger(self.root, self.plan, simulated=self.simulated)
        # These guards also apply to replay, so a bad response in another slot
        # can never be bypassed by selecting a different item.
        if (state['model_mismatches'] or state['bound_violations'] or state['unknown_usage_attempts'] or
                state['unresolved_slots']):
            raise RuntimeError('Incompatible or ambiguous call evidence; dispatch blocked, preserve journal.')
        replay = slot in state['responses']
        if not replay:
            if state['physical_calls'] >= self.call_limit:
                raise RuntimeError('DySCo physical-call ceiling reached.')
            if self.deadline is not None and time.time() >= self.deadline:
                raise RuntimeError('DySCo stage deadline reached; item remains incomplete.')
            if slot in state['latest'] and slot not in self.restarts:
                raise RuntimeError('Known failed slot requires explicit --restart-slot; no automatic retries.')
            if self.backend is None:
                self.backend = self.factory()
            # Clear detached metadata so a failed call cannot inherit prior usage.
            if hasattr(self.backend, 'last_response'):
                self.backend.last_response = None
            if slot in self.restarts:
                self.used_restarts.add(slot)
        return self.ledger.call(slot, request, self.backend, restart=slot in self.restarts)

    def checkpoint(self, key, round_number, value):
        artifact(self.root, 'rounds', [key, round_number], self.plan['plan_id'], value)

    def close(self):
        if self.backend is not None and hasattr(self.backend, 'close'):
            self.backend.close()

