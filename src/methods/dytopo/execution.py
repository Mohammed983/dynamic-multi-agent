"""DyTopo stage adapter over the shared variable-call Ledger."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from ...arithmetic_data import object_hash
from ...method_execution import Ledger
from ...method_protocol import MethodCompletion, MethodRequest
from ...openai_client import OpenAILLM
from ...paired_execution import publish, read_json
from .schemas import ProtocolError


class Backend(OpenAILLM):
    def generate_request(self, request):
        value = self.generate_messages(list(request.messages), json_object=True)
        meta = self.last_response
        return MethodCompletion(value.text, meta['usage'], meta.get('returned_model'),
                                meta.get('request_id'), meta.get('finish_reason'),
                                meta.get('refusal', False), None, value.latency)


class Caller:
    def __init__(self, root, plan, backend=None, *, call_limit, retry_slots=()):
        self.root, self.plan, self.backend = Path(root), plan, backend
        cfg = dict(plan['generation'], budget_nano_usd=plan['budget_nano_usd'],
                   context_token_limit=plan['max_context_tokens'])
        self.ledger = Ledger(root, plan['plan_id'], cfg)
        self.call_limit = call_limit
        self.retry_slots = frozenset(retry_slots)

    def call(self, request):
        slot = f'{request.key}/round/{request.round}/{request.stage}/{request.agent}'
        state = self.ledger.inspect()
        if slot not in state['responses'] and state['physical_calls'] >= self.call_limit:
            raise RuntimeError('DyTopo physical call ceiling reached.')
        result = self.ledger.call(slot, MethodRequest(tuple(request.messages)), self.backend,
                                  restart=slot in self.retry_slots)
        if result.refusal or result.finish_reason != 'stop':
            raise ProtocolError('refused_filtered_or_truncated_response')
        return result.text

    def _cached(self, namespace, inputs, compute):
        binding = dict(plan_id=self.plan['plan_id'], inputs=inputs)
        path = self.root / namespace / (object_hash(binding) + '.json')
        if path.exists():
            value = read_json(path)
            if value.get('binding') != binding or value.get('sha256') != object_hash(value.get('output')):
                raise ValueError('Invalid local-stage artifact.')
            return value['output']
        start = perf_counter()
        output = compute()
        publish(path, dict(binding=binding, output=output, sha256=object_hash(output),
                           local_compute_seconds=perf_counter() - start))
        return output

    def local(self, key, round_number, stage, inputs, compute):
        return self._cached('local', dict(key=key, round=round_number, stage=stage, **inputs), compute)

    def checkpoint(self, key, round_number, record):
        output = self._cached('rounds', dict(key=key, round=round_number), lambda: record)
        if output != record:
            raise ValueError('DyTopo round replay differs from committed state.')

    def result(self, task, result):
        value = self._cached('results', asdict(task), lambda: result)
        if value != result:
            raise ValueError('Final selection replay differs from committed result.')
        return value
