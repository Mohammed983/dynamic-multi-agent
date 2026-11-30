"""Durable, provider-neutral generation call evidence; no automatic retries."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import uuid
from .execution import now

from .pilot import append_jsonl


class CodeJournalBackend:
    def __init__(self, backend, path: Path, agents: int, rounds: int, *, execution_id=None, resume=False):
        if path.exists() and not resume:
            raise ValueError('Code call journal already exists; refuse automatic replay.')
        self.backend, self.path, self.agents, self.rounds = backend, path, agents, rounds
        self.model, self.simulated = backend.model, backend.simulated
        self.context, self.index = {}, 0
        self.execution_id = execution_id

    @property
    def usage_records(self):
        return getattr(self.backend, 'usage_records', [])

    def close(self):
        if hasattr(self.backend, 'close'):
            self.backend.close()

    def start_question(self, item_id: str, topology: str, attempt_id=None):
        self.context, self.index = {'item_id': item_id, 'topology': topology}, 0
        if self.execution_id is not None:
            self.context.update(execution_id=self.execution_id, attempt_id=attempt_id)

    def generate(self, prompt: str):
        if getattr(self.backend, '_key', None) and self.backend._key in prompt:
            raise ValueError('Credential detected before journal write.')
        index = self.index
        self.index += 1
        event = {**self.context, 'call_id': str(uuid.uuid4()), 'call_index': index, 'stage': 'reasoning' if index < self.agents * self.rounds else 'synthesis',
                 'agent_id': index % self.agents if index < self.agents * self.rounds else None,
                 'round': index // self.agents + 1 if index < self.agents * self.rounds else None,
                 'prompt': prompt}
        append_jsonl(self.path, {**event, 'event': 'request_started', 'timestamp': now()})
        start = perf_counter()
        try:
            completion = self.backend.generate(prompt)
        except BaseException as exc:
            observed = getattr(self.backend, 'last_response', None) or {}
            append_jsonl(self.path, {**event, 'event': 'call_failed', 'error_type': type(exc).__name__,
                                     'usage': observed.get('usage'), 'latency': perf_counter() - start,
                                     'timestamp': now()})
            raise
        append_jsonl(self.path, {**event, 'event': 'call_completed', 'completion': asdict(completion),
                                 'usage': (getattr(self.backend, 'last_response', None) or {}).get('usage'),
                                 'elapsed_seconds': perf_counter() - start, 'timestamp': now()})
        return completion


# Historical name remains available to existing code-generation consumers.
JournalBackend = CodeJournalBackend
