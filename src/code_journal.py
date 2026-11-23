"""Durable, provider-neutral code-generation call evidence; no automatic retries."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .pilot import append_jsonl


class CodeJournalBackend:
    def __init__(self, backend, path: Path, agents: int, rounds: int):
        if path.exists():
            raise ValueError('Code call journal already exists; refuse automatic replay.')
        self.backend, self.path, self.agents, self.rounds = backend, path, agents, rounds
        self.model, self.simulated = backend.model, backend.simulated
        self.context, self.index = {}, 0

    @property
    def usage_records(self):
        return self.backend.usage_records

    def close(self):
        self.backend.close()

    def start_question(self, item_id: str, topology: str):
        self.context, self.index = {'item_id': item_id, 'topology': topology}, 0

    def generate(self, prompt: str):
        if getattr(self.backend, '_key', None) and self.backend._key in prompt:
            raise ValueError('Credential detected before journal write.')
        index = self.index
        self.index += 1
        event = {**self.context, 'call_index': index, 'stage': 'reasoning' if index < self.agents * self.rounds else 'synthesis',
                 'agent_id': index % self.agents if index < self.agents * self.rounds else None,
                 'round': index // self.agents + 1 if index < self.agents * self.rounds else None,
                 'prompt': prompt}
        append_jsonl(self.path, {**event, 'event': 'request_started'})
        start = perf_counter()
        try:
            completion = self.backend.generate(prompt)
        except BaseException as exc:
            observed = getattr(self.backend, 'last_response', None) or {}
            append_jsonl(self.path, {**event, 'event': 'call_failed', 'error_type': type(exc).__name__,
                                     'usage': observed.get('usage'), 'latency': perf_counter() - start})
            raise
        append_jsonl(self.path, {**event, 'event': 'call_completed', 'completion': asdict(completion)})
        return completion
