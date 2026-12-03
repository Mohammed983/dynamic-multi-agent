"""Explicit scripted offline adapters; no semantic/model performance is implied."""
import json
from pathlib import Path

import numpy as np

from ...llm_client import Completion
from .execution import Journal, inspect, writer
from .graph import potentials
from .runtime import run_offline_episode
from .schemas import Settings, Task, fingerprint


class VectorEncoder:
    def __init__(self, mapping):
        self.mapping = dict(mapping)
        if not self.mapping:
            raise ValueError('Explicit fixture vectors are required.')
        self.dimension = len(next(iter(self.mapping.values())))
        if any(len(v) != self.dimension for v in self.mapping.values()):
            raise ValueError('Fixture embedding dimensions differ.')
        self.identity = 'offline_vectors:' + fingerprint(mapping)

    def encode(self, texts):
        try:
            return np.asarray([self.mapping[t] for t in texts], dtype=np.float32)
        except KeyError as exc:
            raise ValueError('Text has no declared offline embedding.') from exc


class ScriptedPolicy:
    def __init__(self, rows):
        self.rows = tuple(potentials(row) for row in rows)
        self.identity = 'offline_potentials:' + fingerprint(self.rows)

    def initial_state(self, count):
        if not self.rows or any(len(row) != count for row in self.rows):
            raise ValueError('Offline potential schedule has the wrong shape.')
        return 0

    def step(self, features, hidden):
        if hidden >= len(self.rows):
            raise ValueError('Offline potential schedule is exhausted.')
        return self.rows[hidden], hidden + 1


class ScriptedBackend:
    model, simulated = 'todycomm-scripted-offline-v1', True

    def __init__(self, texts):
        self.texts, self.prompts, self.last_response = list(texts), [], None

    def generate(self, prompt):
        if len(self.prompts) >= len(self.texts):
            raise ValueError('Offline response schedule is exhausted.')
        text = self.texts[len(self.prompts)]
        self.prompts.append(prompt)
        self.last_response = dict(returned_model=self.model, finish_reason='stop', refusal=False,
                                  usage=dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4))
        return Completion(text, 10, 5, 0.)


def run_fixture(path, output):
    fixture = json.loads(Path(path).read_text())
    task = Task.from_dict(fixture['task'])
    settings = Settings(**fixture['settings'])
    backend, policy = ScriptedBackend(fixture['outputs']), ScriptedPolicy(fixture['potentials'])
    encoder = VectorEncoder(fixture['vectors'])
    identity = 'offline_fixture:' + fingerprint(fixture)
    with writer(output):
        journal = Journal(output, identity, budget_nano_usd=100_000_000,
                          max_calls=settings.agents * settings.rounds)
        result = run_offline_episode(task, backend, policy, encoder, journal, settings=settings, mask=fixture.get('mask'))
    state = inspect(output)
    expected = fixture.get('expected')
    if expected:
        actual = dict(edges=result['trace'][1]['decision']['edges'] if settings.rounds > 1 else [],
                      logical_calls=result['logical_calls'], prediction=result['final']['prediction'],
                      known_cost_nano_usd=state['known_cost_nano_usd'])
        # JSON canonicalizes tuple/list distinctions in graph traces.
        if fingerprint(actual) != fingerprint(expected):
            raise ValueError('Offline fixture did not match its declared oracle; evidence preserved.')
    return dict(simulated=True, official_parity=False, fixture_verified=bool(expected),
                logical_calls=result['logical_calls'], physical_api_attempts=0,
                prediction=result['final']['prediction'], journal=str(Path(output).resolve()))
