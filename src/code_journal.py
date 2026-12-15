"""Durable, provider-neutral generation call evidence; no automatic retries."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import uuid
from .execution import now

from .pilot import append_jsonl


_MISSING = object()
_UNOBSERVABLE = object()


def _capture_response_usage(backend):
    """Observe identities plus detached JSON usage, never arbitrary response data.

    This is optional diagnostic evidence. An unreadable/unserializable observation
    is unusable, rather than a reason to skip generation or mask its exception.
    """
    try:
        response = getattr(backend, 'last_response', _MISSING)
        usage = response.get('usage', _MISSING) if isinstance(response, dict) else _MISSING
    except BaseException:
        # Only optional observation is guarded; backend.generate is never here.
        return None
    try:
        snapshot = (json.loads(json.dumps(usage, allow_nan=False))
                    if usage is not _MISSING else _MISSING)
    except BaseException:
        # Preserve response identity for the existing successful-call guard even
        # when usage cannot be snapshotted for failure attribution.
        snapshot = _UNOBSERVABLE
    return response, usage, snapshot


def _failed_call_usage(backend, previous):
    """Attribute failed usage under a synchronous response-publication contract.

    Backends publish fresh responses with independent usage, or change complete
    usage in place. Retained usage (even with changed response metadata) is not
    evidence. Equal counts in an unchanged response remain unknown. A backend
    copying historical usage as new evidence violates this contract; concurrent
    calls on the same backend cannot be attributed by this observer.
    """
    observed = _capture_response_usage(backend)
    if previous is None or observed is None:
        return None
    response, usage, snapshot = observed
    old_response, old_usage, old_snapshot = previous
    if old_snapshot is _UNOBSERVABLE:
        return None
    if not isinstance(response, dict) or not isinstance(snapshot, dict):
        return None
    if snapshot == old_snapshot and (response is old_response or usage is old_usage):
        return None
    required = ('prompt_token_count', 'candidates_token_count', 'total_token_count')
    fields = required + (('thoughts_token_count',) if 'thoughts_token_count' in snapshot else ())
    if any(type(snapshot.get(name)) is not int or snapshot[name] < 0 for name in fields):
        return None
    return snapshot


class CodeJournalBackend:
    # Call indexes are tied to a whole-question attempt, not a snapshot branch.
    snapshot_continuation_supported = False

    def __init__(self, backend, path: Path, agents: int, rounds: int, *, execution_id=None, resume=False):
        if path.exists() and not resume:
            raise ValueError('Code call journal already exists; refuse automatic replay.')
        self.backend, self.path, self.agents, self.rounds = backend, path, agents, rounds
        self.model, self.simulated = backend.model, backend.simulated
        self.context, self.index = {}, 0
        self.execution_id = execution_id

    def snapshot_descriptor(self):
        from .snapshots import backend_descriptor
        return backend_descriptor(self.backend)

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
        previous = _capture_response_usage(self.backend)
        start = perf_counter()
        try:
            completion = self.backend.generate(prompt)
        except BaseException as exc:
            append_jsonl(self.path, {**event, 'event': 'call_failed', 'error_type': type(exc).__name__,
                                     'usage': _failed_call_usage(self.backend, previous), 'latency': perf_counter() - start,
                                     'timestamp': now()})
            raise
        append_jsonl(self.path, {**event, 'event': 'call_completed', 'completion': asdict(completion),
                                 'usage': (getattr(self.backend, 'last_response', None) or {}).get('usage'),
                                 'elapsed_seconds': perf_counter() - start, 'timestamp': now()})
        return completion


# Historical name remains available to existing code-generation consumers.
JournalBackend = CodeJournalBackend


class ContinuationJournalBackend:
    """One explicitly bound continuation attempt; never infers whole-run slots.

    When include_synthesis=True (HumanEval / python_ast_v1 paired branches), the
    final call after the agent round is the synthesizer (stage=synthesis).
    """
    snapshot_continuation_supported = True

    def __init__(self, backend, path, *, execution_id, pair_id, task_id, attempt_id,
                 item_id, snapshot_id, side, edges, completed_round, agents,
                 include_synthesis: bool = False):
        if side not in {'with', 'without'} or type(agents) is not int or agents < 1 or type(completed_round) is not int or completed_round < 1:
            raise ValueError('Invalid continuation journal binding.')
        if type(include_synthesis) is not bool:
            raise ValueError('include_synthesis must be a boolean.')
        bindings = dict(execution_id=execution_id, pair_id=pair_id, task_id=task_id,
                        attempt_id=attempt_id, item_id=item_id, snapshot_id=snapshot_id)
        if any(not isinstance(x, str) or not x for x in bindings.values()):
            raise ValueError('Nonempty continuation identities required.')
        self.backend, self.path = backend, Path(path)
        self.model, self.simulated = backend.model, backend.simulated
        self.context = {**bindings, 'side': side, 'edges': sorted([list(e) for e in edges])}
        self.completed_round, self.agents, self.index = completed_round, agents, 0
        self.completed = 0
        self.include_synthesis = include_synthesis
        self.expected_calls = agents + (1 if include_synthesis else 0)

    def snapshot_descriptor(self):
        from .snapshots import backend_descriptor
        return backend_descriptor(self.backend)

    @property
    def usage_records(self):
        return getattr(self.backend, 'usage_records', [])

    def generate(self, prompt):
        if self.index >= self.expected_calls:
            raise ValueError('Continuation request slot overflow.')
        if getattr(self.backend, '_key', None) and self.backend._key in prompt:
            raise ValueError('Credential detected before journal write.')
        synthesis = self.include_synthesis and self.index >= self.agents
        event = {**self.context, 'call_id': str(uuid.uuid4()), 'call_index': self.index,
                 'stage': 'synthesis' if synthesis else 'reasoning',
                 'agent_id': None if synthesis else self.index,
                 'round': None if synthesis else self.completed_round + 1, 'prompt': prompt}
        append_jsonl(self.path, {**event, 'event': 'request_started', 'timestamp': now()})
        self.index += 1
        previous_usage = _capture_response_usage(self.backend)
        previous = previous_usage[0] if previous_usage is not None else None
        start = perf_counter()
        try:
            completion = self.backend.generate(prompt)
        except BaseException as exc:
            usage = _failed_call_usage(self.backend, previous_usage)
            append_jsonl(self.path, {**event, 'event': 'call_failed', 'error_type': type(exc).__name__,
                                     'usage': usage, 'elapsed_seconds': perf_counter() - start, 'timestamp': now()})
            raise
        observed = getattr(self.backend, 'last_response', None)
        usage = observed.get('usage') if isinstance(observed, dict) and observed is not previous else None
        append_jsonl(self.path, {**event, 'event': 'call_completed', 'completion': asdict(completion),
                                 'usage': usage, 'model_version': observed.get('model_version') if isinstance(observed, dict) and observed is not previous else None,
                                 'elapsed_seconds': perf_counter() - start, 'timestamp': now()})
        self.completed += 1
        return completion

    def validate_completion(self):
        if self.index != self.expected_calls or self.completed != self.expected_calls:
            raise ValueError('Incomplete continuation request slots.')

    def close(self):
        if hasattr(self.backend, 'close'):
            self.backend.close()
