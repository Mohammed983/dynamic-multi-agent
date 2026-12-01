"""Versioned completed-round reasoning state, independent of provider sessions."""
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .agents import Agent, Response
from .roles import ReasoningRole
from .topology import make_topology
from .communication import route_messages

SCHEMA_VERSION = 1
SEMANTICS_VERSION = 'reasoning-v1'


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _identity(data):
    def response(row):
        return {key: row[key] for key in ('agent_id', 'round', 'text', 'answer')}
    state = data['state']
    return {**{k: v for k, v in state.items() if k not in {'agents', 'trace'}},
            'schema_version': data['schema_version'], 'semantics_version': data['semantics_version'],
            'agents': [{**a, 'history': [response(r) for r in a['history']]} for a in state['agents']],
            'trace': [{'round': r['round'], 'edges': r['edges'],
                       'messages': {i: [response(m) for m in inbox] for i, inbox in r['messages'].items()}}
                      for r in state['trace']]}


@dataclass(frozen=True)
class Snapshot:
    """Immutable JSON-backed artifact; each to_dict call returns detached data."""
    _serialized: str

    def to_dict(self):
        return json.loads(self._serialized)

    @property
    def snapshot_id(self):
        return self.to_dict()['snapshot_id']


@dataclass(frozen=True)
class RestoredState:
    snapshot: Snapshot

    @property
    def question(self):
        return self.snapshot.to_dict()['state']['question']

    @property
    def histories(self):
        return tuple(tuple(Response(**r) for r in a['history'])
                     for a in self.snapshot.to_dict()['state']['agents'])


def backend_descriptor(backend, explicit=None):
    """Descriptors are opt-in; never inspect arbitrary client attributes or secrets."""
    descriptor = explicit if explicit is not None else (
        backend.snapshot_descriptor() if hasattr(backend, 'snapshot_descriptor') else None)
    if descriptor is None:
        raise ValueError('Backend requires snapshot_descriptor() or an explicit backend_settings descriptor.')
    descriptor = json.loads(_json(descriptor))
    _validate_descriptor(descriptor)
    if descriptor['reasoning']['model'] != backend.model or descriptor['reasoning']['simulated'] != backend.simulated:
        raise ValueError('Backend descriptor model/simulated mismatch.')
    return descriptor


def _validate_descriptor(descriptor):
    if set(descriptor) != {'reasoning', 'operational', 'provenance'}:
        raise ValueError('Descriptor requires reasoning, operational, and provenance sections.')
    r = descriptor['reasoning']
    if (not isinstance(r, dict) or set(r) != {'provider', 'model', 'simulated', 'generation'}
            or any(not isinstance(r[k], str) or not r[k] for k in ('provider', 'model'))
            or type(r['simulated']) is not bool or not isinstance(r['generation'], dict)
            or not isinstance(descriptor['operational'], dict) or not isinstance(descriptor['provenance'], dict)):
        raise ValueError('Invalid backend descriptor.')


def controller_descriptor(controller):
    if controller is None:
        return None
    if getattr(controller, 'snapshot_stateless', False) is not True or not hasattr(controller, 'snapshot_descriptor'):
        raise ValueError('Snapshot continuation requires an explicitly stateless controller descriptor.')
    value = json.loads(_json(controller.snapshot_descriptor()))
    if not isinstance(value, dict) or not value:
        raise ValueError('Controller descriptor must identify configuration/checkpoint.')
    return value


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected.split()):
        raise ValueError('Unexpected or missing snapshot fields.')


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('Invalid snapshot integer.')


def _response(row, agent_id, round_number):
    _keys(row, 'agent_id round text answer input_tokens output_tokens latency')
    _integer(row['agent_id'])
    _integer(row['round'], 1)
    if row['agent_id'] != agent_id or row['round'] != round_number:
        raise ValueError('Response ownership or round mismatch.')
    if not isinstance(row['text'], str) or (row['answer'] is not None and not isinstance(row['answer'], str)):
        raise ValueError('Invalid response text/answer.')
    for key in ('input_tokens', 'output_tokens'):
        _integer(row[key])
    if type(row['latency']) not in (int, float) or not math.isfinite(row['latency']) or row['latency'] < 0:
        raise ValueError('Invalid response latency.')
    return Response(**row)


def _graph(edges, count, self_loops):
    if not isinstance(edges, list):
        raise ValueError('Invalid graph edges.')
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2:
            raise ValueError('Invalid graph edge.')
        for node in edge:
            _integer(node)
    if edges != sorted(edges) or len({tuple(e) for e in edges}) != len(edges):
        raise ValueError('Graph edges must be sorted and unique.')
    return make_topology('static_sparse', count, edges, self_loops)


def _validate(data):
    _keys(data, 'schema_version semantics_version snapshot_id state provenance artifact_sha256')
    if type(data['schema_version']) is not int or data['schema_version'] != SCHEMA_VERSION or data['semantics_version'] != SEMANTICS_VERSION:
        raise ValueError('Unsupported snapshot schema/semantics version.')
    state = data['state']
    _keys(state, 'question agents completed_round answer_format prompt_style option_labels backend topology configured_edges allow_self_loops controller trace')
    if not isinstance(state['question'], str) or type(state['allow_self_loops']) is not bool:
        raise ValueError('Invalid question or self-loop policy.')
    _integer(state['completed_round'], 1)
    _validate_descriptor({'reasoning': state['backend'], 'operational': {}, 'provenance': {}})
    provenance = data['provenance']
    _keys(provenance, 'created_at operational backend metadata')
    if (not isinstance(provenance['created_at'], str) or
            any(not isinstance(provenance[k], dict) for k in ('operational', 'backend', 'metadata'))):
        raise ValueError('Invalid provenance.')
    agents = state['agents']
    if not isinstance(agents, list) or not agents:
        raise ValueError('Snapshot requires agents.')
    count, rounds = len(agents), state['completed_round']
    graph = _graph(state['configured_edges'], count, state['allow_self_loops'])
    expected = make_topology(state['topology'], count, state['configured_edges'], state['allow_self_loops'])
    if set(graph.edges) != set(expected.edges):
        raise ValueError('Configured graph disagrees with topology.')
    if (state['topology'] == 'dynamic') != (state['controller'] is not None):
        raise ValueError('Dynamic snapshot requires controller identity.')
    if state['controller'] is not None and (not isinstance(state['controller'], dict) or not state['controller']):
        raise ValueError('Invalid controller identity.')
    previous = {}
    for i, agent in enumerate(agents):
        _keys(agent, 'agent_id role history')
        if type(agent['agent_id']) is not int or agent['agent_id'] != i:
            raise ValueError('Agents must have contiguous ordered IDs.')
        role = agent['role']
        if role is not None:
            _keys(role, 'name instruction')
            if any(not isinstance(v, str) or not v.strip() for v in role.values()):
                raise ValueError('Invalid role.')
        if not isinstance(agent['history'], list) or len(agent['history']) != rounds:
            raise ValueError('Incomplete agent history.')
        for n, row in enumerate(agent['history'], 1):
            _response(row, i, n)
        # Validate prompt settings without generation or historical answer parsing.
        Agent(i, None, role=ReasoningRole(**role) if role else None,
              answer_format=state['answer_format'], prompt_style=state['prompt_style'],
              option_labels=state['option_labels']).build_prompt(state['question'], ())
    roles = [a['role'] for a in agents]
    if any(r is not None for r in roles) and (any(r is None for r in roles) or len({r['name'] for r in roles}) != count):
        raise ValueError('Provide one unique role per agent or no roles.')
    if not isinstance(state['trace'], list) or len(state['trace']) != rounds:
        raise ValueError('Incomplete round trace.')
    for n, record in enumerate(state['trace'], 1):
        _keys(record, 'round edges active_edges messages responses candidate_features')
        if type(record['round']) is not int or record['round'] != n:
            raise ValueError('Trace round mismatch.')
        graph = _graph(record['edges'], count, state['allow_self_loops'])
        _integer(record['active_edges'])
        if record['active_edges'] != len(record['edges']) or (n == 1 and record['edges']):
            raise ValueError('Invalid round communication.')
        inbox = {i: () for i in range(count)} if n == 1 else route_messages(graph, previous, state['allow_self_loops'])
        from dataclasses import asdict
        if _json(record['messages']) != _json({str(i): [asdict(r) for r in inbox[i]] for i in range(count)}):
            raise ValueError('Trace inboxes disagree with prior responses and edges.')
        rows = [a['history'][n - 1] for a in agents]
        if _json(record['responses']) != _json(rows):
            raise ValueError('Trace responses disagree with histories.')
        previous = {i: Response(**r) for i, r in enumerate(rows)}
    if data['snapshot_id'] != _digest(_identity(data)):
        raise ValueError('Snapshot identity mismatch.')
    if data['artifact_sha256'] != _digest({k: v for k, v in data.items() if k != 'artifact_sha256'}):
        raise ValueError('Snapshot integrity mismatch.')


def _sealed(state, provenance):
    data = {'schema_version': SCHEMA_VERSION, 'semantics_version': SEMANTICS_VERSION,
            'state': state, 'provenance': provenance}
    data['snapshot_id'] = _digest(_identity(data))
    data['artifact_sha256'] = _digest(data)
    return _from_dict(data)


def _from_dict(data):
    try:
        data = json.loads(_json(data))
        _validate(data)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError('Malformed snapshot.') from exc
    return Snapshot(_json(data))


def capture_snapshot(*, question, agents, trace, backend_settings, topology,
                     configured_edges, allow_self_loops=False, controller=None, metadata=None):
    """Capture detached completed-round state; normally called by the runner."""
    from dataclasses import asdict
    if not agents:
        raise ValueError('Snapshot requires agents.')
    _validate_descriptor(backend_settings)
    state = dict(question=question, agents=[{'agent_id': a.agent_id,
                 'role': asdict(a.role) if a.role else None,
                 'history': [asdict(r) for r in a.history]} for a in agents],
                 completed_round=len(trace), answer_format=agents[0].answer_format,
                 prompt_style=agents[0].prompt_style, option_labels=agents[0].option_labels,
                 backend=backend_settings['reasoning'], topology=topology,
                 configured_edges=sorted([list(e) for e in configured_edges]),
                 allow_self_loops=allow_self_loops, controller=controller, trace=trace)
    if any((a.answer_format, a.prompt_style, a.option_labels) !=
           (agents[0].answer_format, agents[0].prompt_style, agents[0].option_labels) for a in agents):
        raise ValueError('Agent prompt settings must agree.')
    return _sealed(state, {'created_at': datetime.now(timezone.utc).isoformat(),
                          'operational': backend_settings['operational'],
                          'backend': backend_settings['provenance'], 'metadata': metadata or {}})


def restore_snapshot(snapshot):
    """Validate and detach state without a backend, credentials, or inference."""
    return RestoredState(_from_dict(snapshot.to_dict()))


def save_snapshot(snapshot, path):
    """Publish a complete fsynced artifact atomically, refusing overwrite."""
    snapshot = _from_dict(snapshot.to_dict())
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(snapshot._serialized + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)  # Atomic no-clobber publication on the same filesystem.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            try:
                os.fsync(directory)
            except OSError as exc:
                if exc.errno not in {errno.EINVAL, errno.ENOTSUP}:
                    raise
        finally:
            os.close(directory)
    finally:
        os.unlink(temporary)


def load_snapshot(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate snapshot JSON key.')
            result[key] = value
        return result
    with Path(path).open(encoding='utf-8') as handle:
        data = json.load(handle, object_pairs_hook=unique_pairs)
    return _from_dict(data)
