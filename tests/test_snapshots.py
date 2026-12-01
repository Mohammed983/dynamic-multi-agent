"""Offline round-barrier restoration and failure contracts."""
import json
from dataclasses import asdict

import pytest

from src.agents import Response
from src.llm_client import Completion, MockLLM, DEMO_QUESTION
from src.roles import ReasoningRole
from src.runner import run_question, continue_question
from src.snapshots import (capture_snapshot, restore_snapshot, save_snapshot,
                           load_snapshot, _sealed)
from src.controllers.heuristic import HeuristicController


class RecordingBackend:
    model = 'recording-v1'
    simulated = True

    def __init__(self, operational=None, generation=None, code=False, denied=False):
        self.prompts = []
        self.operational = operational or {}
        self.generation = generation or {'temperature': 'provider_default', 'max_output_tokens': 256}
        self.code, self.denied = code, denied

    def snapshot_descriptor(self):
        return {'reasoning': {'provider': 'test', 'model': self.model, 'simulated': self.simulated,
                              'generation': self.generation},
                'operational': self.operational, 'provenance': {'adapter': 'test-v1'}}

    def generate(self, prompt):
        if self.denied:
            raise RuntimeError('Current access denied')
        self.prompts.append(prompt)
        # Deterministic from prompt, not call index: branching needs no client state.
        text = '    return x + 1\n' if self.code else f'Check {len(prompt)}\n#### 6\nFinal answer: B'
        return Completion(text, len(prompt.split()), len(text.split()), 0.125)


def snapshot(**kwargs):
    saved = []
    backend = kwargs.pop('backend', RecordingBackend())
    run_question(kwargs.pop('question', 'A café has 6 cups. How many?'), backend,
                 count=2, rounds=kwargs.pop('rounds', 1), on_round_complete=saved.append, **kwargs)
    return saved[-1]


@pytest.mark.parametrize('format,style,labels', [('numeric', 'default', 'ABCDE'),
    ('option', 'default', 'ABCD'), ('option', 'default', 'ABCDE'),
    ('option', 'concise_option_v2', 'ABCDE'), ('option', 'concise_option_v2', 'ABCD'),
    ('code', 'default', 'ABCDE')])
@pytest.mark.parametrize('topology', ['empty', 'ring', 'fully_connected'])
def test_uninterrupted_equals_roundtrip_continuation(tmp_path, format, style, labels, topology):
    code = format == 'code'
    question = 'def increment(x):\n    """Add one. café\n    """\n' if code else 'Question café\n6 cups?'
    roles = None if code else (ReasoningRole('first', '  Check arithmetic.\n'), ReasoningRole('second', 'Try another way.'))
    full = RecordingBackend(code=code)
    full_result = run_question(question, full, count=2, rounds=3, topology=topology,
        roles=roles, answer_format=format, prompt_style=style, option_labels=labels)
    prefix, captured = RecordingBackend(code=code), []
    run_question(question, prefix, count=2, rounds=2, topology=topology,
        roles=roles, answer_format=format, prompt_style=style, option_labels=labels,
        on_round_complete=captured.append)
    path = tmp_path / 'saved.json'
    save_snapshot(captured[-1], path)
    loaded = load_snapshot(path)
    assert loaded == captured[-1]
    restored = restore_snapshot(loaded)
    assert restored.question == question
    assert len(restored.histories[0]) == 2
    assert loaded.to_dict()['state']['agents'][0]['role'] == (asdict(roles[0]) if roles else None)
    next_backend = RecordingBackend(code=code, operational={'rpm': 1, 'delay': 10})
    result = continue_question(restored, next_backend, 1)
    assert next_backend.prompts == full.prompts[4:]
    for key in ('trace', 'prediction', 'final_answers', 'input_tokens', 'output_tokens'):
        # JSON normalizes tuple-valued feature/edge fields.
        assert json.loads(json.dumps(result[key])) == json.loads(json.dumps(full_result[key]))
    assert result['continuation_operational'] == {'rpm': 1, 'delay': 10}
    assert result['combined_usage']['total_tokens'] == result['total_tokens']
    assert result['inherited_usage']['input_tokens'] == sum(r.input_tokens for h in restored.histories for r in h)
    assert result['continuation_usage']['input_tokens'] == sum(len(p.split()) for p in next_backend.prompts)
    assert prefix.prompts[:4] == full.prompts[:4]
    assert len(prefix.prompts) == (5 if code else 4)  # Parent synthesis is excluded.


def test_operational_identity_and_isolation():
    a = snapshot(backend=RecordingBackend(operational={'rpm': 10}))
    b = snapshot(backend=RecordingBackend(operational={'rpm': 1}))
    assert a.snapshot_id == b.snapshot_id
    assert a != b
    data = a.to_dict()
    data['state']['agents'][0]['history'].clear()
    state = restore_snapshot(a)
    first, second = RecordingBackend(), RecordingBackend()
    one = continue_question(state, first, 1, topology='empty')
    two = continue_question(state, second, 1, topology='static_sparse', sparse_edges=[(0, 1)])
    assert first.prompts != second.prompts
    assert one['run_id'] != two['run_id']
    assert state.snapshot.snapshot_id == a.snapshot_id
    assert len(state.histories[0]) == 1
    assert 'Peer messages' not in first.prompts[1]
    assert 'Agent 0:' in second.prompts[1]


def test_static_graph_survives_independent_round():
    saved = snapshot(topology='static_sparse', sparse_edges=[(1, 0)])
    assert saved.to_dict()['state']['trace'][0]['edges'] == []
    backend = RecordingBackend()
    continue_question(saved, backend, 1)
    assert 'Agent 1:' in backend.prompts[0]
    assert 'Peer messages' not in backend.prompts[1]


@pytest.mark.parametrize('change', ['model', 'temperature', 'budget'])
def test_generation_mismatch_before_call(change):
    saved = snapshot()
    backend = RecordingBackend()
    if change == 'model':
        backend.model = 'different'
    else:
        backend.generation['temperature' if change == 'temperature' else 'max_output_tokens'] = 42
    with pytest.raises(ValueError, match='settings mismatch'):
        continue_question(saved, backend, 1)
    assert backend.prompts == []


def test_access_and_round_checks():
    saved = snapshot()
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            continue_question(saved, RecordingBackend(), value)
    denied = RecordingBackend(denied=True)
    with pytest.raises(RuntimeError, match='access denied'):
        continue_question(saved, denied, 1)
    assert denied.prompts == []


@pytest.mark.parametrize('kind', ['version', 'semantics', 'id', 'digest', 'history', 'inbox', 'graph', 'round', 'prompt', 'role', 'usage', 'latency'])
def test_invalid_artifacts(tmp_path, kind):
    data = snapshot(rounds=2).to_dict()
    s = data['state']
    if kind == 'version': data['schema_version'] = 9
    elif kind == 'semantics': data['semantics_version'] = 'future'
    elif kind == 'id': data['snapshot_id'] = 'bad'
    elif kind == 'digest': data['artifact_sha256'] = 'bad'
    else:
        if kind == 'history': s['agents'][0]['history'].pop()
        elif kind == 'inbox': s['trace'][1]['messages']['0'] = []
        elif kind == 'graph': s['configured_edges'] = [[0, 99]]
        elif kind == 'round': s['agents'][0]['history'][0]['round'] = True
        elif kind == 'prompt': s['prompt_style'] = 'unknown'
        elif kind == 'role': s['agents'][0]['role'] = {'name': '', 'instruction': 'test'}
        elif kind == 'usage': s['agents'][0]['history'][0]['input_tokens'] = -1
        elif kind == 'latency': s['agents'][0]['history'][0]['latency'] = float('inf')
        # Re-sealing also runs structural validation, not just digest verification.
        with pytest.raises(ValueError):
            _sealed(s, data['provenance'])
        return
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError): load_snapshot(path)


def test_no_overwrite_and_interrupted_publication(tmp_path, monkeypatch):
    import src.snapshots as module
    saved = snapshot()
    path = tmp_path / 'snapshot.json'
    save_snapshot(saved, path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError): save_snapshot(saved, path)
    assert path.read_bytes() == original
    def fail(*args): raise OSError('publication failed')
    monkeypatch.setattr(module.os, 'link', fail)
    with pytest.raises(OSError): save_snapshot(saved, tmp_path / 'new.json')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['snapshot.json']
    path.write_bytes(original[:30])
    with pytest.raises(ValueError): load_snapshot(path)
    path.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ValueError, match='Duplicate'): load_snapshot(path)


@pytest.mark.parametrize('code', [False, True])
def test_capture_failure_stops_before_next_generation(code):
    backend = RecordingBackend(code=code)
    def fail(saved):
        assert saved.to_dict()['state']['completed_round'] == 1
        raise RuntimeError('save failed')
    with pytest.raises(RuntimeError, match='save failed'):
        run_question('def f(x):\n' if code else 'Question', backend, count=2, rounds=3,
                     answer_format='code' if code else 'numeric', on_round_complete=fail)
    assert len(backend.prompts) == 2


def test_dynamic_continuation_and_policy_branch():
    saved = snapshot(topology='dynamic', controller=HeuristicController(), rounds=2)
    full, resumed = RecordingBackend(), RecordingBackend()
    result = run_question('A café has 6 cups. How many?', full, count=2, rounds=3,
                          topology='dynamic', controller=HeuristicController())
    continued = continue_question(saved, resumed, 1, controller=HeuristicController())
    assert resumed.prompts == full.prompts[4:]
    assert continued['prediction'] == result['prediction']
    with pytest.raises(ValueError, match='explicit stateless'): continue_question(saved, RecordingBackend(), 1)
    with pytest.raises(ValueError, match='identity mismatch'):
        continue_question(saved, RecordingBackend(), 1, controller=HeuristicController(threshold=0.9))
    continue_question(saved, RecordingBackend(), 1, topology='dynamic', controller=HeuristicController(threshold=0.9))
    class Unsupported:
        def select(self, *args): raise AssertionError('must not select')
    with pytest.raises(ValueError, match='stateless'):
        continue_question(saved, RecordingBackend(), 1, controller=Unsupported())


def test_unknown_backend_requires_explicit_descriptor():
    class Backend:
        model, simulated = 'recording-v1', True
        def generate(self, prompt): return Completion('#### 6', 2, 2, 0)
    backend = Backend()
    with pytest.raises(ValueError, match='descriptor'):
        run_question('Question', backend, on_round_complete=lambda s: None)
    saved = []
    run_question('Question', backend, rounds=1, on_round_complete=saved.append,
                 backend_settings=RecordingBackend().snapshot_descriptor())
    assert saved


def test_mock_example(tmp_path):
    saved = []
    run_question(DEMO_QUESTION, MockLLM(), rounds=1, on_round_complete=saved.append)
    save_snapshot(saved[0], tmp_path / 'demo.json')
    assert continue_question(restore_snapshot(load_snapshot(tmp_path / 'demo.json')), MockLLM(), 1)['prediction'] == '6'


def test_provider_free_restore_and_child_capture(monkeypatch):
    import os
    saved = snapshot()
    def forbidden(*args, **kwargs): raise AssertionError('No environment access during restore')
    with monkeypatch.context() as scope:
        scope.setattr(os, 'getenv', forbidden)
        restored = restore_snapshot(saved)
    children = []
    continue_question(restored, RecordingBackend(), 1, on_round_complete=children.append)
    assert children[0].to_dict()['provenance']['metadata']['parent_snapshot_id'] == saved.snapshot_id
    assert len(restore_snapshot(children[0]).histories[0]) == 2
    assert len(restored.histories[0]) == 1


def test_null_answer_and_usage_do_not_change_identity():
    from src.agents import Agent
    response = Response(0, 1, 'No final answer yet.', None, 10, 5, 0.5)
    def capture(row):
        agent = Agent(0, RecordingBackend(), history=[row])
        return capture_snapshot(question='Question', agents=[agent],
            trace=[{'round': 1, 'edges': [], 'active_edges': 0, 'messages': {'0': []},
                    'responses': [asdict(row)], 'candidate_features': None}],
            backend_settings=RecordingBackend().snapshot_descriptor(), topology='empty', configured_edges=[])
    one = capture(response)
    two = capture(Response(0, 1, response.text, None, 20, 15, 1.5))
    assert one.snapshot_id == two.snapshot_id
    assert restore_snapshot(one).histories[0][0].answer is None
    assert restore_snapshot(two).histories[0][0].input_tokens == 20


def test_fsync_failure_never_publishes(tmp_path, monkeypatch):
    import src.snapshots as module
    def fail(*args): raise OSError('fsync failed')
    monkeypatch.setattr(module.os, 'fsync', fail)
    with pytest.raises(OSError, match='fsync failed'):
        save_snapshot(snapshot(), tmp_path / 'state.json')
    assert list(tmp_path.iterdir()) == []


def test_whole_question_journal_cannot_mislabel_continuation(tmp_path):
    from src.code_journal import JournalBackend
    wrapper = JournalBackend(RecordingBackend(), tmp_path / 'calls.jsonl', 2, 2)
    saved = snapshot(backend=wrapper)
    before = (tmp_path / 'calls.jsonl').read_bytes()
    with pytest.raises(ValueError, match='whole-question'):
        continue_question(saved, wrapper, 1)
    assert (tmp_path / 'calls.jsonl').read_bytes() == before


def test_mlp_descriptor_records_weights_and_configuration():
    from src.controllers.mlp import MLPController, EdgeMLP
    from src.snapshots import controller_descriptor
    import torch
    controller = MLPController(EdgeMLP(), provenance={'validated': True})
    first = controller_descriptor(controller)
    with torch.no_grad():
        next(controller.model.parameters()).add_(1)
    assert first != controller_descriptor(controller)


def test_self_loops_and_three_agent_message_order():
    saved, full = [], RecordingBackend()
    run_question('Question', full, count=3, rounds=2, allow_self_loops=True,
                 on_round_complete=saved.append)
    resumed = RecordingBackend()
    continue_question(saved[0], resumed, 1)
    assert resumed.prompts == full.prompts[3:]
    prompt = resumed.prompts[0]
    peer_start = prompt.index('Peer messages')
    assert prompt.index('Agent 0:', peer_start) < prompt.index('Agent 1:', peer_start) < prompt.index('Agent 2:', peer_start)


def test_concurrent_publication_has_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    saved = snapshot()
    path = tmp_path / 'race.json'
    def save(_):
        try:
            save_snapshot(saved, path)
            return True
        except FileExistsError:
            return False
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(save, range(4))) == 1
    assert load_snapshot(path) == saved
    assert len(list(tmp_path.iterdir())) == 1


def test_inbox_numeric_types_cannot_disagree_with_history():
    saved = snapshot(rounds=2).to_dict()
    saved['state']['trace'][1]['messages']['0'][0]['agent_id'] = True
    with pytest.raises(ValueError, match='inboxes disagree'):
        _sealed(saved['state'], saved['provenance'])
