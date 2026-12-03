"""Offline independent oracles, released-code parity, and lifecycle checks."""
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from src.method_protocol import MethodCompletion
from src.methods.st_evo import artifacts
from src.methods.st_evo.entropy import token_entropies, uncertainty
from src.methods.st_evo.flow import FlowMatch
from src.methods.st_evo.gcn import GCNConv
from src.methods.st_evo.graph import (sample_spatial, normalize_scores, temporal_edges, execution_order, edge_index)
from src.methods.st_evo.memory import TrajectoryMemory
from src.methods.st_evo.prompts import build_request
from src.methods.st_evo.runtime import execute

FIXTURES = Path(__file__).parent/'fixtures/st_evo'


@pytest.fixture(autouse=True, scope='module')
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def official(names, file='official_evolver.py', extra=None):
    """Compile only selected definitions, never upstream imports/network/driver code."""
    tree = ast.parse((FIXTURES/file).read_text())
    definitions = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    namespace = dict(torch=torch, nn=nn, F=F, math=math, np=np, **(extra or {}))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(FIXTURES/file), 'exec'), namespace)
    return namespace


def response(text='analysis', **changes):
    return MethodCompletion(**(dict(text=text, model='fixture', request_id='fixture', finish_reason='stop', refusal=False,
        usage=dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=0),
        latency=.1, logprobs=[dict(top_logprobs=[dict(logprob=math.log(.5)), dict(logprob=math.log(.5))])]) | changes))


def item(kind='numeric'):
    return dict(key='fixture/q', item_id='q', benchmark='gsm8k', question='A public problem', split='validation',
                answer_format=kind, option_labels='ABCDE', prompt_style='default', provenance={})


def test_fixtures_are_exact_pinned_sources():
    manifest = json.loads((FIXTURES/'manifest.json').read_text())
    assert manifest['commit'] == '960692a658198642913a7551460fbdd496572b92'
    for file, checksum in manifest['files'].items():
        assert hashlib.sha256((FIXTURES/file).read_bytes()).hexdigest() == checksum


def test_gcn_matches_independent_directed_dense_normalization():
    layer = GCNConv(3, 2)
    x = torch.tensor([[1., 2, 3], [4, 5, 6], [7, 8, 9]])
    edges = torch.tensor([[0, 1, 1], [1, 2, 1]])  # directed + existing self loop
    adjacency = torch.tensor([[1., 0, 0], [1, 1, 0], [0, 1, 1]])
    d = torch.diag(adjacency.sum(1).pow(-.5))
    expected = d @ adjacency @ d @ layer.lin(x) + layer.bias
    torch.testing.assert_close(layer(x, edges), expected, atol=1e-6, rtol=1e-5)


def test_flow_latents_losses_gradients_and_adam_match_official():
    definitions = {'FlowMatch', 'modulate', 'TimestepEmbedder', 'ResBlock', 'FinalLayer', 'SimpleMLPAdaLN'}
    ref = official(definitions)['FlowMatch'](4, 8, 4, 2, 8, 5)
    port = FlowMatch(4, 8, 4, 2, 8, 5)
    port.load_state_dict(ref.state_dict())
    z, prototype, anchor = torch.randn(3, 8), torch.randn(3, 4), torch.randn(3, 4)
    # Non-zero final weights exercise the vector field beyond initial zero output.
    with torch.no_grad():
        ref.net.final_layer.linear.weight.normal_()
    port.load_state_dict(ref.state_dict())
    for model in (ref, port):
        torch.manual_seed(9)
        model.saved_sample = model.sample(z, prototype, num_samples=7)
        torch.manual_seed(18)
        predicted = model(anchor, z, prototype)
        model.saved_loss = ((predicted @ predicted.T - anchor @ anchor.T)**2).mean()
        model.saved_loss.backward()
    torch.testing.assert_close(port.saved_sample, ref.saved_sample, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(port.saved_loss, ref.saved_loss, atol=1e-6, rtol=1e-5)
    for a, b in zip(ref.parameters(), port.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)
    for model in (ref, port):
        torch.optim.Adam(model.parameters(), lr=.1).step()
    for a, b in zip(ref.parameters(), port.parameters()):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_release_and_paper_integrators_differ():
    # A hand oracle: constant predicted field 2, starting point 1, two steps.
    # Release adds (2-1)/2 twice -> 2. Paper Algorithm 1 adds 2/2 twice -> 3.
    flow = FlowMatch(1, 1, 1, 1, 2, 2)
    class Constant(nn.Module):
        def forward(self, x, t, z): return torch.full_like(x, 2.)
    flow.net = Constant()
    torch.manual_seed(30)
    initial_noise = torch.randn(1, 1)
    prototype = 1-initial_noise
    torch.manual_seed(30)
    assert flow.sample(torch.zeros(1, 1), prototype).item() == pytest.approx(2.)
    assert 1 + 2*.5 + 2*.5 == 3


def test_entropy_independent_oracle_and_invalid_evidence():
    assert token_entropies(response().logprobs) == pytest.approx([math.log(2)])
    assert uncertainty([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == pytest.approx(.5*9.5 + .5/1.25)
    for evidence in (None, [], [dict(top_logprobs=[])], [dict(top_logprobs=[dict(logprob=float('nan'))])]):
        with pytest.raises(ValueError): token_entropies(evidence)
    with pytest.raises(ValueError): uncertainty([])


def test_spatial_order_masks_cycles_and_exact_log_probability():
    mask = torch.ones((3, 3)) - torch.eye(3)
    edges, logp, decisions = sample_spatial(torch.zeros(9), mask, draws=[0]*6)
    assert edges == [(0, 1), (0, 2), (1, 2)]
    assert logp.item() == pytest.approx(3*math.log(.5))
    assert execution_order(3, edges) == [0, 1, 2]
    assert sum(x['status'] == 'cycle' for x in decisions) == 3
    assert temporal_edges(edges, torch.ones((3, 3)), 0) == []
    assert temporal_edges(edges, torch.ones((3, 3)), 1) == edges
    with pytest.raises(ValueError): execution_order(3, [(0, 1), (1, 0)])
    with pytest.raises(ValueError): normalize_scores(torch.zeros(3, 2))
    assert normalize_scores(torch.zeros(3, 2), constant_policy='neutral').tolist() == [0]*9


def test_spatial_sampling_matches_extracted_official_method():
    # Instantiate the official method with tiny nodes, avoiding its constructors.
    tree = ast.parse((FIXTURES/'official_graph.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Graph')
    names = {'construct_spatial_connection', 'check_cycle'}
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(torch=torch, Tuple=tuple, Node=object,
                     dense_to_sparse=lambda a: (a.nonzero().T, None))
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[ast.ClassDef(name='Oracle', bases=[], keywords=[], body=body, decorator_list=[])],
        type_ignores=[])), '<pinned graph>', 'exec'), namespace)
    class Node:
        def __init__(self): self.spatial_successors = []
        def add_successor(self, other, st): self.spatial_successors.append(other)
    for seed in range(20):
        oracle = namespace['Oracle']()
        oracle.nodes = {i: Node() for i in range(4)}
        oracle.find_node = lambda i: oracle.nodes[i]
        oracle.clear_spatial_connection = lambda: [setattr(n, 'spatial_successors', []) for n in oracle.nodes.values()]
        oracle.optimized_spatial = True
        oracle.spatial_logits = torch.linspace(-1, 1, 16)
        mask = torch.ones((4, 4)) - torch.eye(4)
        oracle.spatial_masks = mask.flatten()
        oracle.potential_spatial_edges = [(u, v) for u in range(4) for v in range(4)]
        torch.manual_seed(seed); expected_logp, expected = oracle.construct_spatial_connection()
        torch.manual_seed(seed); edges, actual, _ = sample_spatial(oracle.spatial_logits, mask)
        assert edges == list(map(tuple, expected.T.tolist()))
        torch.testing.assert_close(actual, expected_logp)


def test_memory_matches_pinned_retention_and_rejects_validation():
    from dataclasses import dataclass
    from typing import List, Tuple
    ref = official({'STMemoryItem', 'STTensorRAG'}, 'official_rag.py',
                   dict(dataclass=dataclass, List=List, Tuple=Tuple))['STTensorRAG'](2)
    local = TrajectoryMemory(2)
    for i, (tokens, value) in enumerate([(200, .5), (150, .3), (100, .1), (9999, 9.)]):
        key, latents = torch.tensor([float(i), 1.]), [torch.ones(3, 4)*i]
        ref.add_memory(key, latents, tokens, value)
        local.admit(key, latents, tokens, value, split='train', correct=True, source_id=str(i))
    assert [x['tokens'] for x in local.items] == [x.token_cost for x in ref.buffer]
    snapshot = deepcopy(local.items)
    local.retrieve(torch.ones(2))
    assert [x['access_count'] for x in snapshot] == [x['access_count'] for x in local.items]
    with pytest.raises(ValueError):
        local.admit(key, latents, tokens, value, split='validation', correct=True, source_id='leak')


def test_lifecycle_current_spatial_previous_temporal_and_single_decision():
    scheduler = artifacts.new_scheduler(42).eval()
    calls = []
    def call(slot, request):
        calls.append((slot, request))
        return response('#### 6' if slot == 'final' else slot)
    features, query = torch.randn(4, 384), torch.randn(384)
    before = deepcopy(scheduler.state_dict())
    with torch.no_grad():
        torch.manual_seed(10)
        result = execute(item(), scheduler, features, query, TrajectoryMemory(), call)
    assert len(calls) == 13 and calls[-1][0] == 'final'
    assert result.agent_completion_tokens == 60
    for trace in result.trace:
        for node in trace['nodes']:
            body = next(r.messages[1]['content'] for s, r in calls if s == f"round/{trace['iteration']}/agent/{node['node']}")
            for source in node['spatial_sources']:
                assert f"round/{trace['iteration']}/agent/{source}" in body
            for source in node['temporal_sources']:
                assert f"round/{trace['iteration']-1}/agent/{source}" in body
    for k, v in before.items(): assert torch.equal(v, scheduler.state_dict()[k])
    assert all(not x['temporal_edges'] for x in result.trace[:1])
    with pytest.raises(ValueError, match='one to three'):
        execute(item(), scheduler, features, query, TrajectoryMemory(), call, rounds=4)
    with pytest.raises(ValueError, match='private'):
        build_request(item() | {'reference': 'SECRET'}, 0, 0, [], [])


def test_intermediate_failure_does_not_advance_or_retry():
    calls = []
    def call(slot, request):
        calls.append(slot); return response(finish_reason='length')
    with torch.no_grad(), pytest.raises(RuntimeError, match='intermediate'):
        execute(item(), artifacts.new_scheduler(1).eval(), torch.randn(4,384), torch.randn(384), TrajectoryMemory(), call)
    assert len(calls) == 1


def test_checkpoint_untrained_rejection_and_state_round_trip(tmp_path):
    model, memory = artifacts.new_scheduler(1), TrajectoryMemory()
    path = tmp_path/'weights.pt'
    artifacts.save_checkpoint(path, model, memory, benchmark='gsm8k', provenance={'training_keys': []},
                              seed=1, updates=0)
    with pytest.raises(ValueError, match='untrained'): artifacts.load_checkpoint(path)
    local, cache, _ = artifacts.load_checkpoint(path, require_trained=False)
    assert artifacts.tensor_fingerprint(model, memory) == artifacts.tensor_fingerprint(local, cache)
    assert 'round_embeddings' in local.state_dict()


def test_stochastic_graphs_repeat_with_seed_but_vary_across_seeds():
    mask = torch.ones((4,4))-torch.eye(4)
    def draw(seed):
        torch.manual_seed(seed)
        return sample_spatial(torch.zeros(16), mask)[0]
    assert draw(2) == draw(2)
    assert len({tuple(draw(s)) for s in range(30)}) > 10
