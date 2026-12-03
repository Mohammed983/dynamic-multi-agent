"""Offline comparisons against selected, unmodified pinned upstream definitions."""
import ast
import asyncio
from types import SimpleNamespace
import typing

from .official_graph import build_model, role_edges, sample_graphs
from .policy import Policy
from .prompts import Prompts


def definitions(source, path, names, scope):
    """Load only reviewed class/function definitions, never upstream imports/runners."""
    tree = ast.parse(source.read(path))
    body = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), path, 'exec'), scope)
    return scope


def verify(source):
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv
    policy = Policy(agents=4, rounds=3)
    torch.manual_seed(835)
    scope = definitions(source, 'GDesigner/gnn/gcn.py', {'GCN', 'MLP'},
                        dict(torch=torch, F=F, GCNConv=GCNConv))
    reference_gcn, reference_mlp = scope['GCN'](768, 16, 384), scope['MLP'](384, 16, 16)
    port = build_model()
    port.gcn.load_state_dict(reference_gcn.state_dict())
    port.mlp.load_state_dict(reference_mlp.state_dict())
    reference_gcn.eval()
    port.eval()
    profiles, query = torch.randn(4, 384), torch.randn(384)
    roles = policy.roles('mmlu')
    edges = role_edges(roles, source.templates('mmlu')['ROLE_CONNECTION'])
    features = torch.cat((profiles, query.unsqueeze(0).repeat(4, 1)), dim=1)
    hidden = reference_gcn(features, edges)
    torch.testing.assert_close(port.gcn(features, edges), hidden, atol=1e-6, rtol=1e-6)
    latent = reference_mlp(hidden)
    matrix = latent @ latent.T
    reference_logits = ((matrix-matrix.min())/(matrix.max()-matrix.min())*2-1).flatten()
    port_logits = port(profiles, query, edges)
    torch.testing.assert_close(port_logits, reference_logits, atol=1e-6, rtol=1e-6)

    # Execute actual upstream Graph methods on minimal non-provider nodes.
    class Node:
        def __init__(self, name):
            self.id = name
            self.spatial_successors, self.spatial_predecessors = [], []
            self.temporal_successors, self.temporal_predecessors = [], []

        def add_successor(self, other, kind='spatial'):
            getattr(self, kind+'_successors').append(other)
            getattr(other, kind+'_predecessors').append(self)

    from abc import ABC
    graph_scope = dict(vars(typing)) | dict(torch=torch, Node=Node, ABC=ABC)
    tree = ast.parse(source.read('GDesigner/graph/graph.py'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Graph')
    keep = {'find_node', 'clear_spatial_connection', 'clear_temporal_connection', 'check_cycle',
            'construct_spatial_connection', 'construct_temporal_connection'}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<pinned-Graph>', 'exec'), graph_scope)
    graph = graph_scope['Graph']()
    graph.nodes = {str(i): Node(str(i)) for i in range(4)}
    graph.decision_node = Node('decision')
    graph.potential_spatial_edges = graph.potential_temporal_edges = [[str(i), str(j)] for i in range(4) for j in range(4)]
    graph.spatial_masks = torch.tensor([int(i != j) for i in range(4) for j in range(4)])
    graph.temporal_masks = torch.ones(16)
    graph.spatial_logits, graph.temporal_logits = reference_logits, torch.zeros(16)
    sampling_cases = []
    from dataclasses import replace
    for optimized_spatial, optimized_temporal in ((True, False), (True, True), (False, False)):
        selected = replace(policy, optimized_spatial=optimized_spatial, optimized_temporal=optimized_temporal)
        graph.optimized_spatial, graph.optimized_temporal = optimized_spatial, optimized_temporal
        torch.manual_seed(9842)
        likelihood, expected = 0, []
        for r in range(3):
            likelihood = likelihood + graph.construct_spatial_connection() + graph.construct_temporal_connection(r)
            expected.append(dict(spatial=[[i, j] for i in range(4) for j in range(4)
                                           if graph.nodes[str(j)] in graph.nodes[str(i)].spatial_successors],
                                 temporal=[[i, j] for i in range(4) for j in range(4)
                                            if graph.nodes[str(j)] in graph.nodes[str(i)].temporal_successors]))
        rounds, actual = sample_graphs(port_logits, selected, generator=torch.Generator().manual_seed(9842))
        assert [dict(spatial=r['spatial'], temporal=r['temporal']) for r in rounds] == expected
        torch.testing.assert_close(actual, likelihood, atol=1e-6, rtol=1e-6)
        sampling_cases.append(dict(optimized_spatial=optimized_spatial, optimized_temporal=optimized_temporal))

    # Verify the official GCN-only optimizer update, with a fixed synthetic reward.
    port.train()
    reference_gcn.train()
    opt_a = torch.optim.Adam(port.gcn.parameters(), lr=.1)
    opt_b = torch.optim.Adam(reference_gcn.parameters(), lr=.1)
    torch.manual_seed(102)
    a_logits = port(profiles, query, edges)
    torch.manual_seed(102)
    b_latent = reference_mlp(reference_gcn(features, edges))
    b_matrix = b_latent @ b_latent.T
    graph.spatial_logits = ((b_matrix-b_matrix.min())/(b_matrix.max()-b_matrix.min())*2-1).flatten()
    graph.optimized_spatial, graph.optimized_temporal = True, False
    torch.manual_seed(9842)
    reference_logp = sum(graph.construct_spatial_connection()+graph.construct_temporal_connection(r) for r in range(3))
    _, port_logp = sample_graphs(a_logits, policy, generator=torch.Generator().manual_seed(9842))
    torch.testing.assert_close(port_logp, reference_logp, atol=1e-6, rtol=1e-6)
    # The release's actual binary-correctness policy gradient, reward fixed to 1.
    for opt, value in ((opt_a, port_logp), (opt_b, reference_logp)):
        opt.zero_grad()
        (-value*1).backward()
        opt.step()
    for name, value in port.gcn.state_dict().items():
        torch.testing.assert_close(value, reference_gcn.state_dict()[name], atol=1e-6, rtol=1e-6)
    prompt_cases = verify_prompts(source)
    return dict(upstream_commit=source.git('rev-parse', 'HEAD').decode().strip(),
                gcn_and_logits='passed', sampling_cases=sampling_cases, optimizer_step='passed',
                prompt_cases=prompt_cases,
                provider_calls_made=0)


def verify_prompts(source):
    """Compare bytes with the actual upstream prompt builders, without providers."""
    import itertools
    from . import OFFICIAL
    cases = []
    for benchmark, filename, class_name in (
            ('mmlu', 'analyze_agent', 'AnalyzeAgent'),
            ('gsm8k', 'math_solver', 'MathSolver'),
            ('humaneval', 'code_writing', 'CodeWriting')):
        policy = Policy(track=OFFICIAL, extensions=False)
        port = Prompts(source, benchmark, policy)
        namespace = dict(vars(typing)) | dict(itertools=itertools, PromptSet=object,
                                             get_combine_materials=lambda x: str(x))
        tree = ast.parse(source.read(f'GDesigner/prompt/{benchmark}_prompt_set.py'))
        tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                node.decorator_list = []
        exec(compile(tree, '<pinned-prompts>', 'exec'), namespace)
        prompt_class = namespace[{'mmlu': 'MMLUPromptSet', 'gsm8k': 'GSM8KPromptSet', 'humaneval': 'HumanEvalPromptSet'}[benchmark]]
        prompt_set = prompt_class()
        agent_tree = ast.parse(source.read(f'GDesigner/agents/{filename}.py'))
        cls = next(n for n in agent_tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        function = next(n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == '_process_inputs')
        scope = dict(vars(typing)) | dict(gsm_get_predict=source.numeric_hint_parser())
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<pinned-agent-prompt>', 'exec'), scope)
        spatial = {'agent0': dict(role='Fixture peer', output='The answer is 6')}
        temporal = {'agent1': dict(role='Fixture old peer', output='Previously 5')}
        question = 'A public fixture question?'
        for index, role in enumerate(port.roles):
            constraint = (prompt_set.get_analyze_constraint(role) if benchmark == 'mmlu' else prompt_set.get_constraint(role))
            self = SimpleNamespace(role=role, constraint=constraint, prompt_set=prompt_set, internal_tests=[], wiki_summary='')
            expected = scope['_process_inputs'](self, {'task': question}, spatial, temporal)
            if benchmark == 'mmlu':
                expected = asyncio.run(expected)
            actual, reused = port.messages(question, index, spatial, temporal)
            assert reused is None
            assert actual == [dict(role='system', content=expected[0]), dict(role='user', content=expected[1])], (benchmark, role)
        final_tree = ast.parse(source.read('GDesigner/agents/final_decision.py'))
        cls = next(n for n in final_tree.body if isinstance(n, ast.ClassDef) and n.name == ('FinalWriteCode' if benchmark == 'humaneval' else 'FinalRefer'))
        function = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_process_inputs')
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<pinned-decision-prompt>', 'exec'), scope)
        expected = scope['_process_inputs'](SimpleNamespace(prompt_set=prompt_set), {'task': question}, spatial, {})
        actual, reused = port.messages(question, 0, spatial, {}, decision=True)
        assert actual == [dict(role='system', content=expected[0]), dict(role='user', content=expected[1])], benchmark
        cases.append(dict(benchmark=benchmark, role_messages='byte-identical', decision_messages='byte-identical'))
    return cases
