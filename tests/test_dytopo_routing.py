"""Analytic graph fixtures; no generation, training or embedding downloads."""
import networkx as nx
import numpy as np
import pytest

from src.methods.dytopo.routing import global_order, relevance, route, select_graph


def test_query_consumer_key_provider_orientation_and_strict_boundary():
    scores = relevance([[1, 0], [0, 1], [0, 1], [1, 0]], 2)
    np.testing.assert_allclose(scores, [[0, 1], [1, 0]], atol=1e-5, rtol=1e-5)
    assert set(select_graph(scores).edges) == {(1, 0), (0, 1)}
    assert not select_graph(scores, threshold=1).edges
    graph = select_graph([[1, .3], [.30001, 1]], .3)
    assert set(graph.edges) == {(0, 1)}
    assert set(select_graph([[1, -1], [-1, 1]], -.9).nodes) == {0, 1}
    assert not select_graph([[1, -1], [-1, 1]], -.9).edges


def test_recipient_cap_stable_ties_and_uncapped_equation_variant():
    scores = np.ones((5, 5))
    graph = select_graph(scores, max_in_degree=3)
    assert set(graph.predecessors(4)) == {0, 1, 2}
    assert all(d == 3 for _, d in graph.in_degree)
    assert len(select_graph(scores, max_in_degree=None).edges) == 20
    assert not select_graph(scores, max_in_degree=0).edges
    assert nx.number_of_selfloops(graph) == 0


def test_order_dag_and_cycle_are_prompt_layout_not_edge_deletion():
    dag = nx.DiGraph([(2, 0), (0, 1)])
    assert global_order(dag) == [2, 0, 1]
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    before = set(graph.edges)
    assert global_order(graph) == [0, 1, 2]
    assert set(graph.edges) == before


def test_inbox_order_retained_memory_and_removed_edges():
    graph = select_graph([[1, .7, .9], [0, 1, 0], [0, 0, 1]])
    outputs = [dict(public=f'public{i}', private=f'private{i}') for i in range(3)]
    original = [[], [], []]
    inbox, memory = route(graph, outputs, original, 0)
    assert [m['sender'] for m in inbox[0]] == [2, 1]
    assert [m['content'] for m in memory[0]] == ['public0', 'private2', 'private1']
    assert original == [[], [], []]
    _, later = route(select_graph(np.eye(3)), outputs, memory, 1)
    assert later[0][1]['content'] == 'private2'
    assert [m['round'] for m in later[0]] == [0, 0, 0, 1]


@pytest.mark.parametrize('vectors', [np.zeros((4, 2)), np.ones((3, 2)), [[float('nan')]] * 4,
                                     [[float('inf'), 1]] * 4])
def test_invalid_encoder_vectors_fail_closed(vectors):
    with pytest.raises(ValueError):
        relevance(vectors, 2)
