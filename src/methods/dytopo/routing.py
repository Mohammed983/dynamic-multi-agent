"""Eq. (6) routing: R[consumer, provider], strict threshold and recipient cap."""
import math
import networkx as nx
import numpy as np

from ...topology import validate_graph


def relevance(vectors, count):
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != 2 * count or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError('Invalid descriptor embedding matrix.')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('Invalid zero/nonfinite descriptor embedding norm.')
    values = values / norms
    return (values[:count] @ values[count:].T).clip(-1, 1)


def select_graph(scores, threshold=0.3, max_in_degree=3):
    scores = np.asarray(scores)
    if (scores.ndim != 2 or scores.shape[0] != scores.shape[1] or scores.shape[0] < 1
            or not np.isfinite(scores).all() or (np.abs(scores) > 1.00001).any()):
        raise ValueError('Expected square finite cosine matrix.')
    if type(threshold) not in (float, int) or not math.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError('Invalid similarity threshold.')
    if max_in_degree is not None and (type(max_in_degree) is not int or max_in_degree < 0):
        raise ValueError('Invalid per-recipient cap.')
    count = len(scores)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(count))
    for recipient in range(count):
        providers = sorted((j for j in range(count) if j != recipient and scores[recipient, j] > threshold),
                           key=lambda j: (-float(scores[recipient, j]), j))
        for sender in providers[:max_in_degree]:
            graph.add_edge(sender, recipient, score=float(scores[recipient, sender]))
    validate_graph(graph, count)
    return graph


def global_order(graph):
    if nx.is_directed_acyclic_graph(graph):
        return list(nx.lexicographical_topological_sort(graph))
    remaining, order = set(graph), []
    while remaining:
        chosen = min(remaining, key=lambda i: (sum(j in remaining for j in graph.predecessors(i)), i))
        order.append(chosen)
        remaining.remove(chosen)
    return order


def route(graph, outputs, memories, round_number):
    validate_graph(graph, len(outputs))
    inboxes, updated = [], []
    for recipient in graph:
        providers = sorted(graph.predecessors(recipient),
                           key=lambda j: (-graph[j][recipient]['score'], j))
        inbox = [dict(sender=j, round=round_number, kind='private', content=outputs[j]['private'])
                 for j in providers if outputs[j]['private']]
        inboxes.append(inbox)
        updated.append([*memories[recipient],
                        dict(sender=recipient, round=round_number, kind='own_public',
                             content=outputs[recipient]['public']), *inbox])
    return inboxes, updated
