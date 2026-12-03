"""P2 Algorithms 3–4, with explicit stable ties (an unverified convention)."""
from dataclasses import dataclass
import math

import networkx as nx

from .schemas import finite, integer


def potentials(values):
    result = tuple(values)
    if not result:
        raise ValueError('At least one potential is required.')
    for value in result:
        finite(value, 'potential', 0, 1)
    return result


def screen(values, tau):
    values = potentials(values)
    finite(tau, 'tau', 0, 1)
    if tau == 0:
        raise ValueError('tau must be positive.')
    threshold = math.fsum(values) / len(values) - tau
    return tuple(i for i, c in enumerate(values) if c > threshold)


@dataclass(frozen=True)
class GraphDecision:
    active: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    order: tuple[int, ...]
    # Preserve why candidates were excluded for audit/parity fixtures.
    rejected: tuple[tuple[int, int, str], ...]


def construct(values, active, *, in_degree, out_degree, mask=None):
    values = potentials(values)
    count = len(values)
    integer(in_degree, 'in_degree')
    integer(out_degree, 'out_degree')
    active = tuple(active)
    if (len(set(active)) != len(active) or
            any(type(i) is not int or not 0 <= i < count for i in active)):
        raise ValueError('Invalid active agent IDs.')
    active = tuple(sorted(active))
    if mask is None:
        allowed = {(i, j) for i in range(count) for j in range(count) if i != j}
    else:
        pairs = tuple(tuple(edge) for edge in mask)
        if (len(set(pairs)) != len(pairs) or any(len(e) != 2 or
                any(type(i) is not int or not 0 <= i < count for i in e) or e[0] == e[1] for e in pairs)):
            raise ValueError('Mask must contain unique directed non-self edges in the universe.')
        allowed = set(pairs)
    candidates = [(i, j) for i in active for j in active if i != j]
    # Equal products: higher sender potential first, then integer IDs. This
    # respects reverse-pair precedence while completing the paper's partial order.
    candidates.sort(key=lambda e: (-values[e[0]] * values[e[1]], -values[e[0]], e[0], e[1]))
    graph = nx.DiGraph()
    graph.add_nodes_from(active)
    rejected, accepted = [], []
    for i, j in candidates:
        reason = ('mask' if (i, j) not in allowed else
                  'degree' if graph.out_degree(i) >= out_degree or graph.in_degree(j) >= in_degree else
                  'cycle' if nx.has_path(graph, j, i) else None)
        if reason:
            rejected.append((i, j, reason))
        else:
            graph.add_edge(i, j)
            accepted.append((i, j))
    return GraphDecision(active, tuple(accepted), tuple(nx.lexicographical_topological_sort(graph)), tuple(rejected))
