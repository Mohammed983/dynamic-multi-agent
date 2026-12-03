"""Ordered cycle-filtered spatial sampling and release temporal routing."""
import torch


def reachable(edges, start, target):
    pending, seen = [start], set()
    while pending:
        node = pending.pop()
        if node == target:
            return True
        if node not in seen:
            seen.add(node)
            pending.extend(v for u, v in edges if u == node)
    return False


def normalize_scores(latents, *, constant_policy='error'):
    scores = (latents @ latents.T).flatten()
    if not torch.isfinite(scores).all():
        raise ValueError('Nonfinite scheduler scores.')
    span = scores.max() - scores.min()
    if span == 0:
        if constant_policy == 'neutral':
            # Explicit release-defect correction: equal scores imply p=0.5.
            return scores * 0
        raise ValueError('Constant Gram scores: released min-max normalization is undefined.')
    return (scores - scores.min()) / span * 2 - 1


def sample_spatial(logits, mask, *, draws=None, optimized=True):
    n = mask.shape[0]
    if (mask.shape != (n, n) or logits.numel() != n*n or
            not torch.isfinite(logits).all() or not torch.all((mask == 0) | (mask == 1))):
        raise ValueError('Invalid graph logits or mask.')
    edges, decisions = [], []
    log_probability = logits.sum() * 0
    index = 0
    for u in range(n):
        for v in range(n):
            if not mask[u, v]:
                decisions.append(dict(source=u, target=v, status='masked'))
            elif reachable(edges, v, u):
                decisions.append(dict(source=u, target=v, status='cycle'))
            else:
                p = torch.sigmoid(logits[u*n+v])
                draw = torch.rand(1).item() if draws is None else draws[index]
                index += 1
                selected = not optimized or draw < p.detach().item()
                if optimized:
                    log_probability = log_probability + torch.log(p if selected else 1-p)
                if selected:
                    edges.append((u, v))
                decisions.append(dict(source=u, target=v, status='selected' if selected else 'rejected',
                                      probability=float(p.detach())))
    return edges, log_probability, decisions


def temporal_edges(spatial, mask, iteration):
    if iteration == 0:
        return []
    # The release tests spatial reachability even for fixed temporal edges.
    return [(u, v) for u in range(len(mask)) for v in range(len(mask))
            if mask[u, v] and not reachable(spatial, v, u)]


def execution_order(n, edges):
    degrees = [sum(v == i for _, v in edges) for i in range(n)]
    pending = [i for i in range(n) if degrees[i] == 0]
    order = []
    while pending:
        u = pending.pop(0)
        order.append(u)
        for a, b in edges:
            if a == u:
                degrees[b] -= 1
                if degrees[b] == 0:
                    pending.append(b)
    if len(order) != n:
        raise ValueError('Spatial execution requires an acyclic graph.')
    return order


def edge_index(edges):
    return torch.tensor(edges, dtype=torch.long).T.contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
