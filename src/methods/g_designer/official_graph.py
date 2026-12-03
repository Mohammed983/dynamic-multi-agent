"""Independent PyTorch expression of the pinned deterministic GCN and sampler.

This is NOT the paper's VGAE. Directed GCN normalization matches PyG GCNConv;
numerical parity is checked against the external pinned implementation.
"""
import math


def build_model():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Conv(nn.Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            self.lin = nn.Linear(inputs, outputs, bias=False)
            self.bias = nn.Parameter(torch.zeros(outputs))
            nn.init.xavier_uniform_(self.lin.weight)

        def forward(self, x, edges):
            # add_remaining_self_loops, then PyG source_to_target gcn_norm.
            nonself = edges[:, edges[0] != edges[1]]
            loops = torch.arange(len(x), device=x.device).repeat(2, 1)
            edges = torch.cat((nonself, loops), dim=1)
            src, dst = edges
            degree = x.new_zeros(len(x)).index_add_(0, dst, x.new_ones(len(dst)))
            inv = degree.pow(-0.5)
            inv.masked_fill_(torch.isinf(inv), 0)
            projected = self.lin(x)
            result = projected.new_zeros(projected.shape)
            result.index_add_(0, dst, projected[src] * (inv[src] * inv[dst]).unsqueeze(1))
            return result + self.bias

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1, self.conv2 = Conv(768, 16), Conv(16, 384)

        def forward(self, x, edges):
            x = F.relu(self.conv1(x, edges))
            x = F.dropout(x, p=0.5, training=self.training)
            return F.log_softmax(self.conv2(x, edges), dim=1)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(384, 16), nn.Linear(16, 16)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.gcn, self.mlp = GCN(), MLP()

        def forward(self, profiles, query, edges):
            if profiles.ndim != 2 or profiles.shape[1] != 384 or query.shape != (384,):
                raise ValueError('MiniLM profile/query embeddings must have dimension 384.')
            features = torch.cat((profiles, query.unsqueeze(0).repeat(len(profiles), 1)), dim=1)
            latent = self.mlp(self.gcn(features, edges))
            matrix = latent @ latent.T
            span = matrix.max() - matrix.min()
            if not torch.isfinite(matrix).all() or span.detach().item() == 0:
                raise ValueError('Nonfinite or degenerate official-code logits; no fallback graph.')
            return ((matrix - matrix.min()) / span * 2 - 1).flatten()

    return Network()


def role_edges(roles, connections):
    import torch
    pairs = [(i, j) for i, a in enumerate(roles) for j, b in enumerate(roles) if (a, b) in connections]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()


def sample_graphs(logits, policy, *, generator=None, draws=None, spatial_mask=None, temporal_mask=None,
                  temporal_logits=None):
    """Ordered Bernoulli decisions with the release's spatial cycle rejection.

    Optional injected draws are for reference parity, never a baseline generator.
    Returns differentiable log likelihood plus JSON-safe complete graph traces.
    """
    import torch
    n = policy.agents
    if logits.shape != (n*n,) or not torch.isfinite(logits).all():
        raise ValueError('Expected finite flattened N*N spatial logits.')
    spatial_mask = [int(i != j) for i in range(n) for j in range(n)] if spatial_mask is None else list(spatial_mask)
    temporal_mask = [1] * (n*n) if temporal_mask is None else list(temporal_mask)
    if any(len(m) != n*n or any(v not in (0, 1) for v in m) for m in (spatial_mask, temporal_mask)):
        raise ValueError('Expected binary N*N masks.')
    temporal_logits = torch.zeros_like(logits) if temporal_logits is None else temporal_logits
    if temporal_logits.shape != logits.shape or not torch.isfinite(temporal_logits).all():
        raise ValueError('Invalid temporal logits.')
    total = logits.sum() * 0
    if not policy.optimized_spatial:
        total = total.detach()
    rounds = []
    values = iter(draws) if draws is not None else None
    for round_index in range(policy.rounds):
        spatial, temporal, decisions = [], [], []

        def reaches(start, target):
            todo, seen = [start], set()
            while todo:
                current = todo.pop()
                if current == target:
                    return True
                if current not in seen:
                    seen.add(current)
                    todo.extend(b for a, b in spatial if a == current)
            return False

        for kind, mask, scores, optimized in (
                ('spatial_current', spatial_mask, logits, policy.optimized_spatial),
                ('temporal_previous', temporal_mask, temporal_logits, policy.optimized_temporal)):
            for i in range(n):
                for j in range(n):
                    k = i*n+j
                    reason = ('first_round' if kind == 'temporal_previous' and round_index == 0 else
                              'masked' if not mask[k] else
                              'cycle' if (kind == 'spatial_current' or not optimized) and reaches(j, i) else None)
                    row = dict(kind=kind, source=i, destination=j, reason=reason, selected=False)
                    if reason is None:
                        if optimized:
                            probability = torch.sigmoid(scores[k] / policy.sampling_temperature)
                            draw = (float(next(values)) if values is not None else
                                    float(torch.rand(1, generator=generator)))
                            if not math.isfinite(draw) or not 0 <= draw < 1:
                                raise ValueError('Invalid injected random draw.')
                            row.update(probability=float(probability.detach()), draw=draw)
                            row['selected'] = draw < row['probability']
                            term = torch.log(probability if row['selected'] else 1-probability)
                            total = total + term
                        else:
                            row['selected'] = True
                        if row['selected']:
                            (spatial if kind == 'spatial_current' else temporal).append([i, j])
                    decisions.append(row)
        # Match insertion-ordered Kahn queue in Graph.arun.
        degree = [sum(b == j for a, b in spatial) for j in range(n)]
        queue = [j for j in range(n) if degree[j] == 0]
        order = []
        while queue:
            i = queue.pop(0)
            order.append(i)
            for a, b in spatial:
                if a == i:
                    degree[b] -= 1
                    if degree[b] == 0:
                        queue.append(b)
        if len(order) != n:
            raise ValueError('Spatial graph must be acyclic.')
        rounds.append(dict(round=round_index+1, spatial=spatial, temporal=temporal,
                           order=order, decisions=decisions))
    return rounds, total
