"""Native-torch equivalent of unweighted GCNConv with default normalization.

Keeps torch-geometric's state-dict names; source-to-target aggregation and
remaining self loops match GCNConv defaults. No compiled graph extensions.
"""
import torch
from torch import nn


class GCNConv(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.lin = nn.Linear(input_channels, output_channels, bias=False)
        self.bias = nn.Parameter(torch.empty(output_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, edges):
        n = len(x)
        if edges.ndim != 2 or edges.shape[0] != 2 or (edges.numel() and (edges.min() < 0 or edges.max() >= n)):
            raise ValueError('Invalid GCN edge index.')
        loops = torch.arange(n, device=x.device)
        edges = edges.to(x.device)
        # add_remaining_self_loops removes old loops, then inserts one per node.
        edges = torch.cat((edges[:, edges[0] != edges[1]], torch.stack((loops, loops))), dim=1)
        source, target = edges
        degree = torch.zeros(n, device=x.device, dtype=x.dtype)
        degree.index_add_(0, target, torch.ones(len(target), device=x.device, dtype=x.dtype))
        inverse = degree.pow(-.5)
        inverse.masked_fill_(torch.isinf(inverse), 0)
        norm = inverse[source] * inverse[target]
        projected = self.lin(x)
        result = torch.zeros((n, projected.shape[1]), device=x.device, dtype=x.dtype)
        result.index_add_(0, target, projected[source] * norm[:, None])
        return result + self.bias
