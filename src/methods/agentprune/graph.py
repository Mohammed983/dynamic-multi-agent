"""Independent edge-policy implementation. Spatial DAG and temporal memory differ."""
import math
import torch
from .config import Config


class Graph:
    def __init__(self, config: Config, spatial_mask=None, temporal_mask=None):
        self.config = config
        n = config.agents
        self.pairs = [(i, j) for i in range(n) for j in range(n)]
        self.base_spatial = torch.tensor([i != j for i, j in self.pairs], dtype=torch.int64)
        self.base_temporal = torch.ones(n*n, dtype=torch.int64)
        self.spatial_mask = self._mask(spatial_mask, self.base_spatial)
        self.temporal_mask = self._mask(temporal_mask, self.base_temporal)
        logit = math.log(config.initial_probability / (1-config.initial_probability))
        self.spatial_logits = torch.nn.Parameter(torch.full((n*n,), logit if config.spatial else 10.), requires_grad=config.spatial)
        self.temporal_logits = torch.nn.Parameter(torch.full((n*n,), logit if config.temporal else 10.), requires_grad=config.temporal)

    @staticmethod
    def _mask(value, base):
        result = base.clone() if value is None else torch.tensor(value)
        if result.shape != base.shape or not torch.all((result == 0) | (result == 1)) or torch.any(result > base):
            raise ValueError('Mask must be a binary subset of the candidate edges.')
        return result.to(torch.int64)

    @staticmethod
    def _cycle(edges, source, target):
        pending, seen = [target], set()
        while pending:
            node = pending.pop()
            if node == source:
                return True
            if node not in seen:
                seen.add(node)
                pending.extend(j for i, j in edges if i == node)
        return False

    def realize(self, round_index, generator, *, training=False, dense=False):
        if type(round_index) is not int or round_index < 0:
            raise ValueError('Invalid round index.')
        spatial, temporal, terms = [], [], []
        stochastic = training or self.config.inference_policy == 'sampled'
        for family, edges, mask, logits, enabled in (
                ('spatial', spatial, self.spatial_mask, self.spatial_logits, self.config.spatial),
                ('temporal', temporal, self.temporal_mask, self.temporal_logits, self.config.temporal)):
            if family == 'temporal' and round_index == 0:
                continue
            for index, (source, target) in enumerate(self.pairs):
                if not (self.base_spatial[index] if dense and family == 'spatial' else
                        self.base_temporal[index] if dense else mask[index]):
                    continue
                if family == 'spatial' and self._cycle(spatial, source, target):
                    continue
                if family == 'temporal' and not enabled and not dense and self._cycle(spatial, source, target):
                    continue
                if dense or not stochastic or not enabled:
                    chosen = True
                else:
                    probability = torch.sigmoid(logits[index])
                    chosen = bool(torch.rand(1, generator=generator) < probability)
                    terms.append(torch.log(probability) if chosen else torch.log(1-probability))
                if chosen:
                    edges.append((source, target))
        log_probability = sum(terms, torch.tensor(0., requires_grad=training))
        return spatial, temporal, log_probability

    def prune(self):
        changes = {}
        for family, enabled in (('spatial', self.config.spatial), ('temporal', self.config.temporal)):
            mask, logits = getattr(self, family+'_mask'), getattr(self, family+'_logits')
            before = mask.clone()
            if enabled:
                # Released implementation rounds and removes at least one, even at p=0.
                count = max(1, int(torch.round(mask.sum()*self.config.pruning_rate)))
                ranked = logits.detach().clone()
                ranked[mask == 0] = ranked.min() - 1
                indices = torch.argsort(ranked)[:count + int((mask == 0).sum())]
                mask[indices] = 0
            changes[family] = [list(self.pairs[i]) for i in range(len(mask)) if before[i] and not mask[i]]
        return changes

    def state(self):
        return {name: getattr(self, name).detach().tolist() for name in
                ('spatial_logits', 'temporal_logits', 'spatial_mask', 'temporal_mask')}

    def load(self, state):
        if set(state) != {'spatial_logits', 'temporal_logits', 'spatial_mask', 'temporal_mask'}:
            raise ValueError('Invalid graph state.')
        for family in ('spatial', 'temporal'):
            mask = self._mask(state[family+'_mask'], getattr(self, 'base_'+family))
            value = torch.tensor(state[family+'_logits'], dtype=torch.float32)
            if value.shape != mask.shape or not torch.isfinite(value).all():
                raise ValueError('Invalid learned logits.')
            getattr(self, family+'_mask').copy_(mask)
            with torch.no_grad():
                getattr(self, family+'_logits').copy_(value)
        return self

    def order(self, spatial):
        indegree = [sum(j == node for i, j in spatial) for node in range(self.config.agents)]
        queue = [i for i, degree in enumerate(indegree) if not degree]
        result = []
        while queue:
            source = queue.pop(0)
            result.append(source)
            for i, target in spatial:
                if i == source:
                    indegree[target] -= 1
                    if not indegree[target]:
                        queue.append(target)
        if len(result) != self.config.agents:
            raise ValueError('Spatial graph is cyclic.')
        return result
