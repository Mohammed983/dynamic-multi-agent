"""Offline oracle checks against a user-supplied, exact pinned official checkout.

Only the Graph class is loaded; upstream provider/tool imports are never executed.
No upstream source is vendored or modified.
"""
import ast
import asyncio
from abc import ABC
import hashlib
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import numpy as np
import torch
from .config import Config, UPSTREAM_COMMIT
from .graph import Graph


class Node:
    serial = 0

    def __init__(self, **kwargs):
        self.id = str(Node.serial)
        Node.serial += 1
        self.spatial_predecessors, self.spatial_successors = [], []
        self.temporal_predecessors, self.temporal_successors = [], []

    def add_successor(self, other, kind='spatial'):
        getattr(self, kind+'_successors').append(other)
        getattr(other, kind+'_predecessors').append(self)


class Registry:
    registry = {'fixture': Node}

    @staticmethod
    def get(name, **kwargs):
        return Node(**kwargs)


def verify_reference(checkout):
    root = Path(checkout).resolve()
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError('Reference checkout must match the reviewed commit.')
    relative = 'AgentPrune/graph/graph.py'
    content = (root/relative).read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(root), 'show', f'{UPSTREAM_COMMIT}:{relative}'])
    if content != pinned:
        raise ValueError('Reference graph source has local modifications.')
    tree = ast.parse(content)
    graph_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Graph')
    namespace = dict(ABC=ABC, torch=torch, np=np, asyncio=asyncio, Any=Any, List=List, Dict=Dict,
                     Optional=Optional, Node=Node, AgentRegistry=Registry,
                     shortuuid=SimpleNamespace(ShortUUID=lambda: SimpleNamespace(random=lambda length: 'test')))
    exec(compile(ast.Module(body=[graph_class], type_ignores=[]), str(root/relative), 'exec'), namespace)
    cases = 0
    with torch.random.fork_rng():
        for spatial, temporal in ((True, True), (True, False), (False, True)):
            for seed in (0, 42, 719):
                config = Config(agents=4, spatial=spatial, temporal=temporal, pruning_schedule='periodic')
                ours = Graph(config)
                official = namespace['Graph']('fixture', 'fixture', ['fixture']*4, 'fixture',
                                               optimized_spatial=spatial, optimized_temporal=temporal)
                optimizers = [torch.optim.Adam([g.spatial_logits, g.temporal_logits], lr=.1) for g in (ours, official)]
                for step in range(4):
                    terms = [[], []]
                    for round_index in range(3):
                        rng_seed = seed+step*3+round_index
                        edges, memory, loss = ours.realize(round_index, torch.Generator().manual_seed(rng_seed), training=True)
                        torch.manual_seed(rng_seed)
                        logp = official.construct_spatial_connection() + official.construct_temporal_connection(round_index)
                        expected_spatial = [tuple(map(int, pair)) for pair in np.argwhere(official.spatial_adj_matrix)]
                        expected_temporal = [tuple(map(int, pair)) for pair in np.argwhere(official.temporal_adj_matrix)]
                        if edges != expected_spatial or memory != expected_temporal or not torch.allclose(loss, logp, atol=1e-6):
                            raise AssertionError('Reference sampling/log-probability mismatch.')
                        terms[0].append(loss)
                        terms[1].append(logp)
                        cases += 1
                    for optimizer, logs in zip(optimizers, terms):
                        optimizer.zero_grad()
                        (-torch.stack(logs).mean()).backward()
                        optimizer.step()
                    ours.prune()
                    official.update_masks(.25)
                    for family in ('spatial', 'temporal'):
                        if not torch.allclose(getattr(ours, family+'_logits'), getattr(official, family+'_logits'), atol=1e-6):
                            raise AssertionError('Reference optimizer mismatch.')
                        if not torch.equal(getattr(ours, family+'_mask'), getattr(official, family+'_masks')):
                            raise AssertionError('Reference retained-mask mismatch.')
    return dict(upstream_commit=commit, graph_sha256=hashlib.sha256(content).hexdigest(),
                cases=cases, verified=['sampling', 'spatial_DAG', 'temporal_edges', 'log_probability', 'Adam', 'periodic_pruning'],
                limitation='Graph/optimizer parity only; controlled prompts, no-tools execution and held-out scheduling intentionally differ.')
