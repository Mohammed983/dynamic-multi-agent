"""Query-local ST-EVO DAG lifecycle. References and evaluators are absent."""
from dataclasses import dataclass
from contextlib import nullcontext
from time import perf_counter
import torch

from .entropy import token_entropies, uncertainty
from .graph import edge_index, normalize_scores, sample_spatial, temporal_edges, execution_order
from .prompts import build_request


class InvalidIntermediateResponse(RuntimeError):
    def __init__(self, slot):
        super().__init__('Invalid intermediate response; trajectory stopped without replacement.')
        self.slot = slot


@dataclass
class Trajectory:
    final: object
    log_probability: torch.Tensor
    regular_loss: torch.Tensor
    latents: list
    agent_completion_tokens: int
    uncertainty: float
    trace: list
    local_compute_seconds: float = 0.


def execute(item, scheduler, features, query, memory, call, *, rounds=3, constant_policy='neutral', request_builder=None,
            rng_context=nullcontext):
    build = request_builder or build_request
    started, call_seconds = perf_counter(), 0.
    def ask(slot, request):
        nonlocal call_seconds
        call_start = perf_counter()
        try:
            return call(slot, request)
        finally:
            call_seconds += perf_counter()-call_start
    if type(rounds) is not int or not 1 <= rounds <= 3 or len(features) != 4:
        raise ValueError('Controlled ST-EVO uses four agents and one to three iterations.')
    if features.shape[1] != query.numel() or not torch.isfinite(features).all() or not torch.isfinite(query).all():
        raise ValueError('Invalid query/profile embeddings.')
    n = len(features)
    previous = {}
    # Explicit controlled chain anchor; candidate mask permits all non-self edges.
    adjacency = edge_index([(i, i+1) for i in range(n-1)])
    spatial_mask = torch.ones((n, n)) - torch.eye(n)
    temporal_mask = torch.ones((n, n))
    anchors = memory.retrieve(query)
    if anchors is not None and len(anchors) != rounds:
        raise ValueError('Retrieved trajectory length differs from configured iterations.')
    trace, latents, entropy = [], [], []
    log_probability = features.sum() * 0
    regular = features.sum() * 0
    tokens = 0
    for iteration in range(rounds):
        with rng_context():
            loss, latent = scheduler(features, adjacency, cond=query[None].repeat(n, 1),
                                     anchor=anchors[iteration] if anchors is not None else None, round=iteration)
            logits = normalize_scores(latent, constant_policy=constant_policy)
            edges, probability, decisions = sample_spatial(logits, spatial_mask)
        if loss is not None:
            regular = regular + loss
        temporal = temporal_edges(edges, temporal_mask, iteration)
        log_probability = log_probability + probability
        current = {}
        records = []
        for node in execution_order(n, edges):
            inbox = [(u, current[u]) for u, v in edges if v == node]
            old = [(u, previous[u]) for u, v in temporal if v == node]
            request = build(item, iteration, node, inbox, old)
            response = ask(f'round/{iteration}/agent/{node}', request)
            # Truncated/refused intermediates cannot safely feed another node.
            if response.refusal or response.finish_reason != 'stop':
                raise InvalidIntermediateResponse(f'round/{iteration}/agent/{node}')
            entropy.extend(token_entropies(response.logprobs))
            if response.usage is None:
                raise RuntimeError('Missing usage; generation preserved, dispatch stopped.')
            tokens += response.usage['output_tokens']
            current[node] = response.text
            records.append(dict(node=node, spatial_sources=[i for i, _ in inbox], temporal_sources=[i for i, _ in old]))
        previous = current
        trace.append(dict(iteration=iteration, spatial_edges=edges, temporal_edges=temporal,
                          decisions=decisions, nodes=records))
        latents.append(latent)
        adjacency = edge_index(edges)
    final = ask('final', build(item, rounds-1, 0, sorted(previous.items()), [], final=True))
    return Trajectory(final, log_probability, regular / rounds, latents, tokens, uncertainty(entropy), trace,
                      max(0., perf_counter()-started-call_seconds))
