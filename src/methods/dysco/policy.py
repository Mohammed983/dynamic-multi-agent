"""Explicit controlled choices for arXiv:2606.01828, Eqs. (4), (9), (10)."""
from collections import Counter
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Policy:
    agents: int
    rounds: int
    neighbors: int
    alpha: float
    beta: float
    gamma: float
    delta: float
    eta: float
    smoothing: float
    verifier_mix: float
    entropy_threshold: float
    cost_scale: int

    def __post_init__(self):
        for name, lo, hi in [('agents', 2, 6), ('rounds', 1, 3),
                             ('neighbors', 0, self.agents - 1), ('cost_scale', 1, 128000)]:
            value = getattr(self, name)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f'Invalid DySCo {name}.')
        for name in ('alpha', 'beta', 'gamma', 'delta', 'eta', 'smoothing',
                     'verifier_mix', 'entropy_threshold'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid DySCo {name}.')

    @property
    def maximum_calls(self):
        # Initialization plus edge critiques, revisions and one judge per agent/round.
        return self.agents + self.rounds * self.agents * (self.neighbors + 2)


@dataclass(frozen=True)
class State:
    agent: int
    answer: str
    reasoning: str
    confidence: float
    trust: float

    def __post_init__(self):
        if (type(self.agent) is not int or self.agent < 0 or not isinstance(self.answer, str) or
                not isinstance(self.reasoning, str) or not self.answer or not self.reasoning):
            raise ValueError('Invalid DySCo state.')
        for value in (self.confidence, self.trust):
            if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid confidence/trust; no clamping or imputation.')


def validate_states(states):
    if not states or [s.agent for s in states] != list(range(len(states))):
        raise ValueError('States must contain contiguous ordered agent IDs.')


def select(states, policy, *, identity=lambda s: s.answer):
    """Receiver top-k. H=0; L is a declared byte/4 proxy, normalized and capped."""
    validate_states(states)
    if len(states) != policy.agents:
        raise ValueError('State count differs from policy.')
    candidates, edges = [], []
    for receiver in states:
        ranked = []
        for sender in states:
            if sender.agent == receiver.agent:
                continue
            cost = min(1.0, len((sender.answer + '\n' + sender.reasoning).encode('utf-8')) /
                       (4 * policy.cost_scale))
            terms = dict(trust=sender.trust, confidence=sender.confidence,
                         divergence=int(identity(receiver) != identity(sender)), relevance=0.0,
                         estimated_cost=cost)
            score = (policy.alpha * terms['trust'] + policy.beta * terms['confidence'] +
                     policy.gamma * terms['divergence'] + policy.delta * terms['relevance'] -
                     policy.eta * terms['estimated_cost'])
            ranked.append(dict(sender=sender.agent, receiver=receiver.agent, score=score, **terms))
        ranked.sort(key=lambda row: (-row['score'], row['sender']))
        chosen = {r['sender'] for r in ranked[:policy.neighbors]}
        candidates.extend(dict(**r, selected=r['sender'] in chosen) for r in ranked)
        edges.extend((r['sender'], receiver.agent) for r in ranked[:policy.neighbors])
    return sorted(edges), candidates


def agreement(states, *, identity=lambda s: s.answer):
    """Unique unweighted provisional plurality; ties give every agent A=0."""
    validate_states(states)
    counts = Counter(identity(s) for s in states)
    leaders = [a for a, n in counts.items() if n == max(counts.values())]
    return [float(len(leaders) == 1 and identity(s) == leaders[0]) for s in states]


def update_trust(old, revised, verifier, policy, *, identity=lambda s: s.answer):
    validate_states(old)
    validate_states(revised)
    if len(old) != len(revised) or len(old) != len(verifier):
        raise ValueError('Incomplete simultaneous trust update.')
    a = agreement(revised, identity=identity)
    updated = []
    for before, after, score, agree in zip(old, revised, verifier, a):
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid verifier score.')
        trust = policy.smoothing * before.trust + (1 - policy.smoothing) * (
            policy.verifier_mix * score + (1 - policy.verifier_mix) * agree)
        updated.append(State(after.agent, after.answer, after.reasoning, after.confidence, trust))
    return tuple(updated), a


def aggregate(states, *, identity=lambda s: s.answer):
    validate_states(states)
    mass = {}
    for state in states:
        mass.setdefault(identity(state), []).append(state.trust * state.confidence)
    mass = {a: math.fsum(v) for a, v in sorted(mass.items())}
    total = math.fsum(mass.values())
    probabilities = {a: v / total for a, v in mass.items()} if total else {}
    entropy = -math.fsum(p * math.log(p) for p in probabilities.values() if p)
    leaders = [a for a, v in mass.items() if v == max(mass.values())] if total else []
    return dict(prediction=leaders[0] if len(leaders) == 1 else None, mass=mass,
                probabilities=probabilities, entropy=entropy if total else None,
                status='resolved' if len(leaders) == 1 else 'tie' if total else 'zero_mass')


def stopped(vote, policy):
    return vote['status'] == 'resolved' and vote['entropy'] < policy.entropy_threshold

