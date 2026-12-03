"""Explicit Appendix-G-inspired feature conventions, not verified official formulas.

All inputs are completed public outputs. No query, score, reference, agent role,
or attacker label is a feature channel. Encoders are injected; never downloaded.
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ...evaluation import normalize_number, validate_option_labels
from .schemas import Output, integer

FEATURE_SCHEMA = 'todycomm_self_neighbor_difference_cosine_v1'
SCALARS = ('solution_persistence', 'analysis_persistence', 'has_neighbor',
           'solution_dispersion', 'analysis_dispersion', 'solution_agreement',
           'analysis_agreement', 'solution_distance', 'analysis_distance')


class Encoder(Protocol):
    dimension: int
    identity: str

    def encode(self, texts: tuple[str, ...]) -> np.ndarray: ...


def normalized(values):
    values = np.asarray(values, dtype=np.float64)
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, lengths, out=np.zeros_like(values), where=lengths != 0)


def cosine(left, right):
    return float(np.dot(normalized(left), normalized(right)))


@dataclass(frozen=True)
class FeatureSpec:
    answer_format: str
    option_labels: str
    embedding_dim: int

    def __post_init__(self):
        if self.answer_format not in {'numeric', 'option', 'code'}:
            raise ValueError('Unsupported feature format.')
        validate_option_labels(self.option_labels)
        integer(self.embedding_dim, 'embedding_dim', 1)

    @property
    def solution_dim(self):
        return len(self.option_labels) if self.answer_format == 'option' else self.embedding_dim

    @property
    def schema(self):
        if self.answer_format == 'code':
            from .code import FEATURE_SCHEMA as code_schema
            return code_schema
        return FEATURE_SCHEMA

    @property
    def dimension(self):
        return 2 * self.solution_dim + 2 * self.embedding_dim + len(SCALARS)


class FeatureBuilder:
    def __init__(self, spec: FeatureSpec, encoder: Encoder):
        if encoder.dimension != spec.embedding_dim or not isinstance(encoder.identity, str) or not encoder.identity:
            raise ValueError('Encoder dimension/identity mismatch.')
        self.spec, self.encoder = spec, encoder

    def _encode(self, texts):
        if not texts:
            return np.empty((0, self.spec.embedding_dim))
        vectors = np.asarray(self.encoder.encode(tuple(texts)), dtype=np.float64)
        if vectors.shape != (len(texts), self.spec.embedding_dim) or not np.isfinite(vectors).all():
            raise ValueError('Encoder returned invalid dimensions or nonfinite embeddings.')
        return normalized(vectors)

    def _represent(self, outputs):
        analyses = [r.text if self.spec.answer_format == 'code' else r.text.rsplit('####', 1)[0].strip() for r in outputs]
        analysis = self._encode(analyses)
        solutions = np.zeros((len(outputs), self.spec.solution_dim))
        if self.spec.answer_format == 'option':
            for i, r in enumerate(outputs):
                if r.answer in tuple(self.spec.option_labels):
                    solutions[i, self.spec.option_labels.index(r.answer)] = 1
        elif self.spec.answer_format == 'code':
            valid = [i for i, r in enumerate(outputs) if r.answer is not None]
            vectors = self._encode(['Python continuation:\n' + outputs[i].answer for i in valid])
            for i, vector in zip(valid, vectors):
                solutions[i] = vector
        else:
            valid = [i for i, r in enumerate(outputs) if r.answer is not None and normalize_number(r.answer) == r.answer]
            vectors = self._encode(['Solution: ' + outputs[i].answer for i in valid])
            for i, vector in zip(valid, vectors):
                solutions[i] = vector
        return solutions, analysis

    def build(self, previous, initial, edges, previous_potentials, *, completed_round):
        integer(completed_round, 'completed_round', 1)
        previous, initial = tuple(previous), tuple(initial)
        count = len(previous)
        if (not count or len(initial) != count or len(previous_potentials) != count or
                any(not isinstance(r, Output) or r.agent != i or r.round > completed_round
                    for i, r in enumerate(previous)) or
                any(not isinstance(r, Output) or r.agent != i or r.round != 1 for i, r in enumerate(initial))):
            raise ValueError('Features require ordered, completed public outputs and initial outputs.')
        weights = np.asarray(previous_potentials, dtype=np.float64)
        if weights.shape != (count,) or not np.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
            raise ValueError('Invalid prior potentials.')
        edges = tuple(tuple(e) for e in edges)
        if (len(set(edges)) != len(edges) or any(len(e) != 2 or e[0] == e[1] or
                any(type(i) is not int or not 0 <= i < count for i in e) for e in edges)):
            raise ValueError('Invalid historical incoming edges.')
        if any(previous[i].round != completed_round or previous[j].round != completed_round for i, j in edges):
            raise ValueError('Historical edges must refer to outputs actually generated in that round.')
        sol, ana = self._represent(previous)
        first_sol, first_ana = self._represent(initial)
        rows = []
        for i in range(count):
            parents = sorted(j for j, k in edges if k == i)
            ns, na = np.zeros(self.spec.solution_dim), np.zeros(self.spec.embedding_dim)
            ds = da = 0.
            if parents:
                w = weights[parents]
                w = w / w.sum() if w.sum() else np.ones(len(parents)) / len(parents)
                ns, na = w @ sol[parents], w @ ana[parents]
                ds = float(w @ np.sum((sol[parents] - ns) ** 2, axis=1))
                da = float(w @ np.sum((ana[parents] - na) ** 2, axis=1))
            scalars = [cosine(sol[i], first_sol[i]), cosine(ana[i], first_ana[i]),
                       float(bool(parents)), ds, da, cosine(sol[i], ns), cosine(ana[i], na),
                       float(np.linalg.norm(sol[i] - ns)) if parents else 0.,
                       float(np.linalg.norm(ana[i] - na)) if parents else 0.]
            rows.append(np.concatenate([sol[i], ana[i], ns, na, scalars]))
        result = np.asarray(rows, dtype=np.float32)
        if result.shape != (count, self.spec.dimension) or not np.isfinite(result).all():
            raise ValueError('Invalid node features.')
        result.flags.writeable = False
        return result
