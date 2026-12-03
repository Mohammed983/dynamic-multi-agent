"""Recurrent potential network with checksum-bound, weights-only checkpoint loading."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn

from .features import FEATURE_SCHEMA
from .schemas import integer


class PotentialNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        integer(input_dim, 'input_dim', 1)
        integer(hidden_dim, 'hidden_dim', 1)
        self.input_dim, self.hidden_dim = input_dim, hidden_dim
        self.projector = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, features, hidden):
        next_hidden = self.gru(self.projector(features), hidden)
        return self.head(next_hidden).squeeze(-1), next_hidden


class RecurrentPolicy:
    def __init__(self, model, *, identity='untrained_fixture', provenance=None, feature_schema=FEATURE_SCHEMA):
        self.model = model.cpu().eval()
        self.identity = identity
        self.feature_schema = feature_schema
        self.provenance = dict(provenance or {'kind': 'fixture', 'trained': False})

    def initial_state(self, count):
        integer(count, 'count', 1)
        return torch.zeros((count, self.model.hidden_dim), dtype=torch.float32)

    def step(self, features, hidden):
        values = np.asarray(features)
        if (values.ndim != 2 or values.shape[1] != self.model.input_dim or
                not np.isfinite(values).all() or
                not isinstance(hidden, torch.Tensor) or hidden.device.type != 'cpu' or
                hidden.dtype != torch.float32 or
                hidden.shape != (len(values), self.model.hidden_dim) or not torch.isfinite(hidden).all()):
            raise ValueError('Feature/hidden-state schema mismatch.')
        with torch.no_grad():
            scores, new_hidden = self.model(torch.tensor(values.copy(), dtype=torch.float32), hidden.detach().clone())
        if not torch.isfinite(scores).all() or not torch.isfinite(new_hidden).all():
            raise ValueError('Nonfinite policy output.')
        return tuple(float(v) for v in scores), new_hidden.detach().clone()


def load_checkpoint(manifest_path, *, encoder_identity, input_dim, allow_fixture=False, feature_schema=FEATURE_SCHEMA):
    """No automatic download and no arbitrary pickle execution.

    Training provenance is a recorded assertion, not independent authentication.
    This loader never enables live inference or claims official reproduction.
    """
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    required = {'schema_version', 'feature_schema', 'encoder_identity', 'input_dim', 'hidden_dim',
                'weights_file', 'weights_sha256', 'provenance'}
    if (set(manifest) != required or manifest['schema_version'] != 1 or
            manifest['feature_schema'] != feature_schema or manifest['encoder_identity'] != encoder_identity or
            manifest['input_dim'] != input_dim or
            not re.fullmatch('[a-f0-9]{64}', manifest['weights_sha256'])):
        raise ValueError('Checkpoint manifest/feature/encoder identity mismatch.')
    provenance = manifest['provenance']
    if not isinstance(provenance, dict) or provenance.get('kind') not in {'fixture', 'declared_trained'}:
        raise ValueError('Checkpoint provenance is missing.')
    if provenance['kind'] == 'fixture' and not allow_fixture:
        raise ValueError('Fixture weights cannot be used as a trained checkpoint.')
    if provenance['kind'] == 'declared_trained' and any(not provenance.get(k) for k in
            ('training_manifest_sha256', 'exclusion_audit_sha256', 'selection_manifest_sha256')):
        raise ValueError('Training, exclusion audit, and selection provenance are required.')
    if provenance['kind'] == 'declared_trained' and any(not isinstance(provenance[k], str) or
            not re.fullmatch('[a-f0-9]{64}', provenance[k]) for k in
            ('training_manifest_sha256', 'exclusion_audit_sha256', 'selection_manifest_sha256')):
        raise ValueError('Training provenance must contain full artifact SHA-256 identities.')
    filename = manifest['weights_file']
    if not isinstance(filename, str) or Path(filename).name != filename or filename in {'.', '..'}:
        raise ValueError('Weights must be a file beside the checkpoint manifest.')
    weights_path = path.parent / filename
    if weights_path.is_symlink() or hashlib.sha256(weights_path.read_bytes()).hexdigest() != manifest['weights_sha256']:
        raise ValueError('Checkpoint checksum mismatch.')
    model = PotentialNetwork(input_dim, manifest['hidden_dim'])
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or any(not isinstance(t, torch.Tensor) or not torch.isfinite(t).all() for t in state.values()):
        raise ValueError('Checkpoint must contain a finite tensor state dictionary.')
    model.load_state_dict(state, strict=True)
    return RecurrentPolicy(model, identity=manifest['weights_sha256'], provenance=provenance, feature_schema=feature_schema)


def sample_participation(values, epsilon, generator):
    """Offline training primitive: executed-action marginal after exploration flips.

    This is an explicit corrected convention, not an assertion about official code.
    No optimizer or benchmark training entry point is provided.
    """
    if (not isinstance(values, torch.Tensor) or not values.is_floating_point() or values.ndim != 1 or not len(values) or
            not torch.isfinite(values).all() or (values < 0).any() or (values > 1).any()):
        raise ValueError('Invalid potential tensor.')
    if type(epsilon) not in (float, int) or not 0 <= epsilon <= 1:
        raise ValueError('Invalid exploration rate.')
    latent = torch.bernoulli(values, generator=generator)
    flips = torch.bernoulli(torch.full_like(values, epsilon), generator=generator)
    actions = (latent - flips).abs()
    distribution = torch.distributions.Bernoulli(epsilon + (1 - 2 * epsilon) * values)
    return actions, distribution.log_prob(actions).sum()
