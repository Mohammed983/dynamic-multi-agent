"""Audited real MiniLM adapter. No fetch, remote code, or fixture fallback."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np

from .features import normalized
from .schemas import fingerprint

ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = ROOT / 'configs/todycomm/encoder_v1.json'
DEFAULT_ROOT = ROOT / 'data/published/dytopo/minilm_1110a243'
REGRESSION_PATH = ROOT / 'tests/fixtures/todycomm/minilm_v1.json'
PREPROCESSING = 'minilm_prefix_256_l2_cpu_float32_v1'


def specification():
    return json.loads(SPEC_PATH.read_text())


def verify_artifacts(root=DEFAULT_ROOT):
    """Verify exact regular-file tree and runtime versions before importing models."""
    root, spec = Path(root), specification()
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Encoder must be a real local directory.')
    paths = list(root.rglob('*'))
    if any(p.is_symlink() for p in paths):
        raise ValueError('Encoder symlinks are not accepted.')
    if {str(p.relative_to(root)) for p in paths if p.is_file()} != set(spec['files']):
        raise ValueError('Encoder artifact set mismatch.')
    for name, item in spec['files'].items():
        path = root / name
        if path.stat().st_size != item['size'] or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Encoder artifact hash mismatch: ' + name)
    actual = {name: importlib.metadata.version(name) for name in spec['packages']}
    if actual != spec['packages']:
        raise ValueError('Encoder package versions differ from the resolved runtime lock.')
    if spec['runtime'] != dict(python=platform.python_version(),system=platform.system(),machine=platform.machine()):
        raise ValueError('Encoder runtime platform differs from the audited numeric regression environment.')
    return fingerprint(spec)


class MiniLMEncoder:
    dimension = 384

    def __init__(self, root=DEFAULT_ROOT):
        self.identity = verify_artifacts(root)
        spec = specification()
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(Path(root).resolve()), device='cpu',
                                         local_files_only=True, trust_remote_code=False)
        self.model.float().eval()
        self.model.max_seq_length = spec['max_seq_length']
        if self.model.get_embedding_dimension() != self.dimension:
            raise ValueError('Real encoder dimension mismatch.')

    def encode(self, texts):
        if not isinstance(texts, (list, tuple)) or any(not isinstance(t, str) for t in texts):
            raise ValueError('Encoder accepts public text strings only.')
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        # Prefix truncation to 256 wordpieces (including special tokens) is an
        # explicit model convention frozen before training, not an overflow retry.
        result = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=False,
                                   show_progress_bar=False, batch_size=32)
        values = np.asarray(result, dtype=np.float32)
        if values.shape != (len(texts), self.dimension) or not np.isfinite(values).all():
            raise ValueError('Real encoder returned invalid vectors.')
        return normalized(values).astype(np.float32)


def check_regression(root=DEFAULT_ROOT):
    fixture = json.loads(REGRESSION_PATH.read_text())
    encoder = MiniLMEncoder(root)
    if fixture['encoder_identity'] != encoder.identity or fixture['preprocessing'] != PREPROCESSING:
        raise ValueError('Encoder regression identity mismatch.')
    values = encoder.encode(fixture['texts'])
    if not np.allclose(values, fixture['vectors'], atol=fixture['atol'], rtol=fixture['rtol']):
        raise ValueError('Real encoder numeric regression mismatch.')
    return dict(encoder_identity=encoder.identity, dimension=encoder.dimension,
                regression_texts=len(values), local_only=True, physical_api_attempts=0)
