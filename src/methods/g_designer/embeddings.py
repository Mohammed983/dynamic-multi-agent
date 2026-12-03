"""Revision-bound, local-only MiniLM embeddings; never fetch weights implicitly."""
import hashlib
from pathlib import Path
import re

from ...arithmetic_data import object_hash


def inventory(root):
    root = Path(root).resolve()
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if not files:
        raise ValueError('Local MiniLM snapshot is unavailable.')
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


class Encoder:
    def __init__(self, root, revision, expected_files):
        if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision):
            raise ValueError('A full embedding-model revision is required.')
        if inventory(root) != expected_files:
            raise ValueError('Embedding snapshot differs from its artifact manifest.')
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(Path(root).resolve()), local_files_only=True, device='cpu')
        self.identity = dict(model='sentence-transformers/all-MiniLM-L6-v2', revision=revision,
                             files_sha256=object_hash(expected_files))
        self.cache = {}

    def encode(self, text):
        import torch
        if text not in self.cache:
            value = torch.as_tensor(self.model.encode(text), dtype=torch.float32)
            if value.shape != (384,) or not torch.isfinite(value).all():
                raise ValueError('Invalid MiniLM embedding.')
            self.cache[text] = value
        return self.cache[text].clone()
