"""Pinned local MiniLM artifacts; fetching is an explicit non-inference action."""
import hashlib
from pathlib import Path
import ssl
import tempfile
import urllib.request

import numpy as np
import certifi

from ...paired_execution import read_json


def _hash(path, spec):
    if 'sha256' in spec:
        hasher = hashlib.sha256()
    else:
        hasher = hashlib.sha1()
        hasher.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_artifacts(root, spec):
    root = Path(root)
    expected = spec['files']
    files = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if files != set(expected):
        raise ValueError('Encoder artifact set mismatch; explicitly fetch the pinned snapshot.')
    for name, info in expected.items():
        path = root / name
        if path.stat().st_size != info['size'] or _hash(path, info) != info.get('sha256', info.get('git_blob_sha1')):
            raise ValueError('Encoder artifact hash mismatch: ' + name)
    return dict(model=spec['model'], revision=spec['revision'], dimension=spec['dimension'],
                device='cpu', dtype='float32', max_seq_length=spec['max_seq_length'], files=expected)


def fetch(root, spec):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, info in spec['files'].items():
        target = root / name
        if target.exists():
            if target.stat().st_size != info['size'] or _hash(target, info) != info.get('sha256', info.get('git_blob_sha1')):
                raise ValueError('Existing encoder file differs; preserve it and choose a fresh output directory.')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{spec['model']}/resolve/{spec['revision']}/{name}"
        with tempfile.TemporaryDirectory() as temporary:
            download = Path(temporary) / 'artifact'
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(url, timeout=60, context=context) as response, download.open('wb') as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            if download.stat().st_size != info['size'] or _hash(download, info) != info.get('sha256', info.get('git_blob_sha1')):
                raise ValueError('Downloaded encoder artifact hash mismatch.')
            # Exclusive destination; no concurrent writer may replace existing evidence.
            with target.open('xb') as handle, download.open('rb') as source:
                while chunk := source.read(1024 * 1024):
                    handle.write(chunk)
    return verify_artifacts(root, spec)


class MiniLMEncoder:
    def __init__(self, root, spec):
        self.identity = verify_artifacts(root, spec)
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(Path(root).resolve()), device='cpu', local_files_only=True,
                                         trust_remote_code=False)
        self.model.float().eval()
        self.model.max_seq_length = spec['max_seq_length']
        if self.model.get_embedding_dimension() != spec['dimension']:
            raise ValueError('Unexpected encoder dimension.')

    def encode(self, texts):
        # Do not silently truncate descriptors to a different meaning.
        tokens = self.model.tokenizer(texts, truncation=False)['input_ids']
        if any(len(t) > self.model.max_seq_length for t in tokens):
            raise ValueError('Descriptor exceeds pinned encoder token limit.')
        values = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=False,
                                   show_progress_bar=False, batch_size=32)
        return np.asarray(values, dtype=np.float32)
