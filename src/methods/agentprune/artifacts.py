"""Canonical JSON artifacts: no executable pickle, immutable identities, atomic commits."""
import hashlib
import json
import os
from pathlib import Path
from contextlib import contextmanager


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def seal(value):
    return dict(value, sha256=identity(value))


def verified(value):
    payload = {k: v for k, v in value.items() if k != 'sha256'}
    if identity(payload) != value.get('sha256'):
        raise ValueError('Artifact checksum mismatch.')
    return payload


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def writer(root):
    path = Path(root)/'writer.lock'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        path.unlink()


def source_identity():
    root = Path(__file__).resolve().parents[3]
    paths = list(Path(__file__).parent.glob('*.py')) + [root/p for p in (
        'experiments/agentprune.py', 'src/openai_client.py', 'src/llm_client.py',
        'src/evaluation.py', 'src/code_support.py', 'src/code_evaluator.py',
        'src/single_agent_poc.py', 'src/arithmetic_data.py', 'src/mmlu_data.py', 'src/humaneval_data.py',
        'src/bounded_process.py', 'containers/humaneval/worker.py', 'configs/humaneval_sources_v2.yaml',
        'configs/openai_rate_limits.json', 'research/openai_rate_limits/2026-12-01_gpt4o_mini_dashboard.png')]
    return identity({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
