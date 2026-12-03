"""Local-only embeddings, safe tensor checkpoints, and immutable file identities."""
import hashlib
import json
import importlib.metadata
import platform
from pathlib import Path
import re
from time import perf_counter
import torch

from ...arithmetic_data import digest, object_hash
from . import UPSTREAM_COMMIT, PROFILE
from .flow import Evolver
from .memory import TrajectoryMemory
from .prompts import ROLES, VERSION

ENCODER_LOCK = Path(__file__).resolve().parents[3] / "configs/st_evo_encoder.json"
DIMENSION = 384
ARCHITECTURE = dict(in_channels=384, hidden_channels=16, out_channels=16, depth=3,
                    num_sampling_steps=20, max_rounds=3, diffusion_batch_mul=4, latent_samples=100)


def text_key(text):
    return hashlib.sha256(text.encode()).hexdigest()


def embedding_texts(items):
    return sorted(set([r for roles in ROLES.values() for r in roles] + [i['question'] for i in items]))


def verify_snapshot(model_dir, revision):
    """Authenticate the local bytes against the repository's pinned model inventory."""
    model_dir = Path(model_dir).resolve()
    lock = json.loads(ENCODER_LOCK.read_text())
    if revision != lock['revision'] or not model_dir.is_dir():
        raise ValueError('Provide the pinned local MiniLM revision from configs/st_evo_encoder.json.')
    files = {str(p.relative_to(model_dir)): digest(p) for p in sorted(model_dir.rglob('*')) if p.is_file()}
    expected = {name: value['sha256'] for name, value in lock['files'].items()}
    if files != expected or any((model_dir/name).stat().st_size != value['size'] for name, value in lock['files'].items()):
        raise ValueError('MiniLM snapshot differs from the pinned file inventory.')
    return files


def encode_local(items, model_dir, revision, output):
    """Explicit local embedding compute; never fetch weights or call an inference API."""
    started = perf_counter()
    model_dir, output = Path(model_dir).resolve(), Path(output)
    files = verify_snapshot(model_dir, revision)
    if output.exists():
        raise ValueError('Embedding destination exists.')
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(model_dir), device='cpu', local_files_only=True, trust_remote_code=False)
    model.max_seq_length = 256
    model.float()
    texts = embedding_texts(items)
    values = model.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
    if values.shape != (len(texts), DIMENSION):
        raise ValueError('Expected 384-dimensional all-MiniLM embeddings.')
    artifact = dict(schema_version=1, model='sentence-transformers/all-MiniLM-L6-v2', revision=revision,
                    model_files=files, prompt_version=VERSION, fixture=False,
                    encoder_lock_sha256=digest(ENCODER_LOCK),
                    prompt_source_sha256=digest(Path(__file__).with_name("prompts.py")),
                    preprocessing=dict(max_seq_length=256, normalize_embeddings=False, device='cpu', dtype='float32'),
                    text_inventory_sha256=object_hash(sorted(text_key(t) for t in texts)),
                    python=platform.python_version(),
                    packages={p: importlib.metadata.version(p) for p in
                              ('sentence-transformers', 'transformers', 'torch', 'numpy', 'tokenizers',
                               'huggingface-hub', 'safetensors', 'scipy', 'scikit-learn')},
                    setup_compute_seconds=perf_counter()-started, setup_api_calls=0,
                    vectors={text_key(t): v.tolist() for t, v in zip(texts, values)})
    # Validation checks finite vectors and every exact text binding before publishing.
    validate_embeddings(artifact, items)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        json.dump(artifact, handle, sort_keys=True, allow_nan=False)
    return dict(embedding_sha256=digest(output), texts=len(texts), local_compute_only=True,
                setup_compute_seconds=artifact['setup_compute_seconds'], setup_api_calls=0)


def validate_embeddings(artifact, items, *, allow_fixture=False):
    if (artifact.get('schema_version') != 1 or artifact.get('model') != 'sentence-transformers/all-MiniLM-L6-v2'
            or not re.fullmatch('[a-f0-9]{40}', artifact.get('revision', ''))
            or artifact.get('prompt_version') != VERSION or (artifact.get('fixture') is not False and not allow_fixture)
            or not artifact.get('model_files')):
        raise ValueError('Invalid embedding model provenance; fixtures cannot authorize live work.')
    if not allow_fixture:
        lock = json.loads(ENCODER_LOCK.read_text())
        if (artifact.get('encoder_lock_sha256') != digest(ENCODER_LOCK)
                or artifact.get('prompt_source_sha256') != digest(Path(__file__).with_name('prompts.py'))
                or artifact['revision'] != lock['revision']
                or artifact['model_files'] != {k: v['sha256'] for k, v in lock['files'].items()}
                or artifact.get('preprocessing') != dict(max_seq_length=256, normalize_embeddings=False, device='cpu', dtype='float32')
                or not artifact.get('packages')
                or artifact.get('text_inventory_sha256') != object_hash(sorted(artifact['vectors']))):
            raise ValueError('Embedding snapshot/preprocessing provenance differs from the pinned encoder.')
    for text in embedding_texts(items):
        value = torch.tensor(artifact['vectors'].get(text_key(text), []), dtype=torch.float32)
        if value.shape != (DIMENSION,) or not torch.isfinite(value).all():
            raise ValueError('Missing or invalid exact-text embedding.')
    return artifact


def vectors(artifact, item):
    features = torch.tensor([artifact['vectors'][text_key(r)] for r in ROLES[item['answer_format']]], dtype=torch.float32)
    query = torch.tensor(artifact['vectors'][text_key(item['question'])], dtype=torch.float32)
    return features, query


def new_scheduler(seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return Evolver(**ARCHITECTURE)


def save_checkpoint(path, scheduler, memory, *, benchmark, provenance, seed, updates,
                    optimizer=None, training_complete=False, statistics=None):
    payload = dict(schema_version=1, profile=PROFILE, upstream_commit=UPSTREAM_COMMIT,
                   architecture=ARCHITECTURE, benchmark=benchmark, provenance=provenance,
                   seed=seed, updates=updates, training_complete=training_complete,
                   statistics=statistics or {},
                   weights=scheduler.state_dict(), memory=memory.items, memory_capacity=memory.capacity,
                   optimizer=optimizer.state_dict() if optimizer is not None else None,
                   rng_state=torch.get_rng_state(),
                   rng_policy='per_question_seed_sha256_plan_seed_batch_key_v1')
    path = Path(path)
    # Atomic checkpoint+cursor transaction. Old checkpoint survives a failed write.
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        with temporary.open('wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            import os
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, *, benchmark=None, require_trained=True):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('schema_version') != 1 or payload.get('profile') != PROFILE or
            payload.get('upstream_commit') != UPSTREAM_COMMIT or payload.get('architecture') != ARCHITECTURE
            or (benchmark is not None and payload['benchmark'] != benchmark)
            or (require_trained and (not payload.get('training_complete') or payload.get('updates', 0) < 1))):
        raise ValueError('Incompatible or untrained ST-EVO checkpoint.')
    scheduler = new_scheduler(payload['seed'])
    scheduler.load_state_dict(payload['weights'], strict=True)
    if any(not torch.isfinite(t).all() for t in scheduler.state_dict().values()):
        raise ValueError('Nonfinite scheduler checkpoint.')
    memory = TrajectoryMemory(payload['memory_capacity'], payload['memory'])
    if any(x['source_id'] not in payload['provenance']['training_keys'] for x in memory.items):
        raise ValueError('Checkpoint memory contains an unknown training source.')
    return scheduler, memory, payload


def tensor_fingerprint(scheduler, memory):
    h = hashlib.sha256()
    for name, value in scheduler.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    for item in memory.items:
        h.update(object_hash({k: v for k, v in item.items() if k not in {'key', 'latents'}}).encode())
        for value in [item['key'], *item['latents']]:
            h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()
