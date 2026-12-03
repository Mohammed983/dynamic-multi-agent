"""Original HumanEval tasks with frozen custom membership and private evaluator fields."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import ssl
from urllib.request import urlopen

import certifi
import numpy as np
import yaml

from .arithmetic_data import ROOT, digest, object_hash, question_group, _json, _rows, _write_json, _write_rows
from .benchmarks import BenchmarkItem

SOURCE_LOCK = ROOT / 'configs/humaneval_sources_v2.yaml'
DEFAULT_CACHE = ROOT / 'data/published/humaneval'
SPLITS = ('train', 'validation', 'test')
SCHEMA_VERSION = 1


def read_lock(path: Path = SOURCE_LOCK) -> dict:
    lock = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if (lock.get('schema_version') != 1 or lock.get('repository') != 'openai/human-eval'
            or lock.get('path') != 'data/HumanEval.jsonl.gz'
            or not re.fullmatch('[a-f0-9]{40}', lock.get('revision', ''))
            or not re.fullmatch('[a-f0-9]{64}', lock.get('sha256', ''))
            or type(lock.get('count')) is not int or lock['count'] < 3
            or set(lock.get('split_counts', {})) != set(SPLITS)
            or any(type(n) is not int or n < 1 for n in lock['split_counts'].values())
            or sum(lock['split_counts'].values()) != lock['count']
            or type(lock.get('partition_seed')) is not int or not 0 <= lock['partition_seed'] < 2**32):
        raise ValueError('Invalid HumanEval source/split lock.')
    if 'split_membership' in lock or 'split_policy' in lock:
        members = lock.get('split_membership')
        if (lock.get('split_policy') != 'explicit_task_membership_v2' or not isinstance(members, dict)
                or set(members) != set(SPLITS) or any(not isinstance(members[s], list)
                or len(members[s]) != lock['split_counts'][s] for s in SPLITS)):
            raise ValueError('Invalid explicit HumanEval split membership.')
        ids = [i for s in SPLITS for i in members[s]]
        if (any(not isinstance(i, str) or not re.fullmatch(r'HumanEval/\d+', i) for i in ids)
                or len(set(ids)) != lock['count']):
            raise ValueError('Explicit HumanEval splits must contain unique task IDs.')
    return lock


def fetch_sources(cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> dict:
    lock, cache = read_lock(lock_path), Path(cache)
    path = cache / 'HumanEval.jsonl.gz'
    if path.exists() and digest(path) == lock['sha256']:
        return {'source': 'verified_cached'}
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    url = f"https://raw.githubusercontent.com/{lock['repository']}/{lock['revision']}/{lock['path']}"
    with urlopen(url, timeout=60, context=context) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != lock['sha256']:
        raise ValueError('HumanEval checksum mismatch; cache not replaced.')
    cache.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.gz.tmp')
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {'source': 'downloaded_verified'}


def source_tasks(cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> list[dict]:
    lock = read_lock(lock_path)
    path = Path(cache) / 'HumanEval.jsonl.gz'
    if not path.is_file():
        raise ValueError('Missing HumanEval source; run experiments.prepare_humaneval fetch.')
    if digest(path) != lock['sha256']:
        raise ValueError('HumanEval source checksum mismatch.')
    tasks = [json.loads(line) for line in gzip.decompress(path.read_bytes()).decode('utf-8').splitlines()]
    if len(tasks) != lock['count']:
        raise ValueError('Unexpected HumanEval source count.')
    ids, prompts = set(), set()
    for task in tasks:
        if any(not isinstance(task.get(k), str) or not task[k].strip() for k in ('task_id', 'prompt', 'entry_point', 'test', 'canonical_solution')):
            raise ValueError('HumanEval requires nonempty task fields.')
        if not re.fullmatch(r'HumanEval/\d+', task['task_id']) or task['task_id'] in ids:
            raise ValueError('Invalid or duplicate HumanEval task ID.')
        ids.add(task['task_id'])
        group = question_group(task['prompt'])
        if group in prompts:
            raise ValueError('Duplicate prompt groups prevent the declared leak-free split; review the source.')
        prompts.add(group)
        tree = ast.parse(task['prompt'])
        if not task['entry_point'].isidentifier() or not any(isinstance(n, ast.FunctionDef) and n.name == task['entry_point'] for n in tree.body):
            raise ValueError('HumanEval entry point does not match scaffold.')
        compile(task['prompt'] + task['canonical_solution'], '<canonical-syntax-only>', 'exec')
        compile(task['test'], '<test-syntax-only>', 'exec')
    return tasks


def materialize(cache: Path, lock_path: Path) -> tuple[dict, dict, dict]:
    lock, tasks = read_lock(lock_path), source_tasks(cache, lock_path)
    # Sort by numeric task ID before seeded partitioning; source order is audited
    # separately and never changed on disk.
    ordered = sorted(tasks, key=lambda t: int(t['task_id'].split('/')[1]))
    by_id = {t['task_id']: t for t in ordered}
    explicit = lock.get('split_membership')
    if explicit is not None and {i for s in SPLITS for i in explicit[s]} != set(by_id):
        raise ValueError('Explicit HumanEval membership differs from source task IDs.')
    permutation = np.random.default_rng(lock['partition_seed']).permutation(len(ordered)).tolist()
    public, private, offset = {}, {}, 0
    for split in SPLITS:
        selected = ([by_id[i] for i in explicit[split]] if explicit is not None else
                    [ordered[i] for i in permutation[offset:offset + lock['split_counts'][split]]])
        offset += len(selected)
        public[split] = [{'item_id': t['task_id'], 'question': t['prompt'], 'split': split,
                          'provenance': {'dataset': lock['repository'], 'revision': lock['revision'],
                                         'source_sha256': lock['sha256'], 'entry_point': t['entry_point'],
                                         'prompt_sha256': hashlib.sha256(t['prompt'].encode()).hexdigest()}} for t in selected]
        private[split] = [{k: t[k] for k in ('task_id', 'prompt', 'entry_point', 'test', 'canonical_solution')} for t in selected]
    membership = {'schema_version': 1, 'policy': ('explicit_task_membership_v2' if explicit is not None
                                                else 'custom_humaneval_task_split_v1'),
                  'partition_seed': lock['partition_seed'], 'counts': lock['split_counts'],
                  'source_order': [t['task_id'] for t in tasks],
                  'membership': {s: [t['item_id'] for t in public[s]] for s in SPLITS}}
    return public, private, membership


def prepare_data(output: Path, cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> dict:
    output, cache, lock_path = Path(output).resolve(), Path(cache).resolve(), Path(lock_path).resolve()
    if output.exists():
        raise ValueError('HumanEval preparation exists; use a fresh directory.')
    public, private, membership = materialize(cache, lock_path)
    output.mkdir(parents=True)
    files = {}
    for split in SPLITS:
        for kind, rows in (('questions', public[split]), ('evaluator', private[split])):
            filename = f'humaneval_{split}_{kind}.jsonl'
            _write_rows(output / filename, rows)
            files[filename] = digest(output / filename)
    _write_json(output / 'splits.json', membership)
    files['splits.json'] = digest(output / 'splits.json')
    manifest = {'schema_version': 1, 'benchmark': 'humaneval', 'status': 'prepared',
                'source_lock': str(lock_path), 'source_lock_sha256': digest(lock_path), 'source': read_lock(lock_path),
                'cache': str(cache), 'files': files, 'counts': {'humaneval': membership['counts']}}
    _write_json(output / 'manifest.json', manifest)
    return manifest


def check_preparation(output: Path) -> dict:
    output = Path(output).resolve()
    manifest = _json(output / 'manifest.json')
    files = {'splits.json'} | {f'humaneval_{s}_{k}.jsonl' for s in SPLITS for k in ('questions', 'evaluator')}
    if manifest.get('schema_version') != 1 or manifest.get('benchmark') != 'humaneval' or manifest.get('status') != 'prepared' or set(manifest.get('files', {})) != files:
        raise ValueError('Invalid HumanEval preparation manifest.')
    for filename, expected in manifest['files'].items():
        if digest(output / filename) != expected:
            raise ValueError(f'HumanEval artifact hash mismatch: {filename}.')
    lock_path = Path(manifest['source_lock'])
    if digest(lock_path) != manifest['source_lock_sha256'] or read_lock(lock_path) != manifest['source']:
        raise ValueError('HumanEval source lock changed.')
    public, private, membership = materialize(Path(manifest['cache']), lock_path)
    if _json(output / 'splits.json') != membership or manifest['counts'] != {'humaneval': membership['counts']}:
        raise ValueError('HumanEval split membership mismatch.')
    for split in SPLITS:
        if _rows(output / f'humaneval_{split}_questions.jsonl') != public[split] or _rows(output / f'humaneval_{split}_evaluator.jsonl') != private[split]:
            raise ValueError('HumanEval artifacts differ from locked source mapping.')
    return manifest


def prepared_items(output: Path, name: str = 'humaneval', split: str = 'test', limit: int | None = None,
                   seed: int = 42, *, checked: bool = False) -> list[BenchmarkItem]:
    if name != 'humaneval' or split not in SPLITS or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Invalid HumanEval benchmark, split, or selection seed.')
    output = Path(output).resolve()
    manifest = _json(output / 'manifest.json') if checked else check_preparation(output)
    rows = _rows(output / f'humaneval_{split}_questions.jsonl')
    if limit is not None and (type(limit) is not int or not 1 <= limit <= len(rows)):
        raise ValueError('Limit must be positive and cannot exceed partition size.')
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    preparation_hash = digest(output / 'manifest.json')
    return [BenchmarkItem(r['item_id'], r['question'], r['item_id'], split,
                          {**r['provenance'], 'selection_seed': seed, 'preparation_sha256': preparation_hash,
                           'partition_manifest_sha256': manifest['files']['splits.json']})
            for r in (rows[i] for i in (order if limit is None else order[:limit]))]


def evaluator_tasks(output: Path, split: str) -> dict:
    if split not in SPLITS:
        raise ValueError('Invalid HumanEval evaluator split.')
    check_preparation(output)
    return {t['task_id']: t for t in _rows(Path(output) / f'humaneval_{split}_evaluator.jsonl')}
