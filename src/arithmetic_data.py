"""Pinned arithmetic releases and offline, question-grouped preparation.

Only fetch_sources uses the network. No credentials or inference clients are used.
Published test membership is preserved; matching development records are excluded.
"""
from dataclasses import replace
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import ssl
import unicodedata
from urllib.request import urlopen

import numpy as np
import yaml
import certifi

from .benchmarks import BenchmarkItem
from .evaluation import normalize_number

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LOCK = ROOT / 'configs/arithmetic_sources.yaml'
DEFAULT_CACHE = ROOT / 'data/published'
SPLITS = ('train', 'validation', 'test')
NAMES = ('multi_arith', 'svamp')
SCHEMA_VERSION = 1


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def question_group(question: str) -> str:
    normalized = ' '.join(unicodedata.normalize('NFKC', question).casefold().split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def canonical_reference(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError('Reference must be a complete finite numerical value.')
    text = str(value).strip()
    if not re.fullmatch(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?', text):
        raise ValueError('Reference must be a complete finite numerical value.')
    try:
        number = Decimal(text)
        if not number.is_finite() or abs(number.adjusted()) > 1000:
            raise ValueError('Reference is not a supported finite number.')
        result = normalize_number(format(number, 'f'))
    except InvalidOperation:
        raise ValueError('Invalid numerical reference.') from None
    if result is None:
        raise ValueError('Invalid numerical reference.')
    return result


def read_lock(path: Path = SOURCE_LOCK) -> dict:
    lock = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if lock.get('schema_version') != SCHEMA_VERSION or set(lock.get('sources', {})) != set(NAMES):
        raise ValueError('Unsupported arithmetic source lock.')
    for name, source in lock['sources'].items():
        if (not re.fullmatch(r'[0-9a-f]{40}', source['revision'])
                or source['repository'] != {'multi_arith': 'ChilleD/MultiArith', 'svamp': 'ChilleD/SVAMP'}[name]
                or source['configuration'] != 'default' or source['formatting_version'] != 1
                or set(source['files']) != {'train', 'test'}):
            raise ValueError('Invalid pinned source.')
        for split, spec in source['files'].items():
            if (spec['path'] != f'{split}.json'
                    or type(spec['count']) is not int or spec['count'] < 1
                    or not re.fullmatch(r'[0-9a-f]{64}', spec['sha256'])):
                raise ValueError('Invalid source file lock.')
    return lock


def fetch_sources(cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK,
                  names: tuple[str, ...] = NAMES) -> dict:
    """Explicit public download, checksum before installation, no credential loading."""
    lock = read_lock(lock_path)
    report = {}
    # python.org macOS installs may lack a system CA bundle. Add maintained
    # public roots without disabling certificate or hostname verification.
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    for name in names:
        source = lock['sources'][name]
        for split, spec in source['files'].items():
            target = Path(cache) / name / f'{split}.json'
            if target.exists() and digest(target) == spec['sha256']:
                report[f'{name}/{split}'] = 'verified_cached'
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{source['repository']}/resolve/{source['revision']}/{spec['path']}"
            with urlopen(url, timeout=60, context=context) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != spec['sha256']:
                raise ValueError(f'Checksum mismatch for {name}/{split}; cache not replaced.')
            temporary = target.with_suffix('.json.tmp')
            try:
                temporary.write_bytes(content)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            report[f'{name}/{split}'] = 'downloaded_verified'
    return report


def source_items(name: str, cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> dict:
    if name not in NAMES:
        raise ValueError('Unknown arithmetic benchmark.')
    source = read_lock(lock_path)['sources'][name]
    items, identities = {}, set()
    for split, spec in source['files'].items():
        path = Path(cache) / name / f'{split}.json'
        if not path.is_file():
            raise ValueError(f'Missing {path}; run python -m experiments.prepare_arithmetic fetch.')
        if digest(path) != spec['sha256']:
            raise ValueError(f'Checksum mismatch: {path}. Run fetch to restore the pinned file.')
        rows = json.loads(path.read_text(encoding='utf-8'), parse_float=Decimal)
        if not isinstance(rows, list) or len(rows) != spec['count']:
            raise ValueError(f'Unexpected source count for {name}/{split}.')
        items[split] = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError('Expected a source record object.')
            if name == 'multi_arith':
                question, reference, original_id = row.get('question'), row.get('final_ans'), None
            else:
                body, tail = row.get('Body'), row.get('Question')
                if not all(isinstance(v, str) and v.strip() for v in (body, tail)):
                    raise ValueError('SVAMP needs nonempty Body and Question.')
                question, reference, original_id = body.strip() + '\n' + tail.strip(), row.get('Answer'), row.get('ID')
                if not isinstance(original_id, str) or not original_id.strip() or original_id in identities:
                    raise ValueError('Missing or duplicate SVAMP source ID.')
                identities.add(original_id)
            if not isinstance(question, str) or not question.strip():
                raise ValueError('Question must be nonempty text.')
            question = question.strip()
            identifier = original_id if original_id is not None else str(index)
            provenance = {'dataset': source['repository'], 'configuration': source['configuration'],
                          'revision': source['revision'], 'source_split': split, 'source_row': index,
                          'source_id': original_id, 'source_sha256': spec['sha256'],
                          'formatting_version': source['formatting_version'],
                          'question_sha256': hashlib.sha256(question.encode('utf-8')).hexdigest()}
            items[split].append(BenchmarkItem(f"{name}:{source['revision']}:{split}:{identifier}",
                                             question, canonical_reference(reference), split, provenance))
    return items


def partition_source(items: dict, partition_seed: int = 42, validation_fraction: float = .2) -> tuple[dict, dict]:
    if type(partition_seed) is not int or not 0 <= partition_seed < 2**32:
        raise ValueError('Partition seed must be an integer in [0, 2**32).')
    if not isinstance(validation_fraction, (float, int)) or isinstance(validation_fraction, bool) or not 0 < validation_fraction < 1:
        raise ValueError('Validation fraction must lie between zero and one.')
    test_groups = {question_group(i.question) for i in items['test']}
    excluded = [i for i in items['train'] if question_group(i.question) in test_groups]
    remaining = [i for i in items['train'] if question_group(i.question) not in test_groups]
    groups = {}
    for item in remaining:
        groups.setdefault(question_group(item.question), []).append(item)
    if len(groups) < 2:
        raise ValueError('At least two independent training question groups are required.')
    keys = sorted(groups)
    order = np.random.default_rng(partition_seed).permutation(len(keys))
    target = max(1, int(len(remaining) * validation_fraction))
    validation_ids = set()
    # Keep at least one group for training, including tiny synthetic fixtures.
    for index in order[:-1]:
        validation_ids.update(i.item_id for i in groups[keys[index]])
        if len(validation_ids) >= target:
            break
    partitions = {'train': [], 'validation': [], 'test': items['test']}
    for item in remaining:
        split = 'validation' if item.item_id in validation_ids else 'train'
        partitions[split].append(replace(item, split=split))
    duplicates = {}
    for split in ('train', 'test'):
        by_text = {}
        for item in items[split]:
            by_text.setdefault(question_group(item.question), []).append(item.item_id)
        duplicates[split] = [ids for _, ids in sorted(by_text.items()) if len(ids) > 1]
    audit = {'policy': 'preserve_published_test_exclude_matching_train_v1',
             'grouping': 'NFKC_casefold_collapsed_whitespace_sha256_v1',
             'partition_seed': partition_seed, 'validation_fraction': validation_fraction,
             'validation_target': target, 'eligible_training_records': len(remaining),
             'source_counts': {s: len(v) for s, v in items.items()},
             'counts': {s: len(v) for s, v in partitions.items()},
             'excluded_train_test_overlaps': [{'item_id': i.item_id, 'question_group': question_group(i.question),
                 'matching_test_ids': [t.item_id for t in items['test'] if question_group(t.question) == question_group(i.question)]}
                 for i in excluded], 'duplicate_groups': duplicates}
    return partitions, audit


def _json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, value) -> None:
    with path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open('x', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def prepare_data(output: Path, cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK,
                 partition_seed: int = 42, validation_fraction: float = .2) -> dict:
    """Validate both benchmarks before writing; manifest.json is the completion marker."""
    output, cache, lock_path = Path(output).resolve(), Path(cache).resolve(), Path(lock_path).resolve()
    if output.exists():
        raise ValueError('Preparation output already exists; use a fresh directory.')
    sources, partitions, audits = {}, {}, {}
    for name in NAMES:
        sources[name] = source_items(name, cache, lock_path)
        partitions[name], audits[name] = partition_source(sources[name], partition_seed, validation_fraction)
    group_maps = {}
    for name in NAMES:
        group_maps[name] = {}
        for split in SPLITS:
            for item in partitions[name][split]:
                group_maps[name].setdefault(question_group(item.question), []).append({'item_id': item.item_id, 'split': split})
    overlap = [{'question_group': key, **{n: group_maps[n][key] for n in NAMES}}
               for key in sorted(set(group_maps[NAMES[0]]) & set(group_maps[NAMES[1]]))]
    output.mkdir(parents=True)
    files = {}
    membership = {}
    for name in NAMES:
        membership[name] = {}
        for split in SPLITS:
            items = partitions[name][split]
            public = [{'item_id': i.item_id, 'question': i.question, 'split': i.split, 'provenance': i.provenance} for i in items]
            refs = [{'item_id': i.item_id, 'reference': i.reference} for i in items]
            for suffix, rows in (('questions', public), ('references', refs)):
                filename = f'{name}_{split}_{suffix}.jsonl'
                _write_rows(output / filename, rows)
                files[filename] = digest(output / filename)
            membership[name][split] = [i.item_id for i in items]
    split_manifest = {'schema_version': SCHEMA_VERSION, 'source_lock_sha256': digest(lock_path),
                      'audits': audits, 'membership': membership, 'cross_benchmark_overlap': overlap}
    _write_json(output / 'splits.json', split_manifest)
    files['splits.json'] = digest(output / 'splits.json')
    manifest = {'schema_version': SCHEMA_VERSION, 'status': 'prepared', 'source_lock': str(lock_path),
                'source_lock_sha256': digest(lock_path), 'cache': str(cache),
                'partition_seed': partition_seed, 'validation_fraction': validation_fraction,
                'sources': read_lock(lock_path), 'files': files,
                'counts': {n: audits[n]['counts'] for n in NAMES}}
    _write_json(output / 'manifest.json', manifest)
    return manifest


def check_preparation(output: Path) -> dict:
    """Offline reconciliation against locked raw sources, not only mutable file hashes."""
    output = Path(output).resolve()
    manifest = _json(output / 'manifest.json')
    expected_files = {'splits.json'} | {f'{n}_{s}_{kind}.jsonl' for n in NAMES for s in SPLITS for kind in ('questions', 'references')}
    if (manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('status') != 'prepared'
            or set(manifest.get('files', {})) != expected_files):
        raise ValueError('Unsupported or incomplete preparation manifest.')
    for filename, expected in manifest['files'].items():
        if digest(output / filename) != expected:
            raise ValueError(f'Prepared artifact hash mismatch: {filename}.')
    lock_path = Path(manifest['source_lock'])
    if digest(lock_path) != manifest['source_lock_sha256'] or read_lock(lock_path) != manifest['sources']:
        raise ValueError('Source lock changed.')
    split_manifest = _json(output / 'splits.json')
    if split_manifest.get('schema_version') != SCHEMA_VERSION or split_manifest['source_lock_sha256'] != digest(lock_path):
        raise ValueError('Split source lock mismatch.')
    group_maps = {}
    for name in NAMES:
        expected, audit = partition_source(source_items(name, Path(manifest['cache']), lock_path),
                                           manifest['partition_seed'], manifest['validation_fraction'])
        if audit != split_manifest['audits'][name] or audit['counts'] != manifest['counts'][name]:
            raise ValueError('Partition audit mismatch.')
        group_maps[name] = {}
        for split in SPLITS:
            items = expected[split]
            if split_manifest['membership'][name][split] != [i.item_id for i in items]:
                raise ValueError('Frozen membership differs from source partition.')
            public = [{'item_id': i.item_id, 'question': i.question, 'split': i.split, 'provenance': i.provenance} for i in items]
            refs = [{'item_id': i.item_id, 'reference': i.reference} for i in items]
            if (_rows(output / f'{name}_{split}_questions.jsonl') != public
                    or _rows(output / f'{name}_{split}_references.jsonl') != refs):
                raise ValueError('Prepared records differ from locked source mapping.')
            for item in items:
                group_maps[name].setdefault(question_group(item.question), []).append({'item_id': item.item_id, 'split': split})
    overlap = [{'question_group': key, **{n: group_maps[n][key] for n in NAMES}}
               for key in sorted(set(group_maps[NAMES[0]]) & set(group_maps[NAMES[1]]))]
    if overlap != split_manifest['cross_benchmark_overlap']:
        raise ValueError('Cross-benchmark audit mismatch.')
    return manifest


def prepared_items(output: Path, name: str, split: str, limit: int | None = None,
                   seed: int = 42, *, checked: bool = False) -> list[BenchmarkItem]:
    if name not in NAMES or split not in SPLITS:
        raise ValueError('Use an arithmetic benchmark and train/validation/test split.')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Selection seed must be an integer in [0, 2**32).')
    output = Path(output).resolve()
    manifest = _json(output / 'manifest.json') if checked else check_preparation(output)
    public = _rows(output / f'{name}_{split}_questions.jsonl')
    references = {row['item_id']: row['reference'] for row in _rows(output / f'{name}_{split}_references.jsonl')}
    if limit is not None and (type(limit) is not int or not 1 <= limit <= len(public)):
        raise ValueError('Limit must be positive and cannot exceed partition size.')
    order = np.random.default_rng(seed).permutation(len(public)).tolist()
    selected = order if limit is None else order[:limit]
    return [BenchmarkItem(row['item_id'], row['question'], references[row['item_id']], split,
                          {**row['provenance'], 'selection_seed': seed,
                           'preparation_sha256': digest(output / 'manifest.json'),
                           'partition_manifest_sha256': manifest['files']['splits.json']})
            for row in (public[i] for i in selected)]
