"""Pinned MMLU sources, designated split roles, and offline preparation.

auxiliary_train -> train; validation/test retain their source roles. Dev is
reserved for potential demonstrations and is never controller training data.
"""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import ssl
import unicodedata
from urllib.request import urlopen

import certifi
import numpy as np
import yaml

from .arithmetic_data import ROOT, digest, object_hash, _json, _write_json, _write_rows
from .benchmarks import BenchmarkItem

SCHEMA_VERSION = 1
SOURCE_LOCK = ROOT / 'configs/mmlu_sources.yaml'
DEFAULT_CACHE = ROOT / 'data/published/mmlu'
SOURCE_SPLITS = ('auxiliary_train', 'dev', 'validation', 'test')
SPLITS = ('train', 'validation', 'test')
ARTIFACT_SPLITS = (*SPLITS, 'reserved_dev')
PROJECT_SPLIT = {'auxiliary_train': 'train', 'dev': 'reserved_dev', 'validation': 'validation', 'test': 'test'}


def read_lock(path: Path = SOURCE_LOCK) -> dict:
    lock = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if (lock.get('schema_version') != SCHEMA_VERSION or lock.get('repository') != 'cais/mmlu'
            or lock.get('configuration') != 'all' or lock.get('formatting_version') != 1
            or not re.fullmatch(r'[a-f0-9]{40}', lock.get('revision', ''))
            or set(lock.get('files', {})) != set(SOURCE_SPLITS)):
        raise ValueError('Unsupported MMLU source lock.')
    subjects = lock.get('subjects')
    if not isinstance(subjects, list) or not subjects or any(not isinstance(s, str) or not s for s in subjects) or len(set(subjects)) != len(subjects):
        raise ValueError('MMLU source lock needs distinct subject names.')
    for split, spec in lock['files'].items():
        if (spec['path'] != f'all/{split}-00000-of-00001.parquet'
                or type(spec['count']) is not int or spec['count'] < 1
                or not re.fullmatch(r'[a-f0-9]{64}', spec['sha256'])):
            raise ValueError('Invalid MMLU file lock.')
    return lock


def fetch_sources(cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> dict:
    lock, cache = read_lock(lock_path), Path(cache)
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    report = {}
    for split, spec in lock['files'].items():
        target = cache / f'{split}.parquet'
        if target.exists() and digest(target) == spec['sha256']:
            report[split] = 'verified_cached'
            continue
        cache.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.parquet.tmp')
        try:
            url = f"https://huggingface.co/datasets/{lock['repository']}/resolve/{lock['revision']}/{spec['path']}"
            with urlopen(url, timeout=60, context=context) as response, temporary.open('wb') as handle:
                while block := response.read(1024 * 1024):
                    handle.write(block)
            if digest(temporary) != spec['sha256']:
                raise ValueError(f'Checksum mismatch for MMLU/{split}; cache not replaced.')
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        report[split] = 'downloaded_verified'
    return report


def normalize_text(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def source_records(cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> dict:
    """Decode verified local bytes directly, without derived caches or worker processes."""
    from pyarrow.parquet import ParquetFile
    cache, lock = Path(cache), read_lock(lock_path)
    records = {}
    for split in SOURCE_SPLITS:
        spec, path = lock['files'][split], cache / f'{split}.parquet'
        if not path.is_file():
            raise ValueError(f'Missing {path}; run python -m experiments.prepare_mmlu fetch.')
        if digest(path) != spec['sha256']:
            raise ValueError(f'MMLU source checksum mismatch: {split}.')
        # Arrow is also used by Datasets. Direct batches avoid a separately cached
        # conversion and do not initialize PyTorch shared-memory workers.
        parquet = ParquetFile(path)
        if parquet.metadata.num_rows != spec['count']:
            raise ValueError(f'Unexpected MMLU source count: {split}.')
        data = itertools.chain.from_iterable(batch.to_pylist() for batch in parquet.iter_batches(batch_size=4096, use_threads=False))
        records[split] = []
        for index, row in enumerate(data):
            question, choices, answer, subject = (row.get(k) for k in ('question', 'choices', 'answer', 'subject'))
            if (not isinstance(question, str) or not question.strip() or not isinstance(choices, list)
                    or len(choices) != 4 or any(not isinstance(c, str) or not c.strip() for c in choices)
                    or type(answer) is not int or not 0 <= answer < 4):
                raise ValueError(f'Invalid MMLU question/choices/answer at {split}:{index}.')
            if split == 'auxiliary_train' and subject in (None, ''):
                subject = None
            elif subject not in lock['subjects']:
                raise ValueError(f'Invalid MMLU subject at {split}:{index}.')
            question, choices = question.strip(), [c.strip() for c in choices]
            formatted = question + '\n\nOptions:\n' + '\n'.join(f'{label}. {c}' for label, c in zip('ABCD', choices))
            provenance = {'dataset': lock['repository'], 'configuration': lock['configuration'],
                          'revision': lock['revision'], 'source_split': split, 'source_row': index,
                          'subject': subject, 'source_sha256': spec['sha256'], 'formatting_version': 1,
                          'question_options_sha256': object_hash({'question': question, 'choices': choices})}
            item = BenchmarkItem(f"mmlu:{lock['revision']}:{split}:{index}", formatted, 'ABCD'[answer],
                                 PROJECT_SPLIT[split], provenance)
            records[split].append({'item': item, 'stem': normalize_text(question),
                                   'fingerprint': object_hash([normalize_text(question), sorted(map(normalize_text, choices))]),
                                   'correct_choice': normalize_text(choices[answer])})
        if len(records[split]) != spec['count']:
            raise ValueError(f'Unexpected MMLU source count: {split}.')
        if split != 'auxiliary_train' and {r['item'].provenance['subject'] for r in records[split]} != set(lock['subjects']):
            raise ValueError(f'Unexpected MMLU subject coverage: {split}.')
    return records


def partition_records(records: dict) -> tuple[dict, dict]:
    """Linear indexed audit; test takes precedence over validation, dev, and train."""
    retained, exclusions, higher = {}, {}, {}
    for split in ('test', 'validation', 'dev', 'auxiliary_train'):
        accepted, excluded = [], []
        for record in records[split]:
            key, item = record['fingerprint'], record['item']
            if key in higher:
                excluded.append({'item_id': item.item_id, 'fingerprint': key, 'matching_higher_priority_ids': higher[key]})
            else:
                accepted.append(item)
        retained[PROJECT_SPLIT[split]] = accepted
        exclusions[split] = excluded
        groups = defaultdict(list)
        for record in records[split]:
            groups[record['fingerprint']].append(record['item'].item_id)
        for key, ids in groups.items():
            higher.setdefault(key, ids)
    all_groups, stems = defaultdict(list), defaultdict(lambda: defaultdict(list))
    duplicates = {}
    for split in SOURCE_SPLITS:
        groups = defaultdict(list)
        for record in records[split]:
            item, key = record['item'], record['fingerprint']
            groups[key].append(item.item_id)
            all_groups[key].append(record)
            stems[record['stem']][key].append(item.item_id)
        duplicates[split] = [ids for key, ids in sorted(groups.items()) if len(ids) > 1]
    conflicts = [{'fingerprint': key, 'item_ids': [r['item'].item_id for r in rows]}
                 for key, rows in sorted(all_groups.items()) if len({r['correct_choice'] for r in rows}) > 1]
    stem_variants = [{'stem_sha256': hashlib.sha256(stem.encode()).hexdigest(),
                      'task_groups': [ids for _, ids in sorted(groups.items())]}
                     for stem, groups in sorted(stems.items()) if len(groups) > 1]
    audit = {'policy': 'test_validation_reserved_dev_auxiliary_train_precedence_v1',
             'grouping': 'NFKC_casefold_whitespace_stem_sorted_choices_v1',
             'source_membership': {s: [r['item'].item_id for r in records[s]] for s in SOURCE_SPLITS},
             'membership': {s: [i.item_id for i in retained[s]] for s in ARTIFACT_SPLITS},
             'source_counts': {s: len(records[s]) for s in SOURCE_SPLITS},
             'counts': {s: len(retained[s]) for s in ARTIFACT_SPLITS},
             'subject_counts': {s: dict(sorted(Counter(i.provenance['subject'] for i in retained[s]
                                                      if i.provenance['subject'] is not None).items())) for s in ARTIFACT_SPLITS},
             'missing_subject_counts': {s: sum(i.provenance['subject'] is None for i in retained[s]) for s in ARTIFACT_SPLITS},
             'exclusions': exclusions, 'duplicate_groups': duplicates,
             'conflicting_reference_tasks': conflicts, 'same_stem_different_choices': stem_variants}
    return retained, audit


def _public(item: BenchmarkItem) -> dict:
    return {'item_id': item.item_id, 'question': item.question, 'split': item.split, 'provenance': item.provenance}


def prepare_data(output: Path, cache: Path = DEFAULT_CACHE, lock_path: Path = SOURCE_LOCK) -> dict:
    output, cache, lock_path = Path(output).resolve(), Path(cache).resolve(), Path(lock_path).resolve()
    if output.exists():
        raise ValueError('MMLU preparation already exists; use a fresh directory.')
    parts, audit = partition_records(source_records(cache, lock_path))
    output.mkdir(parents=True)
    files = {}
    for split in ARTIFACT_SPLITS:
        for kind in ('questions', 'references'):
            rows = [_public(i) if kind == 'questions' else {'item_id': i.item_id, 'reference': i.reference} for i in parts[split]]
            filename = f'mmlu_{split}_{kind}.jsonl'
            _write_rows(output / filename, rows)
            files[filename] = digest(output / filename)
    _write_json(output / 'splits.json', {'schema_version': SCHEMA_VERSION, **audit})
    files['splits.json'] = digest(output / 'splits.json')
    manifest = {'schema_version': SCHEMA_VERSION, 'benchmark': 'mmlu', 'status': 'prepared',
                'source_lock': str(lock_path), 'source_lock_sha256': digest(lock_path), 'source': read_lock(lock_path),
                'cache': str(cache), 'files': files, 'counts': {'mmlu': audit['counts']},
                'option_labels': 'ABCD', 'few_shot_demonstrations': False}
    _write_json(output / 'manifest.json', manifest)
    return manifest


def check_preparation(output: Path) -> dict:
    output = Path(output).resolve()
    manifest = _json(output / 'manifest.json')
    filenames = {'splits.json'} | {f'mmlu_{s}_{k}.jsonl' for s in ARTIFACT_SPLITS for k in ('questions', 'references')}
    if (manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('benchmark') != 'mmlu'
            or manifest.get('status') != 'prepared' or set(manifest.get('files', {})) != filenames
            or manifest.get('option_labels') != 'ABCD' or manifest.get('few_shot_demonstrations') is not False):
        raise ValueError('Unsupported or incomplete MMLU preparation.')
    for filename, expected in manifest['files'].items():
        if digest(output / filename) != expected:
            raise ValueError(f'MMLU artifact hash mismatch: {filename}.')
    lock_path = Path(manifest['source_lock'])
    if digest(lock_path) != manifest['source_lock_sha256'] or read_lock(lock_path) != manifest['source']:
        raise ValueError('MMLU source lock changed.')
    parts, audit = partition_records(source_records(Path(manifest['cache']), lock_path))
    if _json(output / 'splits.json') != {'schema_version': SCHEMA_VERSION, **audit} or manifest['counts'] != {'mmlu': audit['counts']}:
        raise ValueError('MMLU split/source mapping mismatch.')
    for split in ARTIFACT_SPLITS:
        for kind in ('questions', 'references'):
            expected = (_public(i) if kind == 'questions' else {'item_id': i.item_id, 'reference': i.reference} for i in parts[split])
            with (output / f'mmlu_{split}_{kind}.jsonl').open(encoding='utf-8') as handle:
                actual = (json.loads(line) for line in handle)
                sentinel = object()
                if any(a != b for a, b in itertools.zip_longest(actual, expected, fillvalue=sentinel)):
                    raise ValueError('MMLU prepared records differ from locked source mapping.')
    return manifest


def prepared_items(output: Path, name: str = 'mmlu', split: str = 'test', limit: int | None = None,
                   seed: int = 42, *, checked: bool = False) -> list[BenchmarkItem]:
    if name != 'mmlu' or split not in SPLITS:
        raise ValueError('Use MMLU train/validation/test; dev is reserved, not training.')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Selection seed must be an integer in [0, 2**32).')
    output = Path(output).resolve()
    manifest = _json(output / 'manifest.json') if checked else check_preparation(output)
    with (output / f'mmlu_{split}_questions.jsonl').open(encoding='utf-8') as handle:
        public = [json.loads(line) for line in handle]
    with (output / f'mmlu_{split}_references.jsonl').open(encoding='utf-8') as handle:
        refs = {r['item_id']: r['reference'] for r in map(json.loads, handle)}
    if limit is not None and (type(limit) is not int or not 1 <= limit <= len(public)):
        raise ValueError('Limit must be positive and cannot exceed partition size.')
    order = np.random.default_rng(seed).permutation(len(public)).tolist()
    selected = order if limit is None else order[:limit]
    preparation_hash = digest(output / 'manifest.json')
    return [BenchmarkItem(r['item_id'], r['question'], refs[r['item_id']], split,
                          {**r['provenance'], 'selection_seed': seed, 'preparation_sha256': preparation_hash,
                           'partition_manifest_sha256': manifest['files']['splits.json']})
            for r in (public[i] for i in selected)]
