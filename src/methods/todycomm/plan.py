"""Frozen 282-item cohort import and method-specific offline preparation."""
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import yaml

from ... import single_agent_poc as poc
from . import BLOCKERS, IMPLEMENTATION, SEMANTICS
from .features import FEATURE_SCHEMA
from .prompts import PROMPT_VERSION
from .schemas import Settings, Task, canonical, fingerprint

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'configs/todycomm/controlled_offline.yaml'
DEFAULT_COHORT = ROOT / 'results/gpt4o_mini_poc_v1/plan'
COUNTS = {n: 32 if n == 'humaneval' else 50 for n in poc.NAMES}
COHORT_PLAN_ID = 'af10ac554715ef4bb94bc79fde265540dcf96ec79f6d0ad44649d5a523ab98fd'
COHORT_FILES = {
    'questions.jsonl': '1c1ea85dfd66ee529735164f29a6b58f718112d0e0c32d7939cc3b7acd82bc67',
    'references.jsonl': 'd5771e494af2c1b72c3db8193ab5c6be394b4bb4134aa0611d3ca27491aed0c3',
    'prompts.jsonl': '337c401649ab3bf04751688b488668b4f49df6b752a9b41425d32138d36d6444',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths = sorted(Path(__file__).parent.glob('*.py')) + [ROOT / p for p in (
        'experiments/todycomm.py', 'src/evaluation.py', 'src/single_agent_poc.py',
        'src/arithmetic_data.py', 'src/llm_client.py', 'src/execution.py', 'src/experiment_plan.py')]
    paths += sorted((ROOT / 'configs/todycomm').glob('*'))
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def versions():
    result = {'python': platform.python_version()}
    for name in ('numpy', 'torch', 'PyYAML'):
        result[name] = importlib.metadata.version(name)
    return result


def _configuration(cfg):
    expected = {'schema_version', 'profile', 'model', 'temperature', 'timeout',
                'minimum_request_interval_seconds', 'settings', 'feature_schema',
                'encoder_identity', 'checkpoint_manifest', 'official_commit', 'live_enabled'}
    if (not isinstance(cfg, dict) or set(cfg) != expected or cfg['schema_version'] != 1 or
            cfg['profile'] != 'controlled_offline_v1' or cfg['model'] != poc.MODEL or
            cfg['temperature'] != 1.0 or cfg['timeout'] != 60 or
            cfg['minimum_request_interval_seconds'] != 5.0 or cfg['feature_schema'] != FEATURE_SCHEMA or
            cfg['live_enabled'] is not False or any(cfg[k] is not None for k in
                                                  ('encoder_identity', 'checkpoint_manifest', 'official_commit'))):
        raise ValueError('Only the declared blocked/offline comparison profile is supported.')
    if not isinstance(cfg['settings'], dict) or set(cfg['settings']) != set(asdict(Settings())):
        raise ValueError('Every reimplementation setting must be explicit.')
    Settings(**cfg['settings'])
    return cfg


def configuration(path):
    return _configuration(yaml.safe_load(Path(path).read_text()))


def cohort(path):
    manifest, items, refs, _ = poc.check_plan(path, current=False)
    if (manifest['plan_id'] != COHORT_PLAN_ID or manifest['files'] != COHORT_FILES or
            Counter(i['benchmark'] for i in items) != Counter(COUNTS) or
            manifest['selected_count'] != 282 or manifest['nominal_calls'] != 282):
        raise ValueError('Use the exact frozen 282-question GPT-4o-mini comparison cohort.')
    public = []
    for item in items:
        expected_style = 'concise_option_v2' if item['benchmark'] in {'aqua_rat', 'mmlu'} else 'default'
        if item.get('split') != 'validation' or item.get('prompt_style') != expected_style:
            raise ValueError('Frozen cohort split/prompt contract mismatch.')
        public.append(asdict(Task.from_dict({k: item[k] for k in
                                            ('key', 'benchmark', 'question', 'answer_format', 'option_labels')})))
    keys = [r['key'] for r in public]
    if (len(set(manifest['smoke_keys'])) != 12 or not set(manifest['smoke_keys']) <= set(keys) or
            Counter(next(r['benchmark'] for r in public if r['key'] == k) for k in manifest['smoke_keys']) !=
            Counter({k: 2 for k in COUNTS})):
        raise ValueError('Invalid frozen smoke selection.')
    return manifest, public, refs


def _write(path, content):
    with Path(path).open('x', encoding='utf-8') as handle:
        handle.write(content)


def prepare(output, *, config=DEFAULT_CONFIG, cohort_path=DEFAULT_COHORT):
    cfg = configuration(config)
    original, tasks, refs = cohort(cohort_path)
    root = Path(output)
    if root.exists():
        raise ValueError('Plan destination exists; choose a fresh directory.')
    root.mkdir(parents=True)
    _write(root / 'tasks.jsonl', ''.join(canonical(t) + '\n' for t in tasks))
    # Preserve byte-identical source data for independent derivation of the
    # public task projection; a newly hashed task list alone proves no binding.
    for source, target in (('questions.jsonl', 'cohort_questions.jsonl'), ('references.jsonl', 'references.jsonl')):
        _write(root / target, (Path(cohort_path) / source).read_text())
    manifest = dict(schema_version=1, implementation=IMPLEMENTATION, semantics=SEMANTICS,
                    prompt_version=PROMPT_VERSION, status='blocked_for_live', config=cfg,
                    cohort_plan_id=original['plan_id'], cohort_files=original['files'],
                    cohort_manifest_sha256=digest(Path(cohort_path) / 'manifest.json'),
                    counts=COUNTS, smoke_keys=original['smoke_keys'], blockers=list(BLOCKERS),
                    support={n: 'unsupported' if n == 'humaneval' else 'offline_reimplementation_only' for n in COUNTS},
                    maximum_reasoning_calls=250 * cfg['settings']['agents'] * cfg['settings']['rounds'],
                    source_files=sources(), versions=versions(),
                    files={n: digest(root / n) for n in ('tasks.jsonl', 'cohort_questions.jsonl', 'references.jsonl')},
                    physical_api_attempts=0, official_parity=False)
    manifest['plan_id'] = fingerprint(manifest)
    _write(root / 'manifest.json', canonical(manifest) + '\n')
    return summary(manifest)


def check(path, *, current=True):
    root = Path(path)
    manifest = json.loads((root / 'manifest.json').read_text())
    if (manifest.get('schema_version') != 1 or manifest.get('semantics') != SEMANTICS or
            fingerprint({k: v for k, v in manifest.items() if k != 'plan_id'}) != manifest.get('plan_id') or
            manifest.get('cohort_plan_id') != COHORT_PLAN_ID or manifest.get('cohort_files') != COHORT_FILES or
            set(manifest.get('files', {})) != {'tasks.jsonl', 'cohort_questions.jsonl', 'references.jsonl'} or
            manifest['files'].get('cohort_questions.jsonl') != COHORT_FILES['questions.jsonl'] or
            manifest['files'].get('references.jsonl') != COHORT_FILES['references.jsonl']):
        raise ValueError('Invalid TodyComm plan identity.')
    _configuration(manifest['config'])
    for name, expected in manifest['files'].items():
        if digest(root / name) != expected:
            raise ValueError('Frozen method file hash mismatch.')
    tasks = [Task.from_dict(json.loads(s)) for s in (root / 'tasks.jsonl').read_text().splitlines()]
    original = [json.loads(s) for s in (root / 'cohort_questions.jsonl').read_text().splitlines()]
    projected = [{k: t[k] for k in ('key', 'benchmark', 'question', 'answer_format', 'option_labels')} for t in original]
    refs = [json.loads(s) for s in (root / 'references.jsonl').read_text().splitlines()]
    if (Counter(t.benchmark for t in tasks) != Counter(COUNTS) or len({t.key for t in tasks}) != 282 or
            [r['key'] for r in refs] != [t.key for t in tasks] or [asdict(t) for t in tasks] != projected):
        raise ValueError('Method cohort membership or reference alignment mismatch.')
    if (manifest['counts'] != COUNTS or manifest['physical_api_attempts'] != 0 or
            manifest['status'] != 'blocked_for_live' or manifest['official_parity'] is not False or
            manifest['implementation'] != IMPLEMENTATION or manifest['blockers'] != list(BLOCKERS) or
            manifest['maximum_reasoning_calls'] != 250 * manifest['config']['settings']['agents'] * manifest['config']['settings']['rounds']):
        raise ValueError('Method status/coverage differs from the supported profile.')
    if current and (manifest['source_files'] != sources() or manifest['versions'] != versions()):
        raise ValueError('Method code changed; prepare a new plan without rewriting historical hashes.')
    return manifest, tasks, {r['key']: r['reference'] for r in refs}


def summary(manifest):
    return {k: manifest[k] for k in ('plan_id', 'status', 'counts', 'support', 'maximum_reasoning_calls', 'blockers', 'physical_api_attempts')}
