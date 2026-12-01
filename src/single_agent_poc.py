"""Frozen single-answer study. All operations except explicitly authorized run are offline.

This uses its own one-slot journal; historical multi-agent/synthesis contracts stay intact.
Money is represented as integer nano-USD, never rounded floating-point ledger entries.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import time
import uuid

import numpy as np
import yaml

from .agents import Agent
from .arithmetic_data import ROOT, digest, object_hash, question_group
from .benchmarks import AQUARAT, BenchmarkItem, partition_indices
from .code_support import parse_continuation
from .evaluation import exact_match, extract_for_format, option_exact_match
from .execution import now, read_rows
from .experiment_plan import code_digest
from .openai_client import MODEL, OpenAILLM
from .pilot import append_jsonl


NAMES = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval')
FORMATS = dict.fromkeys(NAMES, 'numeric') | {'aqua_rat': 'option', 'mmlu': 'option', 'humaneval': 'code'}
SCHEMA = 1
PLAN_FILES = ('questions.jsonl', 'references.jsonl', 'prompts.jsonl')
GENERATION_POLICY = 'one_answer_no_synthesis_v1'


def dollars(nano):
    return format(Decimal(nano) / Decimal(1_000_000_000), '.9f')


def money(value):
    try:
        scaled = Decimal(str(value)) * 1_000_000_000
        if not scaled.is_finite() or scaled <= 0 or scaled != scaled.to_integral_value():
            raise ValueError('Budget must be positive USD with at most nine decimal places.')
        return int(scaled)
    except (InvalidOperation, TypeError) as exc:
        raise ValueError('Invalid USD budget.') from exc


def resolve(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def configuration(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    return _configuration(cfg)


def _configuration(cfg, *, budget_ceiling='1.00'):
    cfg = dict(cfg) if isinstance(cfg, dict) else cfg
    expected = {'model', 'questions_per_benchmark', 'selection_seed', 'smoke_per_benchmark',
                'max_output_tokens', 'temperature', 'timeout', 'minimum_request_interval_seconds',
                'gsm8k_revision', 'aqua_revision', 'source_cache',
                'arithmetic_prepared', 'mmlu_prepared', 'humaneval_prepared', 'humaneval_config'}
    if not isinstance(cfg, dict):
        raise ValueError('Expected an explicit POC configuration.')
    expected |= {'budget_usd', 'pricing'}
    if set(cfg) != expected:
        raise ValueError('Invalid OpenAI POC configuration.')
    if cfg['model'] != MODEL:
        raise ValueError('Use the exact supported OpenAI POC snapshot; no substitution is allowed.')
    for key, maximum in [('questions_per_benchmark', 50), ('smoke_per_benchmark', 2), ('max_output_tokens', 2048)]:
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= maximum:
            raise ValueError(f'Invalid {key}; this study cannot silently expand.')
    if cfg['smoke_per_benchmark'] > cfg['questions_per_benchmark']:
        raise ValueError('Smoke cannot exceed the frozen cohort.')
    if type(cfg['selection_seed']) is not int or not 0 <= cfg['selection_seed'] < 2**32:
        raise ValueError('Invalid selection seed.')
    for key in ('timeout', 'minimum_request_interval_seconds'):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]):
            raise ValueError(f'Invalid {key}.')
    temperature = cfg['temperature']
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError('Invalid sampling temperature.')
    if cfg['timeout'] <= 0 or cfg['minimum_request_interval_seconds'] < 0:
        raise ValueError('Invalid generation/pacing settings.')
    if budget_ceiling is not None and money(cfg['budget_usd']) > money(budget_ceiling):
        raise ValueError('POC budget exceeds the supported OpenAI spending ceiling.')
    price = cfg['pricing']
    if (not isinstance(price, dict) or set(price) != {'input_nano_usd_per_token', 'cached_input_nano_usd_per_token',
            'output_nano_usd_per_token', 'checked_on', 'source'}
            or any(type(price[k]) is not int or price[k] <= 0 for k in
                   ('input_nano_usd_per_token', 'cached_input_nano_usd_per_token', 'output_nano_usd_per_token'))
            or price['cached_input_nano_usd_per_token'] > price['input_nano_usd_per_token']):
        raise ValueError('Explicit positive token prices are required.')
    date.fromisoformat(price['checked_on'])
    for key in ('gsm8k_revision', 'aqua_revision'):
        if not isinstance(cfg[key], str) or not re.fullmatch('[a-f0-9]{40}', cfg[key]):
            raise ValueError('Native sources require full commit revisions.')
    for key in ('source_cache', 'arithmetic_prepared', 'mmlu_prepared', 'humaneval_prepared', 'humaneval_config'):
        cfg[key] = str(resolve(cfg[key]))
    return cfg


def native_source(cfg, name, *, fetch=False):
    """Only fetch=True may access public data networking. No HF or LLM credentials."""
    from huggingface_hub import snapshot_download
    repo, subset, revision = (('openai/gsm8k', 'main', cfg['gsm8k_revision']) if name == 'gsm8k'
                              else ('deepmind/aqua_rat', 'raw', cfg['aqua_revision']))
    try:
        root = Path(snapshot_download(repo_id=repo, repo_type='dataset', revision=revision,
                                      cache_dir=cfg['source_cache'], token=False,
                                      allow_patterns=[f'{subset}/*.parquet'], local_files_only=not fetch))
    except Exception:
        raise ValueError(f'{name} source unavailable. Use the explicit POC fetch command first; no inference attempted.') from None
    import pyarrow.parquet as pq
    rows, sources = {}, {}
    for split in ('train', 'validation', 'test'):
        files = sorted((root / subset).glob(f'{split}-*.parquet'))
        if not files:
            if name == 'gsm8k' and split == 'validation':
                continue
            raise ValueError(f'Missing pinned {name}/{split} parquet source.')
        rows[split] = []
        for path in files:
            sources[str(path.resolve())] = digest(path)
            rows[split].extend(pq.read_table(path).to_pylist())
    expected = {'train': 7473, 'test': 1319} if name == 'gsm8k' else {'validation': 254, 'test': 254}
    # AQUA mirrors may retain additional training records; freeze actual training
    # count for the overlap audit, while requiring the published validation/test sizes.
    for split in ('validation', 'test') if name == 'aqua_rat' else ('train', 'test'):
        if len(rows[split]) != expected[split]:
            raise ValueError(f'Unexpected pinned {name}/{split} record count.')
    return rows, sources


def _native_items(cfg, name):
    rows, sources = native_source(cfg, name)
    def text(row):
        return row['question'] if name == 'gsm8k' else AQUARAT.format_question(row['question'], row['options'])
    if name == 'gsm8k':
        val = partition_indices(len(rows['train']), 'validation', 42, .2)
        train = partition_indices(len(rows['train']), 'train', 42, .2)
        native = rows['train']
        forbidden = {question_group(text(rows['train'][i])) for i in train}
        revision, source_split = cfg['gsm8k_revision'], 'train'
    else:
        native = rows['validation']
        val = list(range(len(native)))
        forbidden = {question_group(text(row)) for row in rows['train']}
        revision, source_split = cfg['aqua_revision'], 'validation'
    forbidden.update(question_group(text(row)) for row in rows['test'])
    candidates, excluded = [], []
    for i in val:
        if question_group(text(native[i])) in forbidden:
            excluded.append(i)
            continue
        row = native[i]
        reference = row['answer'] if name == 'gsm8k' else row['correct'].strip().upper()
        if name == 'aqua_rat' and reference not in tuple('ABCDE'):
            raise ValueError('Invalid AQUA reference.')
        candidates.append(BenchmarkItem(f'{name}:{revision}:{source_split}:{i}', text(row), reference,
                         'validation', dict(revision=revision, source_split=source_split, source_row=i,
                                            partition_seed=42 if name == 'gsm8k' else None)))
    return candidates, sources, dict(native_validation_count=len(val), excluded_overlap_rows=excluded)


def _choose(items, count, seed, *, subjects=False):
    # One representative per normalized duplicate group; no reference-driven ordering.
    unique = {}
    for item in sorted(items, key=lambda i: i.item_id):
        unique.setdefault(question_group(item.question), item)
    pool = list(unique.values())
    rng = random.Random(seed)
    if not subjects:
        rng.shuffle(pool)
        return pool[:count]
    buckets = defaultdict(list)
    for item in pool:
        subject = item.provenance.get('subject')
        if not isinstance(subject, str) or not subject:
            raise ValueError('MMLU requires subject provenance for balanced sampling.')
        buckets[subject].append(item)
    order = sorted(buckets)
    rng.shuffle(order)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    chosen = []
    while len(chosen) < min(count, len(pool)):
        for subject in order:
            if buckets[subject]:
                chosen.append(buckets[subject].pop())
                if len(chosen) == min(count, len(pool)):
                    break
    return chosen


def _build(cfg, *, schema=SCHEMA):
    from . import arithmetic_data, humaneval_data, mmlu_data
    sources, audits, selected = {}, {}, []
    apis = {'multi_arith': arithmetic_data, 'svamp': arithmetic_data, 'mmlu': mmlu_data, 'humaneval': humaneval_data}
    roots = {n: Path(cfg['arithmetic_prepared' if n in {'multi_arith', 'svamp'} else f'{n}_prepared']) for n in apis}
    verified = {}
    for name in NAMES:
        if name in {'gsm8k', 'aqua_rat'}:
            items, files, audit = _native_items(cfg, name)
            sources.update(files)
        else:
            api, root = apis[name], roots[name]
            if str(root) not in verified:
                verified[str(root)] = api.check_preparation(root)
            manifest = verified[str(root)]
            sources[str(root / 'manifest.json')] = digest(root / 'manifest.json')
            sources.update({str(root / f): h for f, h in manifest['files'].items()})
            items = api.prepared_items(root, name, 'validation', None, cfg['selection_seed'], checked=True)
            audit = dict(native_validation_count=len(items), existing_preparation=str(root))
        chosen = _choose(items, cfg['questions_per_benchmark'], cfg['selection_seed'], subjects=name == 'mmlu')
        if name != 'humaneval' and len(chosen) != cfg['questions_per_benchmark']:
            raise ValueError(f'{name} has too few eligible unique validation questions.')
        audit.update(eligible_count=len(items), selected_count=len(chosen),
                     duplicate_records_removed=len(items) - len({question_group(i.question) for i in items}))
        if name == 'mmlu':
            audit['selected_subjects'] = dict(Counter(i.provenance['subject'] for i in chosen))
            audit['omitted_subjects'] = sorted({i.provenance['subject'] for i in items} - set(audit['selected_subjects']))
        audits[name] = audit
        selected.extend((name, item) for item in chosen)
    public, refs, prompts = [], [], []
    overlap = defaultdict(list)
    for name, item in selected:
        style = 'concise_option_v2' if FORMATS[name] == 'option' else 'default'
        labels = 'ABCD' if name == 'mmlu' else 'ABCDE'
        prompt = Agent(0, None, answer_format=FORMATS[name], prompt_style=style, option_labels=labels).build_prompt(item.question, ())
        key = f'{name}/{item.item_id}'
        public.append(dict(key=key, benchmark=name, **{k: v for k, v in asdict(item).items() if k != 'reference'},
                           answer_format=FORMATS[name], prompt_style=style, option_labels=labels))
        refs.append(dict(key=key, reference=item.reference))
        # Conservative byte allowance plus framing margin, not measured usage.
        bound = len(prompt.encode('utf-8')) + 1024
        reservation = (bound * cfg['pricing']['input_nano_usd_per_token'] +
                       cfg['max_output_tokens'] * cfg['pricing']['output_nano_usd_per_token'])
        prompts.append(dict(key=key, prompt=prompt, prompt_sha256=object_hash(prompt), input_token_bound=bound,
                            maximum_cost_nano_usd=reservation))
        overlap[question_group(item.question)].append(key)
    evaluator = yaml.safe_load(Path(cfg['humaneval_config']).read_text())['evaluator']
    from .code_evaluator import settings, evaluator_source_hash
    evaluator = settings(evaluator)
    smoke = [row['key'] for name in NAMES for row in [p for p in public if p['benchmark'] == name][:cfg['smoke_per_benchmark']]]
    versions = {}
    packages = ('openai', 'numpy', 'PyYAML', 'datasets', 'pyarrow', 'huggingface-hub')
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = dict(schema_version=schema, mode=GENERATION_POLICY, config=cfg, source_sha256=code_digest(),
                    sources=sources, audits=audits, versions=versions, selected_count=len(public),
                    nominal_calls=len(public), smoke_keys=smoke, evaluator=evaluator,
                    evaluator_source_sha256=evaluator_source_hash(),
                    cross_benchmark_question_groups=[v for v in overlap.values() if len(v) > 1],
                    maximum_initial_cost_nano_usd=sum(p['maximum_cost_nano_usd'] for p in prompts),
                    reservation_method='UTF-8 bytes plus 1024 fixed framing tokens; uncached standard rates',
                    provider_calls_made=0)
    if manifest['maximum_initial_cost_nano_usd'] > money(cfg['budget_usd']):
        raise ValueError('Conservative frozen cohort reservations exceed the budget; do not run.')
    return manifest, public, refs, prompts


def prepare(config_path, output):
    cfg = configuration(config_path)
    manifest, public, refs, prompts = _build(cfg)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in zip(PLAN_FILES, (public, refs, prompts)):
        with (output / filename).open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
    manifest['files'] = {f: digest(output / f) for f in PLAN_FILES}
    manifest['plan_id'] = object_hash(manifest)
    write_json(output / 'manifest.json', manifest)  # Completion marker, written last.
    return plan_summary(manifest)


def check_plan(path, *, current=True):
    root = Path(path).resolve()
    manifest = read_json(root / 'manifest.json')
    if manifest.get('mode') == 'reasoning_modes_v1':
        from .reasoning_modes import check_plan as check_reasoning_plan
        return check_reasoning_plan(root, current=current)
    identity = {k: v for k, v in manifest.items() if k != 'plan_id'}
    if (manifest.get('schema_version') != SCHEMA or manifest.get('mode') != GENERATION_POLICY
            or object_hash(identity) != manifest.get('plan_id') or set(manifest.get('files', {})) != set(PLAN_FILES)):
        raise ValueError('Incomplete or invalid single-agent POC plan.')
    if _configuration(manifest['config']) != manifest['config']:
        raise ValueError('Invalid frozen configuration.')
    for filename, expected in manifest['files'].items():
        if digest(root / filename) != expected:
            raise ValueError('Frozen POC file hash mismatch.')
    public, refs, prompts = [read_rows(root / filename) for filename in PLAN_FILES]
    keys = [r['key'] for r in public]
    if (len(keys) != len(set(keys)) or len(keys) != manifest['selected_count'] or
            any([r['key'] for r in rows] != keys for rows in (refs, prompts))):
        raise ValueError('Duplicate or misaligned frozen POC items.')
    if current:
        if manifest['source_sha256'] != code_digest():
            raise ValueError('Executable code changed. Preserve artifacts and prepare a fresh plan; never edit historical hashes.')
        for source, expected in manifest['sources'].items():
            if digest(Path(source)) != expected:
                raise ValueError('Prepared/native source changed or is unavailable.')
        # Rebuild from sources, proving selected membership, prompts and references.
        rebuilt, expected_public, expected_refs, expected_prompts = _build(manifest['config'], schema=manifest['schema_version'])
        if (rebuilt != {k: v for k, v in manifest.items() if k not in {'files', 'plan_id'}}
                or (public, refs, prompts) != (expected_public, expected_refs, expected_prompts)):
            raise ValueError('Frozen plan no longer agrees with current source/data/dependency contracts.')
    return manifest, public, {r['key']: r['reference'] for r in refs}, {r['key']: r for r in prompts}


def plan_summary(plan):
    if plan.get('mode') == 'reasoning_modes_v1':
        from .reasoning_modes import plan_summary as reasoning_summary
        return reasoning_summary(plan)
    return dict(plan_id=plan['plan_id'], questions=plan['selected_count'],
                counts={n: plan['audits'][n]['selected_count'] for n in NAMES},
                smoke_calls=len(plan['smoke_keys']), nominal_calls=plan['nominal_calls'],
                model=plan['config']['model'], budget_usd=plan['config']['budget_usd'],
                cost_condition='Estimated token cost at frozen standard rates; local budget is not an account spending limit.',
                conservative_initial_generation_cost_usd=dollars(plan['maximum_initial_cost_nano_usd']),
                live_calls_authorized=False)


@contextmanager
def writer(root):
    path = Path(root) / 'writer.lock'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(fd, json.dumps(dict(pid=os.getpid(), created_at=now())).encode())
        os.fsync(fd)
        yield
    finally:
        os.close(fd)
        path.unlink()


def _event(root, plan, kind, **fields):
    rows = read_rows(Path(root) / 'generation.jsonl')
    event = dict(sequence=len(rows), previous_sha256=rows[-1]['sha256'] if rows else None,
                 plan_id=plan['plan_id'], timestamp=now(), event=kind, **fields)
    event['sha256'] = object_hash(event)
    append_jsonl(Path(root) / 'generation.jsonl', event)
    return event


def _parsed(item, text, invalid_response=False, finish_reason=None):
    if 'reasoning_mode' in item:
        from .reasoning_modes import parse_response
        return parse_response(item, text, invalid_response, finish_reason)
    if invalid_response:
        return dict(prediction=None, invalid=True)
    if item['answer_format'] == 'code':
        result = asdict(parse_continuation(item['question'], text))
        return dict(prediction=result['continuation'], code_result=result,
                    invalid=result['extraction_status'] != 'extracted' or result['syntax_status'] != 'valid')
    answer = extract_for_format(text, item['answer_format'], prompt_style=item['prompt_style'], option_labels=item['option_labels'])
    return dict(prediction=answer, invalid=answer is None)


def _cost(plan, usage):
    if usage is None:
        return None
    required = {'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens'}
    if (not isinstance(usage, dict) or set(usage) != required or
            any(type(usage[k]) is not int or usage[k] < 0 for k in required) or
            usage['total_tokens'] != usage['input_tokens'] + usage['output_tokens'] or
            usage['cached_input_tokens'] > usage['input_tokens']):
        raise ValueError('Invalid OpenAI token evidence.')
    p = plan['config']['pricing']
    return ((usage['input_tokens'] - usage['cached_input_tokens']) * p['input_nano_usd_per_token']
            + usage['cached_input_tokens'] * p['cached_input_nano_usd_per_token']
            + usage['output_tokens'] * p['output_nano_usd_per_token'])


def inspect_run(root, *, expected_plan=None, current=False):
    root = Path(root).resolve()
    binding = read_json(root / 'execution.json')
    plan, public, refs, prompts = check_plan(root / 'plan', current=current)
    if (binding != dict(schema_version=plan['schema_version'], mode=plan.get('mode', GENERATION_POLICY), plan_id=plan['plan_id']) or
            expected_plan is not None and plan['plan_id'] != expected_plan['plan_id']):
        raise ValueError('Execution and supplied plan binding differ.')
    items = {r['key']: r for r in public}
    attempts, latest, responses, sessions = {}, {}, {}, {}
    previous = None
    events = read_rows(root / 'generation.jsonl')
    for index, event in enumerate(events):
        if (event.get('sequence') != index or event.get('previous_sha256') != previous or
                event.get('plan_id') != plan['plan_id'] or
                object_hash({k: v for k, v in event.items() if k != 'sha256'}) != event.get('sha256')):
            raise ValueError('Generation evidence chain is invalid.')
        previous = event['sha256']
        kind = event['event']
        if kind == 'session_started':
            if event['session_id'] in sessions:
                raise ValueError('Duplicate session.')
            sessions[event['session_id']] = None
            continue
        if kind == 'session_stopped':
            if event['session_id'] not in sessions or sessions[event['session_id']] is not None:
                raise ValueError('Unmatched session stop.')
            sessions[event['session_id']] = event
            continue
        attempt, key = event.get('attempt_id'), event.get('key')
        if key not in items:
            raise ValueError('Unknown request item.')
        if kind == 'reserved':
            if (not attempt or attempt in attempts or key in responses or
                    event.get('previous_attempt_id') != latest.get(key) or
                    event['reservation_nano_usd'] != prompts[key]['maximum_cost_nano_usd']):
                raise ValueError('Invalid attempt, restart, or budget reservation.')
            attempts[attempt] = dict(key=key, state='reserved', reserved=event['reservation_nano_usd'], outcome=None)
            latest[key] = attempt
        elif kind == 'request_started':
            a = attempts.get(attempt)
            if not a or a['key'] != key or a['state'] != 'reserved' or event['prompt_sha256'] != prompts[key]['prompt_sha256']:
                raise ValueError('Unmatched request dispatch.')
            a['state'] = 'started'
        elif kind in {'response', 'request_failed', 'request_not_dispatched'}:
            a = attempts.get(attempt)
            if not a or a['key'] != key or a['state'] != ('reserved' if kind == 'request_not_dispatched' else 'started'):
                raise ValueError('Unmatched or repeated request outcome.')
            _cost(plan, event.get('usage'))
            a['state'], a['outcome'] = kind, event
            if kind == 'response':
                if key in responses or event['parsed'] != _parsed(items[key], event['completion']['text'], event.get('refusal', False), event.get('finish_reason')):
                    raise ValueError('Conflicting generation result or parsing evidence.')
                usage = event.get('usage')
                completion = event['completion']
                if (completion.get('input_tokens') != (usage['input_tokens'] if usage else None)
                        or completion.get('output_tokens') != (usage['output_tokens'] if usage else None)):
                    raise ValueError('Completion and provider usage differ.')
                responses[key] = event
        else:
            raise ValueError('Unknown generation event.')
    known, held, unknown, bound_violations = 0, 0, 0, []
    first_version = None
    for attempt, a in attempts.items():
        if a['state'] == 'request_not_dispatched':
            continue
        usage = a['outcome'].get('usage') if a['outcome'] else None
        cost = _cost(plan, usage)
        if cost is None:
            held += a['reserved']
            unknown += 1
        else:
            known += cost
            if (cost > a['reserved'] or usage['input_tokens'] > prompts[a['key']]['input_token_bound']
                    or usage['output_tokens'] > plan['config']['max_output_tokens']):
                bound_violations.append(attempt)
        if a['state'] == 'response':
            returned = a['outcome'].get('returned_model')
            version = returned if returned == plan['config']['model'] else None
            if version is None or first_version is not None and version != first_version:
                bound_violations.append(attempt)
            if first_version is None and version is not None:
                first_version = version
    states = {key: ('completed' if key in responses else 'not_started' if key not in latest else
                    'failed' if attempts[latest[key]]['state'] in {'request_failed', 'request_not_dispatched'} else 'ambiguous') for key in items}
    scores = {}
    for event in read_rows(root / 'scores.jsonl'):
        key = event.get('key')
        if (event.get('plan_id') != plan['plan_id'] or key not in responses or key in scores or
                event.get('response_sha256') != responses[key]['sha256'] or type(event.get('correct')) is not bool):
            raise ValueError('Score is duplicated or not bound to a committed response.')
        if items[key]['answer_format'] != 'code' and event != _score_one(plan, items[key], refs[key], responses[key], None):
            raise ValueError('Numeric/option score differs from frozen scorer.')
        if items[key]['answer_format'] == 'code':
            evaluation = event.get('evaluation', {})
            if evaluation.get('passed') is not event['correct'] or evaluation.get('task_id') != refs[key]:
                raise ValueError('HumanEval score lacks bound evaluator evidence.')
            if evaluation.get('environment', {}).get('evaluator_source_sha256') != plan['evaluator_source_sha256']:
                raise ValueError('HumanEval evaluator identity differs.')
            if evaluation.get('environment', {}).get('settings') != plan['evaluator']:
                raise ValueError('HumanEval evaluator settings differ.')
            import hashlib
            prediction = responses[key]['parsed']['prediction']
            parsed = parse_continuation(items[key]['question'], prediction or '')
            expected_hash = hashlib.sha256((items[key]['question'] + (parsed.continuation or '')).encode()).hexdigest()
            if evaluation.get('program_sha256') != expected_hash:
                raise ValueError('HumanEval score is bound to another program.')
        scores[key] = event
    state = dict(plan=plan, items=items, refs=refs, prompts=prompts, responses=responses, scores=scores,
                states=states, attempts=attempts, latest=latest, events=events, sessions=sessions,
                known_cost_nano_usd=known, unresolved_reservation_nano_usd=held,
                unknown_usage_attempts=unknown, bound_violations=bound_violations,
                budget_remaining_nano_usd=money(plan['config']['budget_usd']) - known - held,
                first_model_version=first_version)
    if plan.get('mode') == 'reasoning_modes_v1':
        from .reasoning_modes import inspect_aggregates
        state['aggregates'] = inspect_aggregates(root, state)
    return state


def _score_one(plan, item, reference, response, evaluator, task=None):
    base = dict(plan_id=plan['plan_id'], key=item['key'], response_sha256=response['sha256'])
    prediction = response['parsed']['prediction']
    # Refusals/filtering are completed invalid outcomes, not recovery permission.
    if item['answer_format'] == 'code':
        result = evaluator.evaluate(task, prediction)
        if result['passed'] is None:
            raise RuntimeError('HumanEval evaluator infrastructure failure; generation preserved.')
        return dict(**base, correct=result['passed'], evaluation=result)
    correct = (exact_match(prediction, reference) if item['answer_format'] == 'numeric' else
               option_exact_match(prediction, reference, option_labels=item['option_labels']))
    return dict(**base, correct=correct)


def _score_locked(root, state):
    plan, evaluator, tasks = state['plan'], None, None
    for key, response in state['responses'].items():
        if key in state['scores']:
            continue
        item = state['items'][key]
        try:
            if item['answer_format'] == 'code' and evaluator is None:
                from .code_evaluator import ContainerEvaluator
                from .humaneval_data import evaluator_tasks
                evaluator = ContainerEvaluator(plan['evaluator'])
                tasks = evaluator_tasks(Path(plan['config']['humaneval_prepared']), 'validation')
            score = _score_one(plan, item, state['refs'][key], response, evaluator,
                               tasks[state['refs'][key]] if tasks is not None and item['answer_format'] == 'code' else None)
            append_jsonl(Path(root) / 'scores.jsonl', score)
        except Exception:
            append_jsonl(Path(root) / 'evaluation_errors.jsonl', dict(plan_id=plan['plan_id'], key=key,
                         response_sha256=response['sha256'], timestamp=now(), category='evaluator_infrastructure_error'))
            raise RuntimeError('Offline scoring stopped; response preserved. Repair evaluator and rerun score.') from None
    if plan.get('mode') == 'reasoning_modes_v1':
        from .reasoning_modes import commit_aggregates
        commit_aggregates(root, state)


def score(plan_path, root):
    plan = check_plan(plan_path)[0]
    with writer(root):
        state = inspect_run(root, expected_plan=plan, current=True)
        _score_locked(root, state)
    return report(root)



def authorize(plan_path, output, *, funding_confirmed=False, stage='smoke', smoke_reviewed=False):
    if stage not in {'smoke', 'remaining'}:
        raise ValueError('Select smoke or remaining stage.')
    if stage == 'remaining' and not smoke_reviewed:
        raise ValueError('Review the actual smoke report before authorizing remaining calls.')
    plan = check_plan(plan_path)[0]
    cfg = plan['config']
    receipt = dict(schema_version=plan['schema_version'], approved=True, plan_id=plan['plan_id'],
                   model=cfg['model'], stage=stage, smoke_reviewed=smoke_reviewed)
    if not funding_confirmed:
        raise ValueError('Confirm active OpenAI API credits before authorizing paid calls.')
    receipt.update(funding_confirmed=True, budget_usd=cfg['budget_usd'], checked_at=now())
    path = Path(output)
    if not path.name.endswith('_approval.json'):
        raise ValueError('Use a local ignored filename ending in _approval.json.')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    path.chmod(0o600)
    return dict(authorization_file=str(path), plan_id=plan['plan_id'], stage=stage, provider_calls_made=0)


def _authorization(path, plan, stage):
    if path is None:
        raise ValueError('No access authorization supplied. No API client initialized or request issued.')
    receipt = read_json(path)
    cfg = plan['config']
    required = dict(schema_version=plan['schema_version'], approved=True, plan_id=plan['plan_id'],
                    model=cfg['model'], stage=stage)
    required.update(funding_confirmed=True, budget_usd=cfg['budget_usd'])
    stamp = datetime.fromisoformat(receipt.get('checked_at', ''))
    if stamp.tzinfo is None or not 0 <= (datetime.now(timezone.utc) - stamp).total_seconds() <= 3600:
        raise ValueError('Confirm current funding with an authorization less than one hour old.')
    if any(type(receipt.get(k)) is not type(v) or receipt[k] != v for k, v in required.items()):
        raise ValueError('Authorization does not match this provider, plan and stage.')
    if stage == 'remaining' and receipt.get('smoke_reviewed') is not True:
        raise ValueError('Remaining stage requires explicit smoke review.')
    return receipt


def run(plan_path, root, *, stage='smoke', authorization_file=None, resume=False, restart_items=()):
    """Only this entry point may load a key or initialize a provider, after all guards."""
    if stage not in {'smoke', 'remaining'}:
        raise ValueError('Select smoke or remaining stage.')
    plan, public, _, _ = check_plan(plan_path)
    root = Path(root).resolve()
    plan_root = Path(plan_path).resolve()
    if root == plan_root or root in plan_root.parents or plan_root in root.parents:
        raise ValueError('Plan and run directories must be separate, non-nested destinations.')
    if not root.exists():
        # An unfunded/missing-approval invocation leaves no execution artifacts.
        _authorization(authorization_file, plan, stage)
        if resume or stage != 'smoke':
            raise ValueError('A new run starts with smoke, without --resume.')
        root.mkdir(parents=True, exist_ok=False)
        import shutil
        shutil.copytree(Path(plan_path), root / 'plan')
        write_json(root / 'execution.json', dict(schema_version=plan['schema_version'], mode=plan.get('mode', GENERATION_POLICY), plan_id=plan['plan_id']))
    elif not resume:
        raise ValueError('Run directory exists. Use explicit --resume or a fresh destination.')
    with writer(root):
        state = inspect_run(root, expected_plan=plan, current=True)
        targets = plan['smoke_keys'] if stage == 'smoke' else [r['key'] for r in public if r['key'] not in plan['smoke_keys']]
        if stage == 'remaining' and any(k not in state['responses'] or k not in state['scores'] for k in plan['smoke_keys']):
            raise ValueError('Complete and score the smoke subset before continuing.')
        needs_restart = {k for k in targets if state['states'][k] in {'failed', 'ambiguous'}}
        if set(restart_items) != needs_restart or len(set(restart_items)) != len(restart_items):
            raise ValueError(f'Explicit --restart-item is required for exactly: {sorted(needs_restart)}')
        pending = [k for k in targets if k not in state['responses']]
        if not pending:
            _score_locked(root, state)  # Completed resume never needs a credential/client.
            result = report(root)
            result['writer_lock_present'] = False
            return result
        receipt = _authorization(authorization_file, plan, stage)
        if state['bound_violations'] or any(r.get('usage') is None for r in state['responses'].values()):
            raise ValueError('Earlier response has unknown usage or incompatible model/budget evidence; no further generation.')
        cfg = plan['config']
        if sum(state['prompts'][k]['maximum_cost_nano_usd'] for k in pending) > state['budget_remaining_nano_usd']:
            raise ValueError('Remaining conservative reservations exceed the authorized study budget.')
        if datetime.now(timezone.utc).date() >= date(2027, 1, 14):
            raise ValueError('Frozen OpenAI model has reached its documented shutdown date.')
        from .code_evaluator import preflight
        # Check Docker for the complete smoke before spending even on numeric items.
        if any(state['items'][k]['benchmark'] == 'humaneval' for k in pending):
            preflight(plan['evaluator'])
        from dotenv import dotenv_values
        from io import StringIO
        key_name = 'OPENAI_API_KEY'
        key = (os.environ.get(key_name) or '').strip()
        if not key and (ROOT / '.env').is_file():
            # Parse only the selected, single-line API key assignment. Do not
            # populate the environment or load another provider's credential.
            pattern = re.compile(r'^\s*(?:export\s+)?' + re.escape(key_name) + r'\s*=')
            with (ROOT / '.env').open(encoding='utf-8') as handle:
                assignments = ''.join(line for line in handle if pattern.match(line))
            key = (dotenv_values(stream=StringIO(assignments), interpolate=False).get(key_name) or '').strip()
        if not key:
            raise ValueError(f'{key_name} missing. No client initialized.')
        # Keep credentials out of all frozen prompts before any journal write.
        if any(key in p['prompt'] for p in state['prompts'].values()):
            raise ValueError('Credential detected in a prompt. No generation permitted.')
        backend = OpenAILLM(api_key=key, model=cfg['model'], max_output_tokens=cfg['max_output_tokens'],
                            temperature=cfg['temperature'], timeout=cfg['timeout'])
        session, start = str(uuid.uuid4()), time.perf_counter()
        _event(root, plan, 'session_started', session_id=session, stage=stage,
               authorization_sha256=object_hash(receipt))
        previous_dispatch = None
        try:
            for item_key in pending:
                state = inspect_run(root, expected_plan=plan)
                prompt = state['prompts'][item_key]
                if prompt['maximum_cost_nano_usd'] > state['budget_remaining_nano_usd']:
                    raise ValueError('Study budget exhausted; no request dispatched.')
                delay = cfg['minimum_request_interval_seconds'] - (time.monotonic() - previous_dispatch) if previous_dispatch is not None else 0
                if delay > 0:
                    time.sleep(delay)
                attempt = str(uuid.uuid4())
                _event(root, plan, 'reserved', key=item_key, attempt_id=attempt,
                       previous_attempt_id=state['latest'].get(item_key), reservation_nano_usd=prompt['maximum_cost_nano_usd'])
                dispatched = False
                def dispatch():
                    nonlocal dispatched, previous_dispatch
                    _event(root, plan, 'request_started', key=item_key, attempt_id=attempt,
                           prompt_sha256=prompt['prompt_sha256'])
                    dispatched, previous_dispatch = True, time.monotonic()
                try:
                    dispatch()
                    completion = backend.generate(prompt['prompt'])
                except BaseException as exc:
                    # A local dispatch failure can leave the previous call's
                    # metadata on the shared backend. It is not usage evidence
                    # for a request that never reached the provider.
                    metadata = (backend.last_response or {}) if dispatched else {}
                    _event(root, plan, 'request_failed' if dispatched else 'request_not_dispatched',
                           key=item_key, attempt_id=attempt, category=getattr(exc, 'category', 'interrupted_or_client_error'),
                           usage=metadata.get('usage'),
                           http_status=getattr(exc, 'status', None) if type(getattr(exc, 'status', None)) is int else None)
                    raise RuntimeError('Generation halted. Inspect OpenAI access or the failed item; no automatic retry.') from None
                metadata = backend.last_response or {}
                _event(root, plan, 'response', key=item_key, attempt_id=attempt,
                       completion=asdict(completion), parsed=_parsed(state['items'][item_key], completion.text, metadata.get('refusal', False), metadata.get('finish_reason')), **metadata)
                # Commit response before any evaluator operation. Even usage-bound
                # failures preserve the first output; they never authorize replacement.
                after = inspect_run(root, expected_plan=plan)
                if after['bound_violations'] or metadata.get('usage') is None:
                    raise RuntimeError('Generation preserved, but usage/model evidence is unknown or differs from the plan. Stopped.')
            _score_locked(root, inspect_run(root, expected_plan=plan))
        finally:
            try:
                backend.close()
            finally:
                _event(root, plan, 'session_stopped', session_id=session, elapsed_seconds=time.perf_counter() - start)
    return report(root)


def _wilson(correct, n):
    if not n:
        return None
    z, p = 1.959963984540054, correct / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [max(0, center - half), min(1, center + half)]


def report(root):
    state = inspect_run(root)
    if state['plan'].get('mode') == 'reasoning_modes_v1':
        from .reasoning_modes import report_state
        return report_state(root, state)
    benchmarks = {}
    tokens = Counter()
    for a in state['attempts'].values():
        if a['outcome'] and a['outcome'].get('usage'):
            tokens.update(a['outcome']['usage'])
    for name in NAMES:
        keys = [k for k, item in state['items'].items() if item['benchmark'] == name]
        generations = [state['responses'][k] for k in keys if k in state['responses']]
        scored = [state['scores'][k] for k in keys if k in state['scores']]
        correct, n, planned = sum(s['correct'] for s in scored), len(scored), len(keys)
        counts = Counter(state['states'][k] for k in keys)
        per_attempts = [a for a in state['attempts'].values() if a['key'] in keys]
        per_tokens, per_known, per_held = Counter(), 0, 0
        for attempt in per_attempts:
            usage = attempt['outcome'].get('usage') if attempt['outcome'] else None
            if usage is not None:
                per_tokens.update(usage)
                per_known += _cost(state['plan'], usage)
            elif attempt['state'] != 'request_not_dispatched':
                per_held += attempt['reserved']
        evaluation_errors = [e for e in read_rows(Path(root) / 'evaluation_errors.jsonl')
                             if e.get('plan_id') == state['plan']['plan_id'] and e.get('key') in keys]
        benchmarks[name] = dict(planned=planned, attempted=sum(k in state['latest'] for k in keys),
            generation_completed=len(generations), scored=n, correct=correct, incorrect=n-correct,
            invalid=sum(r['parsed']['invalid'] for r in generations),
            truncated=sum(r['finish_reason'] == 'length' for r in generations),
            failed=counts['failed'], ambiguous=counts['ambiguous'], not_started=counts['not_started'],
            evaluator_error_attempts=len(evaluation_errors),
            evaluator_unresolved_items=len({e['key'] for e in evaluation_errors if e['key'] not in state['scores']}),
            physical_reserved_attempts=len(per_attempts),
            dispatched_requests=sum(a['state'] not in {'reserved', 'request_not_dispatched'} for a in per_attempts),
            known_provider_tokens=dict(per_tokens), known_api_cost_usd=dollars(per_known),
            unresolved_maximum_cost_usd=dollars(per_held),
            scoring_pending=len(generations)-n, accuracy=correct/n if n else None,
            metric='empirical_pass_at_1' if name == 'humaneval' else 'exact_match_accuracy',
            coverage=n/planned if planned else None, wilson_95_interval=_wilson(correct, n),
            planned_cohort_correctness_bounds=[correct/planned, (correct+planned-n)/planned] if planned else None,
            api_latency_seconds=sum(r['completion']['latency'] for r in generations),
            evaluator_wall_seconds=sum(s.get('evaluation', {}).get('container_wall_seconds', 0) for s in scored),
            observation='Observed model errors remain.' if n-correct else 'No scored errors observed; this does not establish a solved benchmark.' if n else 'No scored answers yet.')
    sessions = state['sessions']
    return dict(plan_id=state['plan']['plan_id'], scope='Validation sanity check; no evidence of multi-agent benefit.',
                model=state['plan']['config']['model'],
                returned_model_version=state['first_model_version'],
                cost_condition='Estimated token cost at frozen standard rates; local budget is not an account spending limit.',
                benchmarks=benchmarks, known_provider_tokens=dict(tokens),
                known_api_cost_usd=dollars(state['known_cost_nano_usd']),
                unresolved_maximum_cost_usd=dollars(state['unresolved_reservation_nano_usd']),
                remaining_authorized_budget_usd=dollars(state['budget_remaining_nano_usd']),
                unknown_usage_attempts=state['unknown_usage_attempts'], physical_attempts=len(state['attempts']),
                usage_bound_violations=state['bound_violations'],
                closed_session_wall_seconds=sum(e['elapsed_seconds'] for e in sessions.values() if e),
                unclosed_sessions=sum(e is None for e in sessions.values()),
                writer_lock_present=(Path(root)/'writer.lock').exists(),
                item_states=state['states'],
                caveats=['Unknown token usage remains unknown; unknown usage retains its full monetary reservation for every attempt.',
                         'MMLU is a small subject-balanced sample, not full-benchmark accuracy.',
                         'Wilson intervals describe scored outcomes only, not all sources of uncertainty.',
                         'Cross-benchmark duplicates are reported in the plan; no pooled accuracy is reported.'])
