"""Versioned direct, step-by-step, and independent sampled reasoning experiments.

Preparation and inspection are offline. The shared POC runner is the only path
that creates a provider, after a fresh plan-bound funding authorization.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import yaml

from . import single_agent_poc as poc
from .code_support import parse_continuation
from .evaluation import exact_match, normalize_number, NUMBER, option_exact_match


POLICY = 'reasoning_modes_v1'
SCHEMA = 2
MODES = ('vanilla', 'cot', 'self_consistency')
TEMPLATE = 'direct_or_step_by_step_v1'
EXTRACTOR = 'explicit_final_or_terminal_python_v1'
AGGREGATOR = 'plurality_smallest_or_alphabetical_tie_v1'
COUNTS = dict.fromkeys(poc.NAMES, 50) | {'humaneval': 32}
COHORT_FILES = ('manifest.json', *poc.PLAN_FILES)
PACKAGES = ('openai', 'numpy', 'PyYAML', 'datasets', 'pyarrow', 'huggingface-hub')


def versions():
    result = {}
    for package in PACKAGES:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def selections(modes, samples=None):
    if (not isinstance(modes, (tuple, list)) or not modes or
            len(set(modes)) != len(modes) or any(m not in MODES for m in modes)):
        raise ValueError('Select distinct supported reasoning modes.')
    modes = [m for m in MODES if m in modes]
    if 'self_consistency' not in modes:
        if samples is not None:
            raise ValueError('Samples applies only to Self-Consistency.')
    else:
        samples = 5 if samples is None else samples
        if type(samples) is not int or samples < 1:
            raise ValueError('Samples must be a positive integer.')
    return modes, samples


def render_prompt(item, mode):
    if mode not in MODES:
        raise ValueError('Unknown reasoning mode.')
    cot = mode in {'cot', 'self_consistency'}
    if item['answer_format'] == 'code':
        if mode == 'self_consistency':
            raise ValueError('Self-Consistency on HumanEval is deferred.')
        if cot:
            instruction = (
                'Reason step by step before writing the final code. Then end with exactly one '
                'fenced python block containing only a Python function-body continuation for '
                'the supplied scaffold. Preserve the required indentation. Do not repeat the '
                'function header or docstring. Use no other fenced blocks and no text after '
                'the final closing fence.\n')
        else:
            instruction = (
                'Return one fenced python block containing only a Python function-body '
                'continuation for the supplied scaffold. Preserve the required indentation. '
                'Do not repeat the function header or docstring. Use no other fenced blocks '
                'and no text outside the fence.\n')
    else:
        instruction = 'Reason step by step, then give the final answer.\n' if cot else ''
        if item['answer_format'] == 'numeric':
            instruction += 'End with a separate line exactly in the form #### <numeric answer>.\n'
        else:
            instruction += (f"Choose one uppercase option letter from {', '.join(item['option_labels'])}. "
                            'End with a separate line exactly in the form Final answer: X.\n')
    return instruction + 'Question: ' + item['question'] + '\n'


def parse_response(item, text, refusal=False, finish_reason=None):
    """Strict new extraction contract; legacy fallback extraction is untouched."""
    base = dict(extractor_version=EXTRACTOR)
    if refusal or finish_reason in {'length', 'content_filter'}:
        return dict(**base, prediction=None, invalid=True,
                    status='refusal' if refusal else 'truncated' if finish_reason == 'length' else 'filtered')
    if item['answer_format'] == 'code':
        code = text
        if item['reasoning_mode'] == 'cot':
            # Exactly one terminal fenced block. No guessing among code snippets.
            match = re.fullmatch(r'.*?```python[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*', text, re.S)
            if text.count('```') != 2 or match is None:
                return dict(**base, prediction=None, invalid=True, status='ambiguous_code_envelope')
            code = match.group(1)
        parsed = parse_continuation(item['question'], code)
        invalid = parsed.extraction_status != 'extracted' or parsed.syntax_status != 'valid'
        return dict(**base, prediction=None if invalid else parsed.continuation, invalid=invalid,
                    status='invalid_code' if invalid else 'valid', code_result=asdict(parsed),
                    code_sha256=hashlib.sha256(code.encode('utf-8')).hexdigest())
    last = text.strip().splitlines()[-1] if text.strip() else ''
    if item['answer_format'] == 'numeric':
        match = re.fullmatch(r'####\s+(' + NUMBER + r')\s*', last)
        if match is None and '####' in last:
            # The marker is on the answer line but the line is not exact.
            # Take the last number after the marker rather than leaving it blank.
            tail = last.rsplit('####', 1)[1]
            found = re.findall(NUMBER, tail)
            match = found[-1] if found else None
            answer = normalize_number(match) if isinstance(match, str) else None
        else:
            answer = normalize_number(match.group(1)) if match else None
    else:
        match = re.fullmatch(r'Final answer:\s*([A-E])\.?', last)
        if match and match.group(1) in item['option_labels']:
            answer = match.group(1)
        elif 'Final answer:' in last:
            # The marker is on the answer line but the line is not exact.
            # Take the last allowed option letter after the marker.
            tail = last.rsplit('Final answer:', 1)[1]
            letters = [letter for letter in re.findall(r'[A-E]', tail) if letter in item['option_labels']]
            answer = letters[-1] if letters else None
        else:
            answer = None
    return dict(**base, prediction=answer, invalid=answer is None,
                status='invalid_final_answer' if answer is None else 'valid')


def _tie_key(answer):
    """Smallest number, otherwise earliest letter. A tied vote still names one answer."""
    try:
        return (0, Decimal(answer))
    except InvalidOperation:
        return (1, answer)


def aggregate(answers):
    counts = Counter(a for a in answers if a is not None)
    ordered = sorted(counts.values(), reverse=True)
    if not counts:
        status, winner = 'unresolved_no_valid_answers', None
    else:
        top = [answer for answer, count in counts.items() if count == ordered[0]]
        status, winner = ('resolved', top[0]) if len(top) == 1 else ('resolved_tie', min(top, key=_tie_key))
    return dict(prediction=winner, status=status, vote_histogram=dict(sorted(counts.items())),
                valid_votes=sum(counts.values()), invalid_samples=len(answers)-sum(counts.values()),
                vote_margin=ordered[0] - (ordered[1] if len(ordered) > 1 else 0) if ordered else 0)


def _cohort(path):
    # Historical source-code identity is expected to differ after implementation.
    # Hashes and file bindings are checked without executing historical planning.
    if poc.read_json(Path(path) / 'manifest.json').get('mode') != poc.GENERATION_POLICY:
        raise ValueError('Expected a historical single-answer cohort, not another reasoning plan.')
    manifest, items, refs, _ = poc.check_plan(path, current=False)
    if (manifest.get('mode') != poc.GENERATION_POLICY or
            manifest['config']['model'] != poc.MODEL or
            Counter(i['benchmark'] for i in items) != COUNTS or
            manifest['selected_count'] != 282 or manifest['nominal_calls'] != 282):
        raise ValueError('Use the frozen six-benchmark 282-question GPT-4o-mini POC cohort.')
    for item in items:
        name = item['benchmark']
        labels = 'ABCD' if name == 'mmlu' else 'ABCDE'
        if (item['answer_format'] != poc.FORMATS[name] or item['option_labels'] != labels or
                item.get('split') != 'validation'):
            raise ValueError('Frozen cohort format or validation membership differs.')
    if (len(set(manifest['smoke_keys'])) != len(manifest['smoke_keys']) or
            not set(manifest['smoke_keys']) <= {i['key'] for i in items}):
        raise ValueError('Invalid historical smoke subset.')
    return manifest, items, refs


def _build(cohort_path, modes, samples, budget_usd, *, identity=None):
    modes, samples = selections(modes, samples)
    cohort, original, refs = _cohort(cohort_path)
    cfg = poc._configuration(cohort['config'] | {'budget_usd': budget_usd}, budget_ceiling=None)
    public, references, prompts, smoke = [], [], [], []
    for mode in modes:
        for source in original:
            if mode == 'self_consistency' and source['benchmark'] == 'humaneval':
                continue
            for sample in range(samples if mode == 'self_consistency' else 1):
                key = f"{mode}/{source['key']}/sample/{sample}"
                item = source | dict(key=key, original_key=source['key'], reasoning_mode=mode,
                                     sample_index=sample, prompt_style=POLICY)
                prompt = render_prompt(item, mode)
                if mode == 'self_consistency' and prompt != render_prompt(item, 'cot'):
                    raise ValueError('CoT and SC prompts must be byte-identical.')
                bound = len(prompt.encode('utf-8')) + 1024
                cost = (bound * cfg['pricing']['input_nano_usd_per_token'] +
                        cfg['max_output_tokens'] * cfg['pricing']['output_nano_usd_per_token'])
                public.append(item)
                references.append(dict(key=key, reference=refs[source['key']]))
                prompts.append(dict(key=key, prompt=prompt, prompt_sha256=poc.object_hash(prompt),
                                    input_token_bound=bound, maximum_cost_nano_usd=cost))
                if source['key'] in cohort['smoke_keys']:
                    smoke.append(key)
    maximum = sum(p['maximum_cost_nano_usd'] for p in prompts)
    if maximum > poc.money(budget_usd):
        raise ValueError(f'Conservative reservations ${poc.dollars(maximum)} exceed the proposed study budget.')
    manifest = dict(schema_version=SCHEMA, mode=POLICY, modes=modes, samples=samples,
                    template_version=TEMPLATE, extractor_version=EXTRACTOR, aggregator_version=AGGREGATOR,
                    config=cfg, source_sha256=identity['source_sha256'] if identity else poc.code_digest(),
                    versions=identity['versions'] if identity else versions(),
                    cohort_plan_id=cohort['plan_id'], cohort_counts=COUNTS,
                    unique_question_count=len(original), selected_count=len(public), nominal_calls=len(public),
                    smoke_keys=smoke, evaluator=cohort['evaluator'],
                    evaluator_source_sha256=cohort['evaluator_source_sha256'],
                    sources=cohort['sources'],
                    cross_benchmark_question_groups=cohort['cross_benchmark_question_groups'],
                    maximum_initial_cost_nano_usd=maximum,
                    reservation_method='UTF-8 bytes plus 1024 fixed framing tokens; uncached standard rates',
                    provider_calls_made=0)
    return manifest, public, references, prompts


def prepare(config_path, output, *, modes=None, samples=None, budget_usd=None):
    settings = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    if not isinstance(settings, dict) or set(settings) != {'cohort_plan', 'modes', 'samples'}:
        raise ValueError('Expected cohort_plan, modes, and samples configuration fields.')
    chosen = modes if modes is not None else settings['modes']
    # An explicitly selected non-SC mode must not silently consume the default K.
    k = samples if samples is not None else settings['samples'] if 'self_consistency' in chosen else None
    chosen, k = selections(chosen, k)
    if budget_usd is None:
        raise ValueError('Supply --budget-usd for a new study; historical POC funding is not reused.')
    source = poc.resolve(settings['cohort_plan'])
    manifest, public, refs, prompts = _build(source, chosen, k, budget_usd)
    output = Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('Use a fresh plan outside the historical cohort directory.')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cohort').mkdir()
    for name in COHORT_FILES:
        shutil.copyfile(source / name, output / 'cohort' / name)
    for name, rows in zip(poc.PLAN_FILES, (public, refs, prompts)):
        with (output / name).open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
    names = (*poc.PLAN_FILES, *(f'cohort/{name}' for name in COHORT_FILES))
    manifest['files'] = {name: poc.digest(output / name) for name in names}
    manifest['plan_id'] = poc.object_hash(manifest)
    poc.write_json(output / 'manifest.json', manifest)
    # Check copied bytes and sources before exposing a usable summary.
    check_plan(output)
    return plan_summary(manifest)


def check_plan(path, *, current=True):
    root = Path(path).resolve()
    manifest = poc.read_json(root / 'manifest.json')
    names = set(poc.PLAN_FILES) | {f'cohort/{name}' for name in COHORT_FILES}
    if (manifest.get('mode') != POLICY or manifest.get('schema_version') != SCHEMA or
            set(manifest.get('files', {})) != names or
            poc.object_hash({k: v for k, v in manifest.items() if k != 'plan_id'}) != manifest.get('plan_id')):
        raise ValueError('Invalid reasoning modes plan identity.')
    for name, expected in manifest['files'].items():
        if poc.digest(root / name) != expected:
            raise ValueError('Frozen reasoning modes file hash mismatch.')
    modes, samples = selections(manifest['modes'], manifest['samples'])
    if modes != manifest['modes'] or samples != manifest['samples']:
        raise ValueError('Noncanonical mode/sample selection.')
    public, refs, prompts = [poc.read_rows(root / f) for f in poc.PLAN_FILES]
    # Rebuild from copied frozen membership, not a new dataset sample. Always
    # verify semantics, even when inspecting with historical source identity.
    rebuilt, expected_public, expected_refs, expected_prompts = _build(
        root / 'cohort', modes, samples, manifest['config']['budget_usd'], identity=manifest)
    if (rebuilt != {k: v for k, v in manifest.items() if k not in {'files', 'plan_id'}} or
            (public, refs, prompts) != (expected_public, expected_refs, expected_prompts)):
        raise ValueError('Reasoning plan differs from frozen cohort, settings, or prompt contracts.')
    if current:
        if manifest['source_sha256'] != poc.code_digest() or manifest['versions'] != versions():
            raise ValueError('Executable code or dependencies changed; prepare a fresh reasoning plan.')
        for source, expected in manifest['sources'].items():
            if poc.digest(Path(source)) != expected:
                raise ValueError('Prepared/native cohort source changed or is unavailable.')
        from .code_evaluator import evaluator_source_hash
        if evaluator_source_hash() != manifest['evaluator_source_sha256']:
            raise ValueError('Frozen HumanEval evaluator identity differs.')
    return manifest, public, {r['key']: r['reference'] for r in refs}, {p['key']: p for p in prompts}


def plan_summary(plan):
    return dict(plan_id=plan['plan_id'], cohort_plan_id=plan['cohort_plan_id'],
                questions=plan['unique_question_count'], counts=plan['cohort_counts'],
                modes=plan['modes'], samples=plan['samples'], nominal_calls=plan['nominal_calls'],
                nominal_calls_by_mode={m: (250 * plan['samples'] if m == 'self_consistency' else 282)
                                       for m in plan['modes']},
                smoke_calls=len(plan['smoke_keys']), model=plan['config']['model'],
                budget_usd=plan['config']['budget_usd'],
                pricing_checked_on=plan['config']['pricing']['checked_on'],
                cost_condition='Conservative estimate at inherited frozen rates; recheck before live authorization.',
                conservative_initial_generation_cost_usd=poc.dollars(plan['maximum_initial_cost_nano_usd']),
                live_calls_authorized=False)


def groups(state, mode=None):
    result = defaultdict(list)
    for key, item in state['items'].items():
        if mode is None or item['reasoning_mode'] == mode:
            result[(item['reasoning_mode'], item['original_key'])].append(key)
    return result


def expected_aggregates(state):
    result = {}
    for (_, original), keys in groups(state, 'self_consistency').items():
        if not all(k in state['responses'] for k in keys):
            continue
        responses = [state['responses'][k] for k in keys]
        vote = aggregate([r['parsed']['prediction'] for r in responses])
        item = state['items'][keys[0]]
        reference = state['refs'][keys[0]]
        correct = (exact_match(vote['prediction'], reference) if item['answer_format'] == 'numeric' else
                   option_exact_match(vote['prediction'], reference, option_labels=item['option_labels']))
        result[original] = dict(plan_id=state['plan']['plan_id'], original_key=original,
                                aggregator_version=AGGREGATOR, extractor_version=EXTRACTOR,
                                response_sha256=[r['sha256'] for r in responses],
                                samples=len(keys), correct=correct, **vote)
    return result


def inspect_aggregates(root, state):
    expected, actual = expected_aggregates(state), {}
    for row in poc.read_rows(Path(root) / 'aggregates.jsonl'):
        key = row.get('original_key')
        if key in actual or key not in expected or row != expected[key]:
            raise ValueError('SC aggregation is duplicated or differs from committed responses.')
        actual[key] = row
    return actual


def commit_aggregates(root, state):
    actual = inspect_aggregates(root, state)
    for key, row in expected_aggregates(state).items():
        if key not in actual:
            poc.append_jsonl(Path(root) / 'aggregates.jsonl', row)


def accounting(state, keys):
    keys = set(keys)
    attempts = [a for a in state['attempts'].values() if a['key'] in keys]
    tokens = Counter(dict(input_tokens=0, output_tokens=0, cached_input_tokens=0, total_tokens=0))
    known, held, unknown = 0, 0, 0
    for a in attempts:
        if a['state'] == 'request_not_dispatched':
            continue
        usage = a['outcome'].get('usage') if a['outcome'] else None
        if usage is not None:
            tokens.update(usage)
            known += poc._cost(state['plan'], usage)
        else:
            held += a['reserved']
            unknown += 1
    calls = sum(a['state'] not in {'reserved', 'request_not_dispatched'} for a in attempts)
    return dict(known_provider_tokens=dict(tokens), physical_reserved_attempts=len(attempts),
                api_calls=calls, response_count=sum(k in state['responses'] for k in keys),
                failed_requests=sum(a['state'] == 'request_failed' for a in attempts),
                unknown_usage_attempts=unknown, usage_complete=unknown == 0,
                known_api_cost_usd=poc.dollars(known),
                total_inference_cost_usd=poc.dollars(known) if unknown == 0 else None,
                unresolved_maximum_cost_usd=poc.dollars(held))


def _metrics(state, group):
    outcomes = []
    keys = [key for slots in group.values() for key in slots]
    for (mode, original), slots in group.items():
        if mode == 'self_consistency':
            if original in state['aggregates']:
                outcomes.append(state['aggregates'][original])
        elif slots[0] in state['scores']:
            outcomes.append(state['scores'][slots[0]])
    planned, scored = len(group), len(outcomes)
    correct = sum(r['correct'] for r in outcomes)
    return dict(planned=planned, scored=scored, correct=correct, incorrect=scored-correct,
                accuracy=correct/planned if planned else None,
                coverage=scored/planned if planned else None, provisional=scored != planned,
                unresolved_ties=sum(r.get('status') == 'unresolved_tie' for r in outcomes),
                unresolved_no_valid_answers=sum(r.get('status') == 'unresolved_no_valid_answers' for r in outcomes),
                invalid_samples=sum(state['responses'][k]['parsed']['invalid'] for k in keys if k in state['responses']),
                truncated_samples=sum(state['responses'][k].get('finish_reason') == 'length'
                                      for k in keys if k in state['responses']),
                pending_samples=sum(k not in state['responses'] for k in keys),
                scoring_pending_samples=sum(k in state['responses'] and k not in state['scores'] for k in keys),
                failed_samples=sum(state['states'][k] == 'failed' for k in keys),
                ambiguous_samples=sum(state['states'][k] == 'ambiguous' for k in keys),
                api_latency_seconds=sum(state['responses'][k]['completion']['latency']
                                        for k in keys if k in state['responses']),
                evaluator_wall_seconds=sum(state['scores'][k].get('evaluation', {}).get('container_wall_seconds', 0)
                                           for k in keys if k in state['scores']),
                **accounting(state, keys))


def report_state(root, state):
    mode_rows, item_rows = {}, {}
    all_groups = groups(state)
    for mode in state['plan']['modes']:
        selected = {g: keys for g, keys in all_groups.items() if g[0] == mode}
        benchmark_rows = {}
        for benchmark in poc.NAMES:
            subset = {g: keys for g, keys in selected.items()
                      if state['items'][keys[0]]['benchmark'] == benchmark}
            benchmark_rows[benchmark] = (dict(applicable=False, reason='HumanEval SC deferred', accuracy=None)
                                         if not subset else dict(applicable=True, **_metrics(state, subset)))
        shared = {g: keys for g, keys in selected.items()
                  if state['items'][keys[0]]['benchmark'] != 'humaneval'}
        mode_rows[mode] = dict(benchmarks=benchmark_rows, shared_five_benchmark_comparison=_metrics(state, shared),
                               mode_total=_metrics(state, selected))
        for (m, original), slots in selected.items():
            samples = []
            for key in slots:
                response = state['responses'].get(key)
                samples.append(dict(key=key, sample_index=state['items'][key]['sample_index'],
                                    state=state['states'][key],
                                    parsed=response['parsed'] if response else None,
                                    score=state['scores'].get(key),
                                    finish_reason=response.get('finish_reason') if response else None,
                                    attempts=[dict(attempt_id=aid, **a) for aid, a in state['attempts'].items()
                                              if a['key'] == key], **accounting(state, [key])))
            item_rows[f'{m}/{original}'] = dict(samples=samples,
                aggregate=state['aggregates'].get(original) if m == 'self_consistency' else None,
                **accounting(state, slots))
    return dict(plan_id=state['plan']['plan_id'], model=state['plan']['config']['model'],
                cohort_plan_id=state['plan']['cohort_plan_id'], scope='Frozen validation comparison; no evidence of communication benefit.',
                samples=state['plan']['samples'],
                generation_settings={k: state['plan']['config'][k] for k in
                                     ('temperature', 'max_output_tokens', 'timeout', 'minimum_request_interval_seconds')},
                template_version=TEMPLATE, extractor_version=EXTRACTOR, aggregator_version=AGGREGATOR,
                nominal_calls=state['plan']['nominal_calls'],
                modes=mode_rows, items=item_rows, **accounting(state, state['items']),
                remaining_authorized_budget_usd=poc.dollars(state['budget_remaining_nano_usd']),
                usage_bound_violations=state['bound_violations'],
                writer_lock_present=(Path(root) / 'writer.lock').exists(),
                caveats=['Accuracy uses the full applicable frozen cohort; partial runs are provisional.',
                         'A tied SC vote takes the smallest number or the earliest letter and is then scored; a vote with no valid answers is incorrect. Pending transport failures are incomplete samples.',
                         'HumanEval is separate from the shared five-benchmark comparison.',
                         'Known cross-benchmark duplicates prevent interpreting pooled items as independent observations.',
                         'Unknown usage retains reservations; local accounting is not an invoice or account spending limit.'])
