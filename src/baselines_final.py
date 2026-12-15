"""Held-out runners for the seven comparison baselines.

Vanilla, Chain-of-Thought, and Self-Consistency are one agent. Fully connected,
empty, ring, and the fixed static_sparse edges are the four-agent, two-round
graphs. static_sparse is the configured edges in the lock, never a sampled graph.
Self-Consistency does not call HumanEval; those 80 tasks stay explicitly unsupported.

Saved calls replay. A provider failure with unknown usage stops the method and
is not retried. References and hidden tests are loaded only while scoring.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path

import yaml

from . import final_cohort, final_test_sample, poster_subset, reasoning_modes, single_agent_poc as poc
from .evaluation import exact_match, option_exact_match
from .llm_client import Completion
from .method_execution import Ledger, writer
from .method_protocol import MethodRequest
from .topology import make_topology


ROOT = poc.ROOT
LOCK = ROOT / 'configs/baselines/final_test.yaml'
SINGLE = {'vanilla', 'cot', 'self_consistency'}
GRAPHS = {'fully_connected', 'empty', 'ring', 'static_sparse'}
METHODS = ('vanilla', 'cot', 'self_consistency', 'fully_connected', 'empty', 'ring', 'static_sparse')


def configuration():
    value = yaml.safe_load(LOCK.read_text(encoding='utf-8'))
    edges = [tuple(edge) for edge in value['static_sparse_edges']]
    expected = dict(
        schema_version=1, profile='baselines_final_test_v1',
        cohort_config='configs/final_test_cohort.yaml', methods=list(METHODS),
        static_sparse_edges=[[0, 1], [1, 2], [2, 3]], agents=4, rounds=2,
        self_consistency_samples=5, self_consistency_humaneval='unsupported',
        model='gpt-4o-mini-2024-07-18', temperature=1.0, vanilla_temperature=1.0,
        max_output_tokens=2048,
        timeout=60, context_token_limit=128000, minimum_request_interval_seconds=0.12,
        smoke_policy='first_two_per_benchmark_count_toward_2286',
        budget_nano_usd=dict(vanilla=10_000_000_000, cot=10_000_000_000,
                             self_consistency=25_000_000_000, fully_connected=40_000_000_000,
                             empty=40_000_000_000, ring=40_000_000_000, static_sparse=40_000_000_000),
        pricing=dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75,
                     output_nano_usd_per_token=600,
                     source='https://developers.openai.com/api/docs/models/gpt-4o-mini'))
    if value != expected or edges != [(0, 1), (1, 2), (2, 3)]:
        raise ValueError('Baseline final-test lock differs from the reviewed settings.')
    make_topology('static_sparse', expected['agents'], edges, False)
    return expected


def smoke_keys(public):
    return [item['key'] for name in poc.NAMES for item in [row for row in public if row['benchmark'] == name][:2]]


def poster_keys(public):
    """120 poster questions. The first two of each benchmark are the smoke items."""
    return list(poster_subset.matches_frozen_prefix(public))


def slots(method, item, settings):
    """Deterministic call slots. HumanEval Self-Consistency has none."""
    if method not in METHODS:
        raise ValueError('Unknown baseline.')
    if method == 'self_consistency' and item['benchmark'] == 'humaneval':
        return ()
    if method in SINGLE:
        count = settings['self_consistency_samples'] if method == 'self_consistency' else 1
        return tuple(f"{item['key']}/sample/{index}" for index in range(count))
    names = [f"{item['key']}/round/{rnd}/agent/{agent}"
             for rnd in range(1, settings['rounds'] + 1) for agent in range(settings['agents'])]
    if item['answer_format'] == 'code':
        names.append(f"{item['key']}/synthesis")
    return tuple(names)


class ReplayBackend:
    """One generate() call per armed slot. Committed slots do not touch the provider."""

    simulated = False

    def __init__(self, ledger, live, model):
        self.ledger, self.live, self.model, self.pending = ledger, live, model, []

    def arm(self, names):
        self.pending = list(names)

    def generate(self, prompt):
        if not self.pending:
            raise RuntimeError('Baseline runner made an unexpected provider call.')
        slot = self.pending.pop(0)
        request = MethodRequest(({'role': 'user', 'content': prompt},), top_logprobs=5)
        result = self.ledger.call(slot, request, self.live)
        usage = result.usage
        return Completion(result.text, usage['input_tokens'], usage['output_tokens'], result.latency)


def prepare(output, *, checked_at):
    settings = configuration()
    stamp = datetime.fromisoformat(checked_at)
    if stamp.tzinfo is None or abs((datetime.now(timezone.utc) - stamp).total_seconds()) > 7 * 24 * 3600:
        raise ValueError('Pricing check must be a timezone-aware timestamp within 7 days.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cohort = final_cohort.prepare(ROOT / settings['cohort_config'], output / 'cohort')
    public = poc.read_rows(output / 'cohort/questions.jsonl')
    manifest = dict(schema_version=1, profile=settings['profile'], study='final_test_2286_v1',
                    settings=settings, cohort_id=cohort['cohort_id'], selected_count=2286,
                    counts=dict(final_cohort.COUNTS), smoke_keys=smoke_keys(public),
                    poster_keys=poster_keys(public),
                    humaneval_prepared=cohort['humaneval_prepared'],
                    pricing_checked_at=stamp.isoformat(), provider_calls_made=0)
    manifest['plan_id'] = poc.object_hash(manifest)
    poc.write_json(output / 'manifest.json', manifest)
    return dict(plan_id=manifest['plan_id'], questions=2286, smoke=len(manifest['smoke_keys']),
                provider_calls_made=0)


SAMPLE_COUNTS = dict(gsm8k=100, aqua_rat=100, multi_arith=100, svamp=100, mmlu=100, humaneval=80)


def prepare_sample(output, *, checked_at):
    """Keyless plan for the locked 580 questions. Writes no receipt and makes no provider call."""
    settings = configuration()
    stamp = datetime.fromisoformat(checked_at)
    if stamp.tzinfo is None or abs((datetime.now(timezone.utc) - stamp).total_seconds()) > 7 * 24 * 3600:
        raise ValueError('Pricing check must be a timezone-aware timestamp within 7 days.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cohort = final_cohort.prepare(ROOT / settings['cohort_config'], output / 'cohort')
    public = poc.read_rows(output / 'cohort/questions.jsonl')
    selected = list(final_test_sample.draw([item['key'] for item in public]))
    if (cohort['cohort_id'] != poster_subset.COHORT_ID or selected != list(final_test_sample.membership())
            or poc.object_hash(selected) != final_test_sample.KEYS_SHA256):
        raise ValueError('Parent cohort did not reproduce the locked 580-question test.')
    manifest = dict(schema_version=1, profile=settings['profile'], study='final_test_sample_580_v1',
                    settings=settings, cohort_id=cohort['cohort_id'], selected_count=580,
                    counts=dict(SAMPLE_COUNTS), selected_keys=selected,
                    sample_keys_sha256=final_test_sample.KEYS_SHA256,
                    humaneval_prepared=cohort['humaneval_prepared'],
                    pricing_checked_at=stamp.isoformat(), provider_calls_made=0)
    manifest['plan_id'] = poc.object_hash(manifest)
    poc.write_json(output / 'manifest.json', manifest)
    return dict(plan_id=manifest['plan_id'], questions=580, provider_calls_made=0)


def check(path):
    path = Path(path)
    manifest = poc.read_json(path / 'manifest.json')
    body = {key: value for key, value in manifest.items() if key != 'plan_id'}
    settings = configuration()
    cohort, public, _ = final_cohort.check(path / 'cohort', current=False)
    if (poc.object_hash(body) != manifest.get('plan_id') or manifest.get('settings') != settings
            or manifest.get('cohort_id') != cohort['cohort_id']):
        raise ValueError('Baseline plan does not match the lock or its parent cohort.')
    study = manifest.get('study')
    if study == 'final_test_2286_v1':
        if (manifest.get('selected_count') != 2286 or manifest.get('counts') != dict(final_cohort.COUNTS)
                or manifest.get('smoke_keys') != smoke_keys(public)
                or manifest.get('poster_keys') != poster_keys(public)):
            raise ValueError('Baseline plan does not match the frozen 2,286 questions.')
    elif study == 'final_test_sample_580_v1':
        selected = list(manifest.get('selected_keys') or ())
        expected = list(final_test_sample.draw([item['key'] for item in public]))
        if (manifest.get('selected_count') != 580 or manifest.get('counts') != SAMPLE_COUNTS
                or selected != expected or expected != list(final_test_sample.membership())
                or manifest.get('sample_keys_sha256') != final_test_sample.KEYS_SHA256
                or poc.object_hash(selected) != final_test_sample.KEYS_SHA256):
            raise ValueError('Baseline plan does not match the locked 580-question test.')
    else:
        raise ValueError('Unknown baseline plan study.')
    return manifest, public


def selection(manifest, public, stage):
    """Questions for one stage. The 580 plan has no smoke, poster, or remaining stage."""
    if manifest.get('study') == 'final_test_sample_580_v1':
        if stage != 'sample':
            raise ValueError('The 580-question plan runs with stage sample. '
                             'Smoke, poster, and remaining stay on the historical plan.')
        return list(manifest['selected_keys'])
    if stage not in {'smoke', 'poster', 'remaining'}:
        raise ValueError('The 2,286 plan uses stage smoke, poster, or remaining.')
    if stage == 'smoke':
        return list(manifest['smoke_keys'])
    if stage == 'poster':
        return list(manifest['poster_keys'])
    return [item['key'] for item in public if item['key'] not in set(manifest['smoke_keys'])]


def authorize(plan, output, *, method, stage, funding_confirmed):
    manifest, public = check(plan)
    selection(manifest, public, stage)
    if method not in METHODS or funding_confirmed is not True:
        raise ValueError('Name the baseline, the stage, and confirm funding. This writes a receipt only.')
    output = Path(output)
    if not output.name.endswith('_approval.json') or output.exists():
        raise ValueError('Use a fresh ignored filename ending in _approval.json.')
    now = datetime.now(timezone.utc)
    receipt = dict(schema_version=1, plan_id=manifest['plan_id'], method=method, stage=stage,
                   budget_nano_usd=manifest['settings']['budget_nano_usd'][method],
                   funding_confirmed=True, issued_at=now.isoformat(),
                   expires_at=(now + timedelta(hours=6)).isoformat(), provider_calls_made=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    poc.write_json(output, receipt)
    output.chmod(0o600)
    return dict(authorization_file=str(output), method=method, stage=stage, provider_calls_made=0)


def _receipt(path, manifest, method, stage):
    receipt = poc.read_json(path)
    expected = dict(schema_version=1, plan_id=manifest['plan_id'], method=method, stage=stage,
                    budget_nano_usd=manifest['settings']['budget_nano_usd'][method],
                    funding_confirmed=True, provider_calls_made=0)
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('Baseline receipt does not match this plan, method, and stage.')
    issued, expires = datetime.fromisoformat(receipt['issued_at']), datetime.fromisoformat(receipt['expires_at'])
    now = datetime.now(timezone.utc)
    if issued.tzinfo is None or expires.tzinfo is None or not issued <= now < expires:
        raise ValueError('Baseline receipt is expired. Write a new receipt; do not reuse the old file.')
    return receipt


def _ledger_config(manifest, method):
    settings = manifest['settings']
    return dict(model=settings['model'], max_output_tokens=settings['max_output_tokens'],
                context_token_limit=settings['context_token_limit'],
                minimum_request_interval_seconds=settings['minimum_request_interval_seconds'],
                budget_nano_usd=settings['budget_nano_usd'][method], pricing=settings['pricing'])


def _outcome_path(root, key):
    return Path(root) / 'outcomes' / f'{poc.object_hash(key)}.json'


def _score_path(root, key):
    return Path(root) / 'scores' / f'{poc.object_hash(key)}.json'


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def _single(item, method, backend):
    mode = 'cot' if method == 'self_consistency' else method
    prompt_item = dict(item, reasoning_mode=mode)
    answers = []
    while backend.pending:
        completion = backend.generate(reasoning_modes.render_prompt(prompt_item, mode))
        parsed = reasoning_modes.parse_response(prompt_item, completion.text, finish_reason=None)
        answers.append(parsed['prediction'])
    if backend.pending:
        raise RuntimeError('Baseline runner did not consume its call slots.')
    if method == 'self_consistency':
        summary = reasoning_modes.aggregate(answers)
        return dict(prediction=summary['prediction'], status=summary['status'], samples=len(answers))
    parsed_status = 'valid' if answers[0] is not None else 'invalid'
    return dict(prediction=answers[0], status=parsed_status, samples=1)


def _graph(item, method, backend, settings):
    from .runner import run_question
    edges = tuple(tuple(edge) for edge in settings['static_sparse_edges'])
    result = run_question(item['question'], backend, settings['agents'], settings['rounds'], method, edges,
                          answer_format=item['answer_format'], option_labels=item['option_labels'])
    if backend.pending:
        raise RuntimeError('Graph runner did not consume its call slots.')
    return dict(prediction=result['prediction'], status='recorded', samples=settings['agents'] * settings['rounds'])


def execute_item(item, method, settings, ledger, live):
    names = slots(method, item, settings)
    if not names:
        return dict(schema_version=1, key=item['key'], benchmark=item['benchmark'], method=method,
                    status='unsupported', reason='self_consistency_humaneval', prediction=None, slots=[])
    state = ledger.inspect()
    if state['blocking_unknown_usage_attempts'] or state['bound_violations'] or state['model_errors']:
        raise RuntimeError('Unresolved baseline call blocks further dispatch. The saved journal was kept.')
    backend = ReplayBackend(ledger, live, settings['model'])
    backend.arm(names)
    if any(name not in state['responses'] for name in names) and live is None:
        raise RuntimeError('Uncommitted baseline slot has no provider. No call was invented.')
    body = _single(item, method, backend) if method in SINGLE else _graph(item, method, backend, settings)
    body.update(schema_version=1, key=item['key'], benchmark=item['benchmark'], method=method, slots=list(names))
    return body


def _score_text(item, prediction, reference):
    if item['answer_format'] == 'numeric':
        return exact_match(prediction, reference)
    if item['answer_format'] == 'option':
        return option_exact_match(prediction, reference, option_labels=item['option_labels'])
    raise ValueError('Code scoring stays on the isolated evaluator.')


def _score_code(item, prediction, prepared, evaluator):
    import json as _json
    from .code_evaluator import ContainerEvaluator
    task_id = item['key'].split('/', 1)[1]
    found = None
    with (Path(prepared) / 'humaneval_test_evaluator.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = _json.loads(line)
            if row['task_id'] == task_id:
                found = row
                break
    if found is None or found['prompt'] != item['question']:
        raise ValueError('HumanEval test task does not match the public scaffold.')
    task = {key: found[key] for key in ('task_id', 'prompt', 'test', 'entry_point')}
    if prediction is None:
        return False
    if evaluator is None:
        evaluator = ContainerEvaluator(yaml.safe_load((ROOT / 'configs/humaneval.yaml').read_text(encoding='utf-8'))['evaluator'])
    result = evaluator.evaluate(task, prediction)
    if result.get('passed') is None:
        raise RuntimeError('Isolated HumanEval scoring did not return a pass/fail result.')
    return result['passed'] is True


def score_saved(root, manifest, item, reference, *, evaluator=None):
    path = _score_path(root, item['key'])
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    outcome = json.loads(_outcome_path(root, item['key']).read_text(encoding='utf-8'))
    if outcome.get('status') == 'unsupported':
        row = dict(key=item['key'], correct=None, status='unsupported')
    elif item['answer_format'] == 'code':
        row = dict(key=item['key'], correct=_score_code(item, outcome['prediction'], manifest['humaneval_prepared'], evaluator),
                   status='scored')
    else:
        row = dict(key=item['key'], correct=_score_text(item, outcome['prediction'], reference), status='scored')
    _write(path, row)
    return row


def run(plan, root, authorization, method, *, stage='smoke', resume=False, live_factory=None, evaluator=None,
        progress=None, ledger_factory=Ledger):
    manifest, public = check(plan)
    if method not in METHODS:
        raise ValueError('Baseline run needs a known method.')
    root = Path(root)
    plan = Path(plan).resolve()
    if root.resolve() == plan or root.resolve() in plan.parents or plan in root.resolve().parents:
        raise ValueError('Plan and run directories must be separate.')
    selected = selection(manifest, public, stage)
    if stage == 'remaining':
        missing = [key for key in manifest['smoke_keys'] if not _score_path(root, key).is_file()]
        if missing:
            raise ValueError('Score the 12 smoke questions before the remaining questions.')
    binding = dict(schema_version=1, kind='baselines_final_v1', plan_id=manifest['plan_id'], method=method,
                   prompt_contract='direct_v1' if method == 'vanilla' else 'reasoning_v1')
    if root.exists() and (root / 'execution.json').is_file():
        existing = poc.read_json(root / 'execution.json')
        if existing != binding:
            raise ValueError('Existing baseline journal is a different method or prompt contract. Use a fresh directory.')
        if not resume:
            raise ValueError('Existing baseline journal requires explicit resume of the same method.')
    elif root.exists() and any(path.name != 'writer.lock' for path in root.iterdir()):
        raise ValueError('Baseline run directory is not empty. Use a fresh directory.')
    else:
        if resume:
            raise ValueError('Cannot resume a baseline run that has no journal.')
    by_key = {item['key']: item for item in public}
    pending = [by_key[key] for key in selected if not _outcome_path(root, key).is_file()]
    if not pending and all(_score_path(root, key).is_file() for key in selected):
        return report(root)
    if pending or any(not _score_path(root, key).is_file() for key in selected):
        _receipt(authorization, manifest, method, stage)
    if datetime.now(timezone.utc).date() >= datetime(2027, 1, 14).date():
        raise ValueError('Frozen model shutdown date reached. No provider was constructed.')
    return _run_body(plan, root, manifest, method, selected, pending, by_key, live_factory, evaluator, binding,
                     progress=progress, ledger_factory=ledger_factory)


def _run_body(plan, root, manifest, method, selected, pending, by_key, live_factory, evaluator, binding, progress=None,
              ledger_factory=Ledger):
    live_box = {}
    try:
        return _run_locked(plan, root, manifest, method, selected, pending, by_key, live_factory, evaluator, binding,
                           live_box, progress=progress, ledger_factory=ledger_factory)
    finally:
        live = live_box.get('live')
        if live is not None and hasattr(live, 'close'):
            live.close()


def _question_latency(ledger, names):
    responses = ledger.inspect()['responses']
    total = 0.0
    counted = 0
    for name in names:
        row = responses.get(name)
        if row is None:
            continue
        latency = row.get('completion', {}).get('latency')
        if isinstance(latency, (int, float)):
            total += float(latency)
            counted += 1
    return total, counted


def _run_locked(plan, root, manifest, method, selected, pending, by_key, live_factory, evaluator, binding, live_box,
                progress=None, ledger_factory=Ledger):
    live = None
    with writer(root):
        if not (root / 'execution.json').is_file():
            poc.write_json(root / 'execution.json', binding)
        ledger = ledger_factory(root, manifest['plan_id'], _ledger_config(manifest, method))
        references = final_cohort.check(plan / 'cohort', current=False)[2]
        done = len(selected) - len(pending)
        if progress is not None:
            progress(dict(event='start', method=method, total=len(selected), done=done, remaining=len(pending),
                          plan_id=manifest['plan_id']))
        if pending:
            state = ledger.inspect()
            needs_live = any(name not in state['responses']
                             for item in pending for name in slots(method, item, manifest['settings']))
            if needs_live:
                if live_factory is not None:
                    live = live_factory()
                else:
                    from dotenv import load_dotenv
                    from .method_backend import OpenAIMethodLLM
                    load_dotenv(ROOT / '.env')
                    settings = manifest['settings']
                    temperature = settings['vanilla_temperature'] if method == 'vanilla' else settings['temperature']
                    live = OpenAIMethodLLM(api_key=os.environ.get('OPENAI_API_KEY', ''), model=settings['model'],
                                           max_output_tokens=settings['max_output_tokens'],
                                           temperature=temperature, timeout=settings['timeout'])
                live_box['live'] = live
            for offset, item in enumerate(pending, start=1):
                names = slots(method, item, manifest['settings'])
                outcome = execute_item(item, method, manifest['settings'], ledger, live)
                _write(_outcome_path(root, item['key']), outcome)
                score = score_saved(root, manifest, item, references.get(item['key']), evaluator=evaluator)
                state = ledger.inspect()
                latency, latency_calls = _question_latency(ledger, names)
                if progress is not None:
                    progress(dict(event='question', method=method, index=done + offset, total=len(selected),
                                  key=item['key'], benchmark=item['benchmark'], outcome_status=outcome.get('status'),
                                  correct=score.get('correct'), score_status=score.get('status'),
                                  question_latency_seconds=latency, question_calls=latency_calls,
                                  known_cost_nano_usd=state['known_cost_nano_usd'],
                                  known_tokens=state['known_tokens'], physical_calls=state['physical_calls']))
        for key in selected:
            if not _score_path(root, key).is_file():
                score_saved(root, manifest, by_key[key], references.get(key), evaluator=evaluator)
        result = report(root)
        if progress is not None:
            state = ledger.inspect()
            progress(dict(event='done', method=method, total=len(selected), report=result,
                          known_cost_nano_usd=state['known_cost_nano_usd'],
                          known_tokens=state['known_tokens'], physical_calls=state['physical_calls']))
    return result


def report(root):
    root = Path(root)
    binding = poc.read_json(root / 'execution.json')
    scores = [json.loads(path.read_text(encoding='utf-8')) for path in sorted((root / 'scores').glob('*.json'))]
    applicable = [row for row in scores if row['status'] == 'scored']
    correct = sum(row['correct'] is True for row in applicable)
    return dict(method=binding['method'], plan_id=binding['plan_id'], scored=len(applicable),
                correct=correct, unsupported=sum(row['status'] == 'unsupported' for row in scores),
                scores_used_for_tuning=False, provider_calls_made_by_report=0)
