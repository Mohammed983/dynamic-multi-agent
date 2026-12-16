"""Held-out runner for the vote-utility MLP on the locked poster test subset.

The Monday poster split is the first 20 frozen final-test questions per benchmark
(120 total; configs/poster_subset_120.yaml). Round 1 has no edges; round 2 uses the
MLP with the frozen top_k=1 and threshold=0.0 selection rule.

The answer_agreement_v1 checkpoint cannot drive HumanEval. When a validated
python_ast_v1 code checkpoint is configured (configs/mlp_heldout_dual.yaml), this
runner routes code tasks to that controller, adds a synthesis call slot, and
scores via the isolated HumanEval evaluator. Without a code checkpoint, HumanEval
stays explicitly unsupported.

This runner does not require the historical 282-question development cohort on
disk. It assembles the 120 locked keys from the same prepared sources the final
cohort uses, and refuses to run if those keys drift.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import statistics
import time

import yaml

from . import arithmetic_data, baselines_final as base, mmlu_data, poster_subset, single_agent_poc as poc
from .code_support import ANSWER_FEATURE_SEMANTICS, CODE_FEATURE_SEMANTICS
from .method_execution import Ledger, writer
from .mlp_controllers import MLPControllerSet, call_slots
from .paired_execution import read_json, read_rows
from .topology import make_topology


ROOT = poc.ROOT
LOCK = ROOT / 'configs/mlp_heldout.yaml'
DUAL_LOCK = ROOT / 'configs/mlp_heldout_dual.yaml'
DUAL_K2_LOCK = ROOT / 'configs/mlp_heldout_dual_k2.yaml'
METHOD = 'mlp'

_SHARED = dict(
    schema_version=1,
    cohort_config='configs/final_test_cohort.yaml', method='mlp',
    agents=4, rounds=2, mlp_threshold=0.0, top_k=1,
    mlp_checkpoint='results/openai_paired/checkpoints/mlp_openai_gated_v2.pt',
    weights_sha256='642a4024c82a7aa2841ba324524ad5c6d881720001ed0a8e92bf51f688f8c2d2',
    feature_semantics=ANSWER_FEATURE_SEMANTICS,
    model='gpt-4o-mini-2024-07-18', temperature=1.0, max_output_tokens=2048,
    timeout=60, context_token_limit=128000, minimum_request_interval_seconds=0.12,
    smoke_policy='first_two_per_benchmark_count_toward_2286',
    budget_nano_usd=40_000_000_000,
    pricing=dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75,
                 output_nano_usd_per_token=600,
                 source='https://developers.openai.com/api/docs/models/gpt-4o-mini'))


def _answer_only_lock():
    return dict(_SHARED, profile='mlp_heldout_poster_v1', humaneval='unsupported')


def _dual_lock(code_checkpoint, code_weights, *, profile='mlp_heldout_poster_dual_v1', top_k=1):
    supported = bool(code_checkpoint)
    return dict(_SHARED, profile=profile, top_k=top_k,
                humaneval=('supported_with_code_checkpoint' if supported
                           else 'unsupported_until_code_checkpoint'),
                code_mlp_checkpoint=code_checkpoint, code_weights_sha256=code_weights)


def lock_for_profile(profile: str) -> Path:
    if profile == 'mlp_heldout_poster_v1':
        return LOCK
    if profile == 'mlp_heldout_poster_dual_v1':
        return DUAL_LOCK
    if profile == 'mlp_heldout_poster_dual_k2_v1':
        return DUAL_K2_LOCK
    raise ValueError(f'Unknown MLP held-out profile: {profile}')


def _settings_for_compare(settings):
    """Answer-only manifests omit null code fields; runtime injects them for routing."""
    if settings.get('profile') == 'mlp_heldout_poster_v1':
        return {key: value for key, value in settings.items()
                if key not in {'code_mlp_checkpoint', 'code_weights_sha256'}}
    return settings


def configuration(lock_path: Path | None = None):
    path = Path(lock_path) if lock_path is not None else LOCK
    value = yaml.safe_load(path.read_text(encoding='utf-8'))
    profile = value.get('profile')
    if profile == 'mlp_heldout_poster_v1':
        expected = _answer_only_lock()
        if value != expected:
            raise ValueError('MLP held-out lock differs from the reviewed settings.')
        # Runtime routing uses null code fields even though the frozen file omits them.
        value = dict(expected, code_mlp_checkpoint=None, code_weights_sha256=None)
    elif profile in {'mlp_heldout_poster_dual_v1', 'mlp_heldout_poster_dual_k2_v1'}:
        expected_k = 2 if profile == 'mlp_heldout_poster_dual_k2_v1' else 1
        expected = _dual_lock(value.get('code_mlp_checkpoint'), value.get('code_weights_sha256'),
                              profile=profile, top_k=expected_k)
        if value != expected:
            raise ValueError('MLP dual held-out lock differs from the reviewed settings.')
        if value['code_mlp_checkpoint'] and not value['code_weights_sha256']:
            raise ValueError('Dual MLP lock requires code_weights_sha256 when a code checkpoint is set.')
    else:
        raise ValueError(f'Unknown MLP held-out profile: {profile}')
    controllers = controller_set(value)
    if controllers.answer.provenance.get('feature_semantics') != ANSWER_FEATURE_SEMANTICS:
        raise ValueError('Answer MLP feature semantics mismatch.')
    if controllers.supports_code and controllers.code.provenance.get('feature_semantics') != CODE_FEATURE_SEMANTICS:
        raise ValueError('Code MLP feature semantics mismatch.')
    make_topology('dynamic', value['agents'], (), False)
    return value


def controller_set(settings) -> MLPControllerSet:
    return MLPControllerSet.from_paths(
        settings['mlp_checkpoint'],
        code_path=settings.get('code_mlp_checkpoint'),
        threshold=settings['mlp_threshold'], top_k=settings['top_k'],
        answer_weights_sha256=settings['weights_sha256'],
        code_weights_sha256=settings.get('code_weights_sha256'))


def slots(item, settings, controllers: MLPControllerSet | None = None):
    controllers = controllers or controller_set(settings)
    return call_slots(item, agents=settings['agents'], rounds=settings['rounds'],
                      controller_set=controllers)


def _assemble_poster():
    """Build the 120 locked poster items and references from prepared sources."""
    cohort_cfg = yaml.safe_load((ROOT / 'configs/final_test_cohort.yaml').read_text(encoding='utf-8'))
    native = poc.configuration(ROOT / cohort_cfg['native_config'])
    gsm, _ = poc.native_source(native, 'gsm8k', fetch=False)
    aqua, _ = poc.native_source(native, 'aqua_rat', fetch=False)
    arithmetic_data.check_preparation(ROOT / cohort_cfg['arithmetic_prepared'])
    arith_root = ROOT / cohort_cfg['arithmetic_prepared']
    mlock = yaml.safe_load((ROOT / cohort_cfg['mmlu_lock']).read_text(encoding='utf-8'))
    mroot = ROOT / mlock['prepared_data']
    if (poc.digest(mroot / 'mmlu_test_questions.jsonl') != mlock['public_source_sha256']
            or poc.digest(mroot / 'mmlu_test_references.jsonl') != mlock['reference_source_sha256']):
        raise ValueError('MMLU preparation content differs from the exact-153 lock.')
    mmlu_items = mmlu_data.prepared_items(mroot, 'mmlu', 'test', 153, 888, checked=True)
    if [i.item_id for i in mmlu_items] != mlock['question_ids']:
        raise ValueError('Exact ordered MMLU test-153 membership differs.')
    hlock = yaml.safe_load((ROOT / cohort_cfg['humaneval_lock']).read_text(encoding='utf-8'))
    hroot = ROOT / cohort_cfg['humaneval_prepared']
    if read_json(hroot / 'manifest.json')['source'] != hlock:
        raise ValueError('HumanEval preparation must use active v2 lock.')
    he_q = {r['item_id']: r for r in read_rows(hroot / 'humaneval_test_questions.jsonl')}

    by_key = {}
    refs = {}
    # GSM8K / AQUA-RAT: first 20 of published test (matches frozen final-test order).
    for index, row in enumerate(gsm['test'][:20]):
        item_id = f"gsm8k:{native['gsm8k_revision']}:test:{index}"
        key = f'gsm8k/{item_id}'
        by_key[key] = dict(key=key, benchmark='gsm8k', item_id=item_id, question=row['question'],
                           split='test', provenance=dict(revision=native['gsm8k_revision'],
                                                         source_split='test', source_row=index),
                           answer_format='numeric', option_labels='ABCDE')
        refs[key] = row['answer']
    for index, row in enumerate(aqua['test'][:20]):
        item_id = f"aqua_rat:{native['aqua_revision']}:test:{index}"
        key = f'aqua_rat/{item_id}'
        question = poc.AQUARAT.format_question(row['question'], row['options'])
        by_key[key] = dict(key=key, benchmark='aqua_rat', item_id=item_id, question=question,
                           split='test', provenance=dict(revision=native['aqua_revision'],
                                                         source_split='test', source_row=index),
                           answer_format='option', option_labels='ABCDE')
        refs[key] = row['correct'].strip().upper()
    for name in ('multi_arith', 'svamp'):
        public = read_rows(arith_root / f'{name}_test_questions.jsonl')[:20]
        ref_map = {r['item_id']: r['reference'] for r in read_rows(arith_root / f'{name}_test_references.jsonl')}
        for row in public:
            key = f"{name}/{row['item_id']}"
            by_key[key] = dict(key=key, benchmark=name, item_id=row['item_id'], question=row['question'],
                               split='test', provenance=row['provenance'],
                               answer_format='numeric', option_labels='ABCDE')
            refs[key] = ref_map[row['item_id']]
    for item in mmlu_items[:20]:
        key = f'mmlu/{item.item_id}'
        by_key[key] = dict(key=key, benchmark='mmlu', item_id=item.item_id, question=item.question,
                           split='test', provenance=item.provenance,
                           answer_format='option', option_labels='ABCD')
        refs[key] = item.reference
    for task_id in hlock['split_membership']['test'][:20]:
        row = he_q[task_id]
        key = f'humaneval/{task_id}'
        by_key[key] = dict(key=key, benchmark='humaneval', item_id=task_id, question=row['question'],
                           split='test', provenance=row['provenance'],
                           answer_format='code', option_labels='ABCDE')
        refs[key] = task_id  # scoring reference is the task id; hidden tests stay evaluator-only

    ordered = list(poster_subset.membership())
    missing = [key for key in ordered if key not in by_key]
    if missing:
        raise ValueError(f'Poster keys missing from assembled sources: {missing[:3]}')
    public = [by_key[key] for key in ordered]
    references = [dict(key=key, reference=refs[key]) for key in ordered]
    if [row['key'] for row in public] != ordered:
        raise ValueError('Assembled poster order differs from the locked 120 keys.')
    return public, references, str(hroot.resolve())


def prepare(output, *, checked_at, lock_path: Path | None = None):
    settings = configuration(lock_path)
    stamp = datetime.fromisoformat(checked_at)
    if stamp.tzinfo is None or abs((datetime.now(timezone.utc) - stamp).total_seconds()) > 7 * 24 * 3600:
        raise ValueError('Pricing check must be a timezone-aware timestamp within 7 days.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    public, references, humaneval_prepared = _assemble_poster()
    (output / 'cohort').mkdir()
    for name, rows in (('questions.jsonl', public), ('references.jsonl', references)):
        with (output / 'cohort' / name).open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    controllers = controller_set(settings)
    smoke = [key for name in poc.NAMES for key in [k for k in poster_subset.membership() if k.startswith(name + '/')][:2]]
    lock_file = Path(lock_path) if lock_path is not None else lock_for_profile(settings['profile'])
    manifest = dict(schema_version=1, profile=settings['profile'], study='poster_subset_120_v1',
                    lock=str(lock_file.relative_to(ROOT) if lock_file.is_absolute() and ROOT in lock_file.parents
                             else lock_file),
                    settings=settings, selected_count=120,
                    poster_keys=list(poster_subset.membership()), smoke_keys=smoke,
                    parent_cohort_id=poster_subset.COHORT_ID,
                    keys_sha256=poster_subset.KEYS_SHA256,
                    humaneval_prepared=humaneval_prepared,
                    checkpoint_weights_sha256=controllers.answer_weights_sha256,
                    code_checkpoint_weights_sha256=controllers.code_weights_sha256,
                    controllers=controllers.descriptor(),
                    sequential_question_workers=1,
                    pricing_checked_at=stamp.isoformat(), provider_calls_made=0,
                    scores_used_for_tuning=False, replaces_final_test=False)
    manifest['plan_id'] = poc.object_hash(manifest)
    poc.write_json(output / 'manifest.json', manifest)
    return dict(plan_id=manifest['plan_id'], questions=120, smoke=len(smoke),
                poster=len(manifest['poster_keys']), profile=settings['profile'],
                provider_calls_made=0)


def check(path):
    path = Path(path)
    manifest = poc.read_json(path / 'manifest.json')
    body = {key: value for key, value in manifest.items() if key != 'plan_id'}
    lock_path = lock_for_profile(manifest.get('profile', 'mlp_heldout_poster_v1'))
    if manifest.get('lock'):
        lock_path = ROOT / manifest['lock'] if not Path(manifest['lock']).is_absolute() else Path(manifest['lock'])
    settings = configuration(lock_path)
    public = poc.read_rows(path / 'cohort/questions.jsonl')
    if (poc.object_hash(body) != manifest.get('plan_id')
            or _settings_for_compare(manifest.get('settings') or {}) != _settings_for_compare(settings)
            or manifest.get('selected_count') != 120
            or manifest.get('poster_keys') != list(poster_subset.membership())
            or [row['key'] for row in public] != list(poster_subset.membership())
            or manifest.get('keys_sha256') != poster_subset.KEYS_SHA256
            or manifest.get('parent_cohort_id') != poster_subset.COHORT_ID
            or manifest.get('checkpoint_weights_sha256') != settings['weights_sha256']
            or manifest.get('code_checkpoint_weights_sha256', settings.get('code_weights_sha256'))
               != settings.get('code_weights_sha256')
            or manifest.get('sequential_question_workers', 1) != 1
            or manifest.get('replaces_final_test') is not False
            or manifest.get('scores_used_for_tuning') is not False):
        raise ValueError('MLP poster plan does not match the lock, checkpoint, or the frozen 120 keys.')
    return manifest, public


def authorize(plan, output, *, stage, funding_confirmed):
    manifest, _ = check(plan)
    if stage not in {'smoke', 'poster'} or funding_confirmed is not True:
        raise ValueError('Name smoke or poster and confirm funding. This writes a receipt only.')
    output = Path(output)
    if not output.name.endswith('_approval.json') or output.exists():
        raise ValueError('Use a fresh ignored filename ending in _approval.json.')
    now = datetime.now(timezone.utc)
    receipt = dict(schema_version=1, plan_id=manifest['plan_id'], method=METHOD, stage=stage,
                   budget_nano_usd=manifest['settings']['budget_nano_usd'],
                   funding_confirmed=True, issued_at=now.isoformat(),
                   expires_at=(now + timedelta(hours=6)).isoformat(), provider_calls_made=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    poc.write_json(output, receipt)
    output.chmod(0o600)
    return dict(authorization_file=str(output), method=METHOD, stage=stage, provider_calls_made=0)


def _receipt(path, manifest, stage):
    receipt = poc.read_json(path)
    expected = dict(schema_version=1, plan_id=manifest['plan_id'], method=METHOD, stage=stage,
                    budget_nano_usd=manifest['settings']['budget_nano_usd'],
                    funding_confirmed=True, provider_calls_made=0)
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('MLP receipt does not match this plan and stage.')
    issued, expires = datetime.fromisoformat(receipt['issued_at']), datetime.fromisoformat(receipt['expires_at'])
    now = datetime.now(timezone.utc)
    if issued.tzinfo is None or expires.tzinfo is None or not issued <= now < expires:
        raise ValueError('MLP receipt is expired. Write a new receipt; do not reuse the old file.')
    return receipt


def _ledger_config(manifest):
    settings = manifest['settings']
    return dict(model=settings['model'], max_output_tokens=settings['max_output_tokens'],
                context_token_limit=settings['context_token_limit'],
                minimum_request_interval_seconds=settings['minimum_request_interval_seconds'],
                budget_nano_usd=settings['budget_nano_usd'], pricing=settings['pricing'])


def _question_latency(ledger, names):
    """Sum recorded provider completion latencies for this question's slots."""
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


def execute_item(item, settings, ledger, live, controllers: MLPControllerSet):
    names = slots(item, settings, controllers)
    controller = controllers.for_item(item)
    if not names or controller is None:
        return dict(schema_version=1, key=item['key'], benchmark=item['benchmark'], method=METHOD,
                    status='unsupported', reason='mlp_answer_agreement_humaneval', prediction=None, slots=[],
                    generation_seconds=0.0, provider_latency_seconds=0.0, question_calls=0)
    state = ledger.inspect()
    if state['blocking_unknown_usage_attempts'] or state['bound_violations'] or state['model_errors']:
        raise RuntimeError('Unresolved MLP call blocks further dispatch. The saved journal was kept.')
    backend = base.ReplayBackend(ledger, live, settings['model'])
    backend.arm(names)
    if any(name not in state['responses'] for name in names) and live is None:
        raise RuntimeError('Uncommitted MLP slot has no provider. No call was invented.')
    from .runner import run_question
    started = time.perf_counter()
    result = run_question(item['question'], backend, settings['agents'], settings['rounds'],
                          'dynamic', (), controller=controller,
                          answer_format=item['answer_format'], option_labels=item['option_labels'])
    generation_seconds = time.perf_counter() - started
    if backend.pending:
        raise RuntimeError('MLP runner did not consume its call slots.')
    edges = [record['edges'] for record in result['trace']]
    samples = settings['agents'] * settings['rounds'] + (1 if item['answer_format'] == 'code' else 0)
    provider_latency, question_calls = _question_latency(ledger, names)
    # After explicit slot recovery, wall time covers only the live remainder; use the
    # larger of wall and summed provider latencies so mean seconds stay comparable.
    generation_seconds = max(generation_seconds, provider_latency)
    return dict(schema_version=1, key=item['key'], benchmark=item['benchmark'], method=METHOD,
                prediction=result['prediction'], status='recorded', samples=samples,
                slots=list(names), round_edges=edges,
                feature_semantics=controller.provenance.get('feature_semantics'),
                generation_seconds=generation_seconds,
                provider_latency_seconds=provider_latency,
                question_calls=question_calls)


def run(plan, root, authorization, *, stage='poster', resume=False, live_factory=None, evaluator=None,
        ledger_factory=Ledger):
    manifest, public = check(plan)
    if stage not in {'smoke', 'poster'}:
        raise ValueError('MLP poster runner supports smoke or poster only (full 2,286 needs the historical cohort).')
    root = Path(root)
    plan = Path(plan).resolve()
    if root.resolve() == plan or root.resolve() in plan.parents or plan in root.resolve().parents:
        raise ValueError('Plan and run directories must be separate.')
    selected = manifest['smoke_keys'] if stage == 'smoke' else manifest['poster_keys']
    binding = dict(schema_version=1, kind=manifest['profile'], plan_id=manifest['plan_id'], method=METHOD,
                   weights_sha256=manifest['checkpoint_weights_sha256'],
                   code_weights_sha256=manifest.get('code_checkpoint_weights_sha256'),
                   mlp_threshold=manifest['settings']['mlp_threshold'], top_k=manifest['settings']['top_k'],
                   stage=stage, sequential_question_workers=1)
    if root.exists() and (root / 'execution.json').is_file():
        if not resume or poc.read_json(root / 'execution.json') != binding:
            raise ValueError('Existing MLP journal requires explicit resume of the same binding.')
    elif root.exists() and any(path.name != 'writer.lock' for path in root.iterdir()):
        raise ValueError('MLP run directory is not empty. Use a fresh directory.')
    else:
        if resume:
            raise ValueError('Cannot resume an MLP run that has no journal.')
    by_key = {item['key']: item for item in public}
    pending = [by_key[key] for key in selected if not base._outcome_path(root, key).is_file()]
    if not pending and all(base._score_path(root, key).is_file() for key in selected):
        return report(root)
    if pending or any(not base._score_path(root, key).is_file() for key in selected):
        _receipt(authorization, manifest, stage)
    if datetime.now(timezone.utc).date() >= datetime(2027, 1, 14).date():
        raise ValueError('Frozen model shutdown date reached. No provider was constructed.')
    return _run_body(plan, root, manifest, selected, pending, by_key, live_factory, evaluator, binding,
                     ledger_factory)


def _run_body(plan, root, manifest, selected, pending, by_key, live_factory, evaluator, binding,
              ledger_factory=Ledger):
    live_box = {}
    try:
        return _run_locked(plan, root, manifest, selected, pending, by_key, live_factory, evaluator, binding,
                           live_box, ledger_factory)
    finally:
        live = live_box.get('live')
        if live is not None and hasattr(live, 'close'):
            live.close()


def _run_locked(plan, root, manifest, selected, pending, by_key, live_factory, evaluator, binding, live_box,
                ledger_factory=Ledger):
    settings = manifest['settings']
    controllers = controller_set(settings)
    live = None
    with writer(root):
        if not (root / 'execution.json').is_file():
            poc.write_json(root / 'execution.json', binding)
        ledger = ledger_factory(root, manifest['plan_id'], _ledger_config(manifest))
        if pending:
            state = ledger.inspect()
            needs_live = any(name not in state['responses']
                             for item in pending for name in slots(item, settings, controllers))
            if needs_live:
                if live_factory is not None:
                    live = live_factory()
                else:
                    from dotenv import load_dotenv
                    from .method_backend import OpenAIMethodLLM
                    load_dotenv(ROOT / '.env')
                    live = OpenAIMethodLLM(api_key=os.environ.get('OPENAI_API_KEY', ''), model=settings['model'],
                                           max_output_tokens=settings['max_output_tokens'],
                                           temperature=settings['temperature'], timeout=settings['timeout'])
                live_box['live'] = live
            # One question at a time: no worker pool, no concurrent agent trials.
            for item in pending:
                base._write(base._outcome_path(root, item['key']),
                            execute_item(item, settings, ledger, live, controllers))
        references = {row['key']: row['reference'] for row in poc.read_rows(plan / 'cohort/references.jsonl')}
        for key in selected:
            if not base._score_path(root, key).is_file():
                base.score_saved(root, manifest, by_key[key], references.get(key), evaluator=evaluator)
    return report(root)


def _usage_config_from_plan(root):
    for candidate in (root.parent / 'plan' / 'manifest.json', root.parent / 'manifest.json'):
        if candidate.is_file():
            settings = poc.read_json(candidate).get('settings')
            if settings:
                return dict(model=settings['model'], max_output_tokens=settings['max_output_tokens'],
                            context_token_limit=settings['context_token_limit'],
                            minimum_request_interval_seconds=settings['minimum_request_interval_seconds'],
                            budget_nano_usd=settings['budget_nano_usd'], pricing=settings['pricing'])
    return None


def report(root):
    root = Path(root)
    binding = poc.read_json(root / 'execution.json')
    scores = [json.loads(path.read_text(encoding='utf-8')) for path in sorted((root / 'scores').glob('*.json'))]
    outcomes = [json.loads(path.read_text(encoding='utf-8'))
                for path in sorted((root / 'outcomes').glob('*.json'))]
    applicable = [row for row in scores if row['status'] == 'scored']
    correct = sum(row['correct'] is True for row in applicable)
    by_bench = {}
    for row in scores:
        bench = row['key'].split('/', 1)[0]
        bucket = by_bench.setdefault(bench, dict(scored=0, correct=0, unsupported=0))
        if row['status'] == 'unsupported':
            bucket['unsupported'] += 1
        elif row['status'] == 'scored':
            bucket['scored'] += 1
            bucket['correct'] += int(row['correct'] is True)
    timed = [row for row in outcomes
             if row.get('status') == 'recorded' and isinstance(row.get('generation_seconds'), (int, float))]
    mean_seconds = statistics.mean(row['generation_seconds'] for row in timed) if timed else None
    provider_rows = [row for row in timed if isinstance(row.get('provider_latency_seconds'), (int, float))]
    mean_provider_latency = (statistics.mean(row['provider_latency_seconds'] for row in provider_rows)
                             if provider_rows else None)
    metrics = dict(mean_generation_seconds=mean_seconds,
                   mean_provider_latency_seconds=mean_provider_latency,
                   timed_questions=len(timed),
                   physical_calls=None, known_cost_usd=None, known_tokens=None,
                   input_tokens=None, output_tokens=None, cached_input_tokens=None)
    config = _usage_config_from_plan(root)
    if config is not None and (root / 'calls.jsonl').is_file():
        # allow_abandoned: poster journals may retain explicit unknown-usage dispositions.
        state = Ledger(root, binding['plan_id'], config, allow_abandoned=True).inspect()
        tokens = state['known_tokens']
        metrics.update(
            physical_calls=state['physical_calls'],
            known_cost_usd=state['known_cost_nano_usd'] / 1e9,
            known_cost_nano_usd=state['known_cost_nano_usd'],
            known_tokens=int(tokens.get('input_tokens', 0) + tokens.get('output_tokens', 0)),
            input_tokens=int(tokens.get('input_tokens', 0)),
            output_tokens=int(tokens.get('output_tokens', 0)),
            cached_input_tokens=int(tokens.get('cached_input_tokens', 0)),
            unknown_usage_attempts=state['unknown_usage_attempts'],
            reserved_exposure_nano_usd=state['reserved_exposure_nano_usd'])
    return dict(method=binding['method'], plan_id=binding['plan_id'], stage=binding.get('stage'),
                profile=binding.get('kind'), weights_sha256=binding.get('weights_sha256'),
                code_weights_sha256=binding.get('code_weights_sha256'),
                top_k=binding.get('top_k'),
                scored=len(applicable), correct=correct,
                accuracy=(correct / len(applicable) if applicable else None),
                unsupported=sum(row['status'] == 'unsupported' for row in scores),
                by_benchmark=by_bench, scores_used_for_tuning=False, replaces_final_test=False,
                sequential_question_workers=binding.get('sequential_question_workers', 1),
                provider_calls_made_by_report=0, **metrics)
