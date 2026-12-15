"""Offline final-test freeze. Deliberately distinct from a development study.

This format cannot be used by development authorization/train/evaluate commands.
It preserves real learned artifacts with their original study identity.
"""
from pathlib import Path
import shutil

from ... import final_cohort, final_test_sample
from ...arithmetic_data import digest, question_group
from ...code_evaluator import evaluator_source_hash
from . import study
from .artifacts import identity, read, seal, verified, write
from .config import BENCHMARKS, Config
from .graph import Graph

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BANKS = ROOT/'results/agentprune/choice_v2_format_check_12_live_v1'


def _sources():
    paths = list((ROOT/'src').glob('*.py'))
    paths += list(Path(__file__).parent.glob('*.py'))
    paths += [ROOT/p for p in ('experiments/agentprune_final_plan.py',
        'experiments/agentprune.py', 'experiments/agentprune_final.py',
        'containers/humaneval/worker.py', '.dockerignore',
        'configs/humaneval_image.yaml', 'containers/humaneval/Dockerfile',
        'research/openai_rate_limits/2026-12-01_gpt4o_mini_dashboard.png',
        'configs/agentprune_answer_contract_v2.json', 'configs/openai_rate_limits.json')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}


def _banks(root):
    # Historical source identity is preserved, never replaced with current hashes.
    manifest, config, development, private = study.load(root, current=False)
    sid = identity(manifest)
    completion = verified(read(root/'completion_verified.json'))
    replay = verified(read(root/'keyless_completed_replay_verified.json'))
    if (manifest['fixture'] or config.answer_contract != 'explicit_choice_v2'
            or config.evaluation_arms != ('pruned',)
            or completion['study_id'] != sid or completion['status'] != 'complete'
            or replay['study_id'] != sid or replay['new_calls'] != 0
            or replay['reward_evaluations'] != 0 or replay['new_scores'] != 0
            or digest(root/'calls.jsonl') != completion['journal_file_sha256']
            or digest(root/'calls.jsonl') != replay['journal_sha256']
            or identity(read(root/'final_report.json')) != completion['final_report_sha256']):
        raise ValueError('Completed real v2 setup/replay evidence required.')
    for name in BENCHMARKS:
        bank = study.learned(root, name, manifest, simulated=False)
        expected = [i['key'] for i in private['training'] if i['benchmark'] == name]
        if (bank['training_keys'] != expected or len(expected) != config.training_questions
                or not bank['optimizer'] or len(bank['history']) != config.iterations
                or digest(root/f'learned_{name}.json') != replay['bank_hashes'][f'learned_{name}.json']):
            raise ValueError('Learned bank/setup/replay mismatch.')
    return manifest, config, development, private, completion


def prepare(output, *, bank_root=DEFAULT_BANKS, cohort_config='configs/final_test_cohort.yaml',
            budget_nano_usd=20_000_000_000, sample=False):
    if type(budget_nano_usd) is not int or budget_nano_usd < 1:
        raise ValueError('A positive proposed ceiling is required; this is not funding approval.')
    output, bank_root = Path(output), Path(bank_root).resolve()
    if output.exists():
        raise FileExistsError('Prepare a fresh final plan; never rewrite an old freeze.')
    origin, config, development, private, completion = _banks(bank_root)
    membership, public, _ = final_cohort.build(cohort_config)
    exposed = private['training'] + development
    groups = {question_group(i['question']) for i in exposed}
    if any(question_group(i['question']) in groups for i in public):
        raise ValueError('Final-test question overlaps setup or prospective development exposure.')
    from ...humaneval_data import read_lock
    allowed = set(read_lock()['split_membership']['train'])
    if any(i['reference'] not in allowed for i in private['training'] if i['benchmark']=='humaneval'):
        raise ValueError('Setup violates active HumanEval training lock.')
    if origin['provenance']['evaluator_source_sha256'] != evaluator_source_hash():
        raise ValueError('Isolated evaluator changed; review before freezing.')
    # Validate the complete historical attempt chain, including retained failures.
    book = study.ledger(bank_root, origin, config, False)
    sources = _sources()
    output.mkdir(parents=True)
    final_cohort.prepare(cohort_config, output/'cohort')
    frozen_membership, _, _ = final_cohort.check(output/'cohort')
    if frozen_membership['cohort_id'] != membership['cohort_id']:
        raise ValueError('Cohort changed during preparation.')
    evidence = ['study.json', 'public.json', 'private.json', 'completion_verified.json',
                'keyless_completed_replay_verified.json', 'final_report.json', 'calls.jsonl']
    evidence += [f'learned_{name}.json' for name in BENCHMARKS]
    for name in evidence:
        target = output/'origin'/name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(bank_root/name, target)
    for name in sources:
        target = output/'source_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    files = {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}
    chosen = final_test_sample.select(public) if sample else public
    calls = sum(config.question_calls(i['benchmark']) for i in chosen)
    plan = dict(schema=2, kind='agentprune_final_test_plan', scope='final_test',
        cohort_id=membership['cohort_id'],
        counts=dict(final_test_sample.COUNTS) if sample else final_cohort.COUNTS,
        selected_count=len(chosen),
        settings=config.to_dict(), evaluation_arms=['pruned'], setup_policy='reuse_frozen_real_banks_no_training',
        inference_policy=config.inference_policy, new_setup_calls=0, logical_generation_calls=calls,
        origin=dict(path=str(bank_root), study_id=identity(origin), source_sha256=origin['source_sha256'],
                    setup_keys=[i['key'] for i in private['training']],
                    setup_known_usd=completion['setup_known_usd'],
                    held_failed_attempt_exposure_usd=completion['held_failed_attempt_exposure_usd'],
                    ledger_summary=book.summary()),
        evaluator=dict(settings=origin['provenance']['evaluator'], source_sha256=evaluator_source_hash(),
                       scoring_split='test', prepared_root=membership['humaneval_prepared'],
                       hidden_tests='offline_only_after_outputs_commit'),
        isolation=dict(setup_and_prospective_development_overlap=[], historical_development_overlap=[],
                       public_task_file='cohort/questions.jsonl', offline_reference_file='cohort/references.jsonl'),
        final_policy=dict(invalid_outputs='retain_and_score_false', repair_calls=False,
                          replacement_questions=False, tune_from_test=False,
                          committed_response_replay='reuse_without_generation',
                          infrastructure_or_unknown_usage='stop_and_preserve_reservations'),
        reporting=['per_benchmark_correctness_and_completion_bounds', 'calls_tokens_message_bytes_latency',
                   'evaluation_only_and_setup_inclusive_costs', 'unknown_usage_exposure'],
        funding=dict(authorized=False, receipt_scope='final_test', development_receipts_valid=False,
                     budget_nano_usd=budget_nano_usd),
        limits=dict(budget_nano_usd=budget_nano_usd, max_calls=calls+100,
                    evaluation_budget_nano_usd=budget_nano_usd, evaluation_max_calls=calls+100,
                    setup_budget_nano_usd=1, setup_max_calls=1),
        pricing=origin['pricing'], versions=origin['versions'],
        execution=dict(adapter='agentprune_final_v1', question_workers=1, context_token_bound=128000,
                       automatic_retries=False, receipt_lifetime_seconds=86400,
                       awake_guard='macos_lid_open_and_process_idle_sleep_prevention'),
        readiness=dict(plan_frozen=True, adapter_implemented=True, launch_ready=False, provider_calls_made=0,
            remaining=['Recheck isolated evaluator with public synthetic probes before code execution.',
                       'Confirm exact-model access, rates, headroom and authorize a bounded final-test budget.']),
        source_files=sources, files=files)
    if sample:
        plan['membership'] = final_test_sample.STUDY
        plan['selected_keys'] = [i['key'] for i in chosen]
    write(output/'plan.json', seal(plan))
    check(output)
    return plan


def check(root, *, current=True):
    root = Path(root)
    plan = verified(read(root/'plan.json'))
    if (plan['kind'] != 'agentprune_final_test_plan' or plan['scope'] != 'final_test'
            or plan['funding']['authorized'] is not False or plan['evaluation_arms'] != ['pruned']):
        raise ValueError('Invalid offline final-plan scope/funding.')
    if plan['schema'] == 2:
        calls, limit = plan['logical_generation_calls'], plan['funding']['budget_nano_usd']
        if (type(limit) is not int or limit < 1 or plan['execution']['adapter'] != 'agentprune_final_v1'
                or plan['execution']['question_workers'] != 1
                or plan['limits'] != dict(budget_nano_usd=limit, max_calls=calls+100,
                    evaluation_budget_nano_usd=limit, evaluation_max_calls=calls+100,
                    setup_budget_nano_usd=1, setup_max_calls=1)):
            raise ValueError('Invalid final-test execution/cost limits.')
    elif plan['schema'] != 1:
        raise ValueError('Unsupported final-plan schema.')
    for name, expected in plan['files'].items():
        if digest(root/name) != expected:
            raise ValueError('Frozen final-plan artifact changed: '+name)
    for name, expected in plan['source_files'].items():
        if digest(root/'source_snapshot'/name) != expected or (current and digest(ROOT/name) != expected):
            raise ValueError('Final-plan source drift: '+name)
    cohort, public, _ = final_cohort.check(root/'cohort', current=current)
    sample = plan.get('membership') == final_test_sample.STUDY
    chosen = final_test_sample.select(public) if sample else public
    origin, config, _, _, _ = _banks(root/'origin')
    saved_settings = read(root/'origin/study.json')['config']
    # Older banks omit math_agents. from_dict fills that field from the saved
    # agent count. Compare the resolved configs, not the JSON lists and tuples.
    resolved_settings = Config.from_dict(saved_settings).to_dict()
    expected_counts = dict(final_test_sample.COUNTS) if sample else final_cohort.COUNTS
    if (cohort['cohort_id'] != plan['cohort_id'] or plan['counts'] != expected_counts
            or plan['selected_count'] != len(chosen)
            or (sample and plan.get('selected_keys') != [i['key'] for i in chosen])
            or Config.from_dict(plan['settings']).to_dict() != resolved_settings
            or plan['origin']['study_id'] != identity(origin)
            or plan['logical_generation_calls'] != sum(config.question_calls(i['benchmark']) for i in chosen)):
        raise ValueError('Final-plan membership/settings/bank binding changed.')
    for name in BENCHMARKS:
        bank = study.learned(root/'origin', name, origin, False)
        graph = Graph(config.for_benchmark(name)).load(bank['graph'])
        if graph.state() != bank['graph']:
            raise ValueError('Learned-bank reload differs.')
    return dict(plan_id=identity(plan), cohort_id=cohort['cohort_id'], selected_count=len(chosen),
                counts=plan['counts'], logical_generation_calls=plan['logical_generation_calls'],
                real_banks_verified=6, provider_calls_made=0, funding_authorized=False, launch_ready=False)
