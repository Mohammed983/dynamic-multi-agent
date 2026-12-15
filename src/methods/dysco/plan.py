"""Offline, hash-bound DySCo plans importing the original 282 identities."""
from collections import Counter
from dataclasses import asdict
import importlib.metadata
from pathlib import Path
import shutil

import yaml

from ...arithmetic_data import ROOT, digest, object_hash
from ...method_cohort import load_frozen_cohort
from ...paired_execution import publish, read_json
from ... import single_agent_poc as poc
from . import VARIANT, prompts, parsing
from .policy import Policy
from .runner import SUPPORTED

SCHEMA = 1
CHOICES = dict(prompts=prompts.VERSION, divergence='canonical_answer_inequality', relevance='homogeneous_zero',
               message_cost='min_1_utf8_bytes_div_4_div_cost_scale', verifier='same_model_independent_revised_state',
               agreement='unique_unweighted_plurality_ties_zero', update='simultaneous_revised_batch',
               entropy='natural_log_strict_threshold_after_round', weighted_ties='unresolved',
               invalid_output='committed_invalid_item_no_repair', normalization='disabled',
               revision_reasoning='revision_reason_field', trust_initialization='per_question_one_over_n',
               parser=parsing.VERSION)


def code_identity():
    paths = list(Path(__file__).parent.glob('*.py')) + [ROOT / 'experiments/dysco.py',
        ROOT / 'experiments/dysco_validation.py', ROOT / 'configs/dysco_validation_profile.json']
    paths += [ROOT / 'src' / (n + '.py') for n in ('method_execution', 'method_protocol', 'method_cohort',
        'openai_client', 'single_agent_poc', 'arithmetic_data', 'evaluation', 'paired_execution',
        'execution', 'llm_client', 'pilot', 'experiment_plan')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def versions():
    result = {}
    for name in ('openai', 'PyYAML', 'numpy', 'datasets', 'pyarrow'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def configuration(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if not isinstance(cfg, dict) or set(cfg) != {'variant', 'cohort_plan', 'generation_config',
            'context_token_limit', 'smoke_deadline_seconds', 'policy'} or cfg['variant'] != VARIANT:
        raise ValueError('Expected the explicit controlled DySCo configuration.')
    policy = Policy(**cfg['policy'])
    if policy.agents != 6 or policy.rounds != 3 or policy.neighbors != 2:
        raise ValueError('This named variant fixes six agents, k=2 and three communication rounds.')
    if (type(cfg['context_token_limit']) is not int or not 4096 <= cfg['context_token_limit'] <= 128000 or
            type(cfg['smoke_deadline_seconds']) is not int or not 1 <= cfg['smoke_deadline_seconds'] <= 7200):
        raise ValueError('Invalid DySCo context/deadline bound.')
    for key in ('cohort_plan', 'generation_config'):
        cfg[key] = str(poc.resolve(cfg[key]))
    shared = poc.configuration(cfg['generation_config'])
    # Bind to the shared comparison settings. No quiet decoding change.
    if (shared['max_output_tokens'] != 2048 or shared['temperature'] != 1 or shared['timeout'] != 60 or
            shared['minimum_request_interval_seconds'] < 5):
        raise ValueError('DySCo requires the saved shared generation settings.')
    return cfg, shared, policy


def summary(plan):
    return {k: plan[k] for k in ('plan_id', 'variant', 'selected_count', 'supported_count',
                                'unsupported_count', 'maximum_calls', 'smoke_maximum_calls', 'budget_nano_usd')}


def prepare(config_path, output, *, budget_usd):
    cfg, shared, policy = configuration(config_path)
    cohort, items, _ = load_frozen_cohort(cfg['cohort_plan'])
    budget = poc.money(budget_usd)
    root = Path(output).resolve()
    if root.exists():
        raise ValueError('Plan destination exists; choose a fresh destination.')
    source = Path(cfg['cohort_plan'])
    root.mkdir(parents=True)
    shutil.copytree(source, root / 'cohort')
    supported = [i['key'] for i in items if i['benchmark'] in SUPPORTED]
    smoke = [k for k in cohort['smoke_keys'] if k in supported]
    generation = {k: shared[k] for k in ('model', 'max_output_tokens', 'temperature', 'timeout',
                                       'minimum_request_interval_seconds', 'pricing')}
    plan = dict(schema=SCHEMA, variant=VARIANT, reproduction=False, choices=CHOICES,
                policy=asdict(policy), generation=generation, config=cfg,
                config_path=str(Path(config_path).resolve()), config_sha256=digest(Path(config_path)),
                shared_config_sha256=digest(Path(cfg['generation_config'])),
                cohort_plan_id=cohort['plan_id'], selected_count=282, supported_count=len(supported),
                unsupported_count=282-len(supported), supported_keys=supported, smoke_keys=smoke,
                maximum_calls=len(supported)*policy.maximum_calls,
                smoke_maximum_calls=len(smoke)*policy.maximum_calls,
                budget_nano_usd=budget, context_token_limit=cfg['context_token_limit'],
                smoke_deadline_seconds=cfg['smoke_deadline_seconds'], versions=versions(), source=code_identity(),
                files={f'cohort/{name}': digest(root/'cohort'/name) for name in ('manifest.json', *poc.PLAN_FILES)},
                upstream=dict(status='unverified_pdf_only_no_executable_code',
                              candidate_commit='ea0696f59402da22fe80b1d7f23cf2419a7e142b',
                              paper='https://arxiv.org/abs/2606.01828v1'), provider_calls_made=0)
    plan['plan_id'] = object_hash(plan)
    publish(root/'manifest.json', plan)  # Completion marker last.
    return summary(plan)


def check(path, *, current=True):
    root = Path(path).resolve()
    plan = read_json(root/'manifest.json')
    # Original plans predate the explicit parser version. They remain readable,
    # but current execution requires the complete current choices/source binding.
    prompt_versions = (prompts.VERSION, *prompts.HISTORICAL_VERSIONS)
    accepted_choices = (*(dict(CHOICES, prompts=v, parser=p) for v in prompt_versions
                           for p in parsing.HISTORICAL_VERSIONS), CHOICES, *(dict(CHOICES, prompts=v) for v in prompt_versions),
                        *(dict({k:x for k,x in CHOICES.items() if k != 'parser'}, prompts=v)
                          for v in prompt_versions))
    if (plan.get('schema') != SCHEMA or plan.get('variant') != VARIANT or plan.get('reproduction') is not False or
            plan.get('choices') not in accepted_choices or
            plan.get('plan_id') != object_hash({k: v for k, v in plan.items() if k != 'plan_id'})):
        raise ValueError('Invalid/incompatible DySCo plan identity.')
    if current and plan['choices'] != CHOICES:
        raise ValueError('DySCo prompt protocol changed or parser changed; prepare a fresh plan, preserving historical outcomes.')
    expected_files = {f'cohort/{name}' for name in ('manifest.json', *poc.PLAN_FILES)}
    if set(plan['files']) != expected_files or any(digest(root/f) != h for f, h in plan['files'].items()):
        raise ValueError('Frozen DySCo cohort file mismatch.')
    cohort, items, refs = load_frozen_cohort(root/'cohort', verify_sources=current)
    supported = [i['key'] for i in items if i['benchmark'] in SUPPORTED]
    policy = Policy(**plan['policy'])
    if (plan['supported_keys'] != supported or plan['smoke_keys'] != [k for k in cohort['smoke_keys'] if k in supported] or
            Counter(i['benchmark'] for i in items if i['key'] in plan['smoke_keys']) != dict.fromkeys(SUPPORTED, 2) or
            plan['supported_count'] != 250 or plan['unsupported_count'] != 32 or plan['selected_count'] != 282 or
            plan['maximum_calls'] != 250*policy.maximum_calls or plan['smoke_maximum_calls'] != 10*policy.maximum_calls or
            plan['cohort_plan_id'] != cohort['plan_id'] or type(plan['budget_nano_usd']) is not int or plan['budget_nano_usd'] <= 0 or
            policy.agents != 6 or policy.rounds != 3 or policy.neighbors != 2 or
            plan['context_token_limit'] != plan['config']['context_token_limit'] or
            plan['smoke_deadline_seconds'] != plan['config']['smoke_deadline_seconds']):
        raise ValueError('DySCo cohort/policy bounds differ.')
    if current:
        _, shared, checked_policy = configuration_from_plan(plan)
        if (code_identity() != plan['source'] or versions() != plan['versions'] or checked_policy != policy or
                {k: shared[k] for k in plan['generation']} != plan['generation']):
            raise ValueError('Executable/settings/dependencies changed; prepare a fresh plan, preserving the cohort.')
    return plan, items, refs


def configuration_from_plan(plan):
    # Config content is sealed; live execution also checks its original source.
    if digest(Path(plan['config_path'])) != plan['config_sha256']:
        raise ValueError('DySCo configuration changed; prepare a fresh plan.')
    cfg = plan['config']
    path = Path(cfg['generation_config'])
    if digest(path) != plan['shared_config_sha256']:
        raise ValueError('Shared generation configuration changed.')
    original, shared, policy = configuration(plan['config_path'])
    if original != cfg:
        raise ValueError('Frozen DySCo configuration differs from its source.')
    if cfg['policy'] != plan['policy'] or cfg['variant'] != VARIANT:
        raise ValueError('Policy/config binding differs.')
    return cfg, shared, policy
