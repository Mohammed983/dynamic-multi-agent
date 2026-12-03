"""Offline, immutable plans for the fixed 282-item controlled comparison."""
import importlib.metadata
import math
from collections import Counter
from pathlib import Path
import shutil

import yaml

from ... import single_agent_poc as poc
from ...method_cohort import load_frozen_cohort
from ...code_evaluator import evaluator_source_hash
from ...method_protocol import TaskView
from ...paired_execution import publish, read_json
from . import prompts
from .schemas import PROFILE, roles

ROOT = poc.ROOT
PACKAGES = ('numpy', 'networkx', 'openai', 'PyYAML', 'torch', 'sentence-transformers',
            'transformers', 'huggingface-hub', 'tokenizers', 'safetensors')
PINNED_COHORT = 'af10ac554715ef4bb94bc79fde265540dcf96ec79f6d0ad44649d5a523ab98fd'
COHORT_FILES = ('manifest.json', *poc.PLAN_FILES)


def load_cohort(path):
    manifest, items, refs = load_frozen_cohort(path, verify_sources=False)
    smoke = manifest['smoke_keys']
    if (len(smoke) != len(set(smoke)) or not set(smoke) <= {i['key'] for i in items} or
            Counter(i['benchmark'] for i in items if i['key'] in smoke) != dict.fromkeys(poc.NAMES, 2)):
        raise ValueError('Expected exactly two historical smoke keys per benchmark.')
    return manifest, items, refs


def source_identity():
    """Bind executable dependencies, without unrelated concurrent method code."""
    names = ['src/' + name + '.py' for name in (
        'arithmetic_data', 'benchmarks', 'bounded_process', 'code_evaluator', 'code_support',
        'cohort', 'evaluation', 'execution', 'experiment_plan', 'humaneval_data', 'llm_client',
        'method_cohort', 'method_execution', 'method_protocol', 'openai_client', 'paired_execution', 'paired_plan',
        'pilot', 'single_agent_poc', 'topology')]
    names += ['experiments/dytopo.py', 'requirements.txt', 'requirements-dytopo.txt',
              'configs/dytopo_encoder.json']
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'src/methods/dytopo').glob('*.py'))]
    return poc.object_hash({name: poc.digest(ROOT / name) for name in sorted(names)})


def versions():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def configuration(path):
    value = yaml.safe_load(Path(path).read_text())
    expected = {'profile', 'cohort_plan', 'rounds', 'early_stop', 'threshold', 'max_in_degree',
                'max_context_tokens', 'encoder_spec', 'encoder_path'}
    if not isinstance(value, dict) or set(value) != expected or value['profile'] != PROFILE:
        raise ValueError('Only the named paper-grounded controlled profile is implemented.')
    if (type(value['rounds']) is not int or not 1 <= value['rounds'] <= 10 or
            type(value['early_stop']) is not bool or type(value['threshold']) not in (int, float) or
            not math.isfinite(value['threshold']) or not -1 <= value['threshold'] <= 1 or
            type(value['max_in_degree']) is not int or not 1 <= value['max_in_degree'] <= 5 or
            type(value['max_context_tokens']) is not int or not 4096 <= value['max_context_tokens'] <= 120000):
        raise ValueError('Invalid DyTopo protocol settings.')
    return value


def prepare(config_path, output, budget_usd):
    cfg = configuration(config_path)
    cohort_path = resolve(cfg.pop('cohort_plan'))
    historical, items, _ = load_cohort(cohort_path)
    if historical['plan_id'] != PINNED_COHORT:
        raise ValueError('DyTopo requires the saved historical cohort identity, not a replacement cohort.')
    spec = read_json(resolve(cfg.pop('encoder_spec')))
    canonical_spec = read_json(ROOT / 'configs/dytopo_encoder.json')
    if spec != canonical_spec:
        raise ValueError('Use the reviewed pinned MiniLM artifact manifest.')
    cfg['encoder_path'] = str(resolve(cfg['encoder_path']))
    generation = {k: historical['config'][k] for k in
                  ('model', 'temperature', 'max_output_tokens', 'timeout', 'minimum_request_interval_seconds', 'pricing')}
    count = lambda rows: sum((len(roles(TaskView.from_item(i))) + 1) * cfg['rounds'] for i in rows)
    plan = dict(schema_version=1, method='dytopo', profile=PROFILE,
                reproduction_status='paper_grounded_adaptation_official_parity_unavailable',
                prompt_version=prompts.VERSION, config=cfg, generation=generation,
                budget_nano_usd=poc.money(budget_usd), budget_usd=poc.dollars(poc.money(budget_usd)),
                max_context_tokens=cfg['max_context_tokens'], encoder=spec,
                source_sha256=source_identity(), versions=versions(),
                cohort_plan_id=historical['plan_id'], selected_count=282,
                smoke_keys=historical['smoke_keys'], nominal_call_cap=count(items),
                smoke_call_cap=count([i for i in items if i['key'] in historical['smoke_keys']]),
                evaluator=historical['evaluator'], evaluator_source_sha256=historical['evaluator_source_sha256'],
                humaneval_prepared=historical['config']['humaneval_prepared'],
                sources=historical['sources'], cross_benchmark_question_groups=historical['cross_benchmark_question_groups'],
                cohort_files={name: poc.digest(cohort_path / name) for name in COHORT_FILES})
    plan['plan_id'] = poc.object_hash(plan)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cohort').mkdir()
    for name in COHORT_FILES:
        shutil.copyfile(cohort_path / name, output / 'cohort' / name)
    publish(output / 'manifest.json', plan)
    return summary(plan)


def check(path, *, current=True):
    path = Path(path)
    plan = read_json(path / 'manifest.json')
    if plan.get('schema_version') == 2 and plan.get('study') == 'final_test_2286_v1':
        from .final import check as check_final
        return check_final(path, current=current)
    if (plan.get('schema_version') != 1 or plan.get('method') != 'dytopo' or plan.get('profile') != PROFILE or
            poc.object_hash({k: v for k, v in plan.items() if k != 'plan_id'}) != plan.get('plan_id')):
        raise ValueError('Invalid DyTopo plan identity.')
    if set(plan['cohort_files']) != set(COHORT_FILES):
        raise ValueError('Incomplete cohort binding.')
    for name, expected in plan['cohort_files'].items():
        if poc.digest(path / 'cohort' / name) != expected:
            raise ValueError('Frozen cohort file changed.')
    historical, items, refs = load_cohort(path / 'cohort')
    if historical['plan_id'] != PINNED_COHORT or historical['plan_id'] != plan['cohort_plan_id']:
        raise ValueError('Historical cohort identity changed.')
    if current:
        if plan['source_sha256'] != source_identity() or plan['versions'] != versions():
            raise ValueError('Executable source/dependencies changed; prepare a new plan, preserve historical evidence.')
        if plan['encoder'] != read_json(ROOT / 'configs/dytopo_encoder.json'):
            raise ValueError('Encoder identity changed.')
        if evaluator_source_hash() != plan['evaluator_source_sha256']:
            raise ValueError('Frozen evaluator source changed.')
        for filename, expected in plan['sources'].items():
            if poc.digest(Path(filename)) != expected:
                raise ValueError('Frozen benchmark source changed.')
    return plan, items, refs


def summary(plan):
    return {k: plan[k] for k in ('plan_id', 'profile', 'reproduction_status', 'selected_count',
                                'nominal_call_cap', 'smoke_call_cap', 'budget_usd')}
