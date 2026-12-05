"""Local experiment planning for frozen benchmark cohorts; never invokes inference."""
import importlib.metadata
import json
import platform
from collections import Counter
from pathlib import Path

from .arithmetic_data import ROOT, SCHEMA_VERSION, NAMES, SPLITS, digest, object_hash, _write_json
from .roles import load_roles
from .topology import make_topology


def preparation_api(name: str):
    if name == 'humaneval':
        from . import humaneval_data
        return humaneval_data
    if name == 'mmlu':
        from . import mmlu_data
        return mmlu_data
    if name in NAMES:
        from . import arithmetic_data
        return arithmetic_data
    raise ValueError('Unsupported prepared benchmark.')


TOPOLOGIES = ('empty', 'ring', 'fully_connected', 'static_sparse', 'heuristic', 'mlp')


def code_digest() -> str:
    paths = sorted((ROOT / 'src').rglob('*.py')) + sorted((ROOT / 'experiments').glob('*.py')) + sorted(p for p in (ROOT / 'containers/humaneval').glob('*') if p.is_file())
    return object_hash({str(p.relative_to(ROOT)): digest(p) for p in paths})


def build_plan(prepared_data: Path, config: dict, *, limit: int | None = None,
               selection_seed: int = 42, topologies: tuple[str, ...] = ('empty', 'ring', 'fully_connected')) -> dict:
    """Freeze data/settings, but do not attest model access, quotas, or permission."""
    prepared_data = Path(prepared_data).resolve()
    config = dict(config)
    name, split = config.get('benchmark'), config.get('split')
    api = preparation_api(name)
    manifest = api.check_preparation(prepared_data)
    if split not in SPLITS:
        raise ValueError('Plans require train/validation/test; dev is reserved.')
    if name == 'mmlu':
        if config.get('option_labels', 'ABCD') != 'ABCD' or config.get('few_shot_demonstrations', False) is not False:
            raise ValueError('MMLU requires ABCD options and no few-shot demonstrations.')
        config.update(option_labels='ABCD', few_shot_demonstrations=False)
    if name == 'humaneval':
        from .code_support import CODE_FEATURE_SEMANTICS
        from .code_evaluator import settings, evaluator_source_hash
        if config.get('roles_config') or config.get('prompt_style', 'default') != 'default':
            raise ValueError('HumanEval requires shared instructions and continuation prompts.')
        config['evaluator'] = settings(config.get('evaluator', {}))
        config['feature_semantics'] = CODE_FEATURE_SEMANTICS
        config['evaluator_source_sha256'] = evaluator_source_hash()
    if config.get('difficulty_selection'):
        raise ValueError('Frozen benchmark preparation does not support difficulty filtering.')
    if config.get('backend') not in {'gemini', 'openai'} or not isinstance(config.get('model'), str) or not config['model'].strip():
        raise ValueError('Plan an explicit Gemini or OpenAI model; mock is an apple-only fixture.')
    if config['backend'] == 'openai':
        from .openai_client import MODEL as OPENAI_MODEL
        if config['model'] != OPENAI_MODEL:
            raise ValueError('OpenAI plans require the exact frozen GPT-4o-mini snapshot.')
        if type(config.get('temperature')) not in (int, float):
            raise ValueError('OpenAI plans require an explicit temperature.')
        if any(key.startswith('gemini_') for key in config):
            raise ValueError('OpenAI plans must not carry Gemini free-tier or thinking settings.')
    for key in ('agents', 'rounds', 'max_output_tokens'):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    if not topologies or len(set(topologies)) != len(topologies) or any(t not in TOPOLOGIES for t in topologies):
        raise ValueError('Provide distinct supported topologies.')
    for topology in topologies:
        make_topology('dynamic' if topology in {'heuristic', 'mlp'} else topology,
                      config['agents'], config.get('sparse_edges', ()), config.get('allow_self_loops', False))
    config['prepared_data'] = str(prepared_data)
    config.pop('output', None)
    config.pop('topology', None)
    config.pop('limit', None)
    config.pop('selection_seed', None)
    roles = None
    if config.get('roles_config'):
        path = Path(config['roles_config'])
        path = path if path.is_absolute() else ROOT / path
        config['roles_config'] = str(path.resolve())
        roles = {'sha256': digest(path), 'definitions': [r.__dict__ for r in load_roles(path, config['agents'])]}
    checkpoint = None
    if 'mlp' in topologies:
        if not config.get('mlp_checkpoint'):
            raise ValueError('MLP plans require a checkpoint.')
        path = Path(config['mlp_checkpoint'])
        path = path if path.is_absolute() else ROOT / path
        config['mlp_checkpoint'] = str(path.resolve())
        checkpoint = digest(path)
    items = api.prepared_items(prepared_data, name, split, limit, selection_seed, checked=True)
    public = [{'item_id': i.item_id, 'question': i.question, 'split': i.split, 'provenance': i.provenance} for i in items]
    per_topology = len(items) * (config['agents'] * config['rounds'] + (1 if name == 'humaneval' else 0))
    versions = {}
    packages = ('numpy', 'PyYAML', 'networkx', 'google-genai', 'torch', 'datasets', 'certifi')
    if config['backend'] == 'openai':
        packages += ('openai',)
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    plan = {'schema_version': SCHEMA_VERSION, 'status': 'prepared_no_inference',
            'config': config, 'prepared_data': str(prepared_data),
            'preparation_sha256': digest(prepared_data / 'manifest.json'),
            'partition_manifest_sha256': manifest['files']['splits.json'],
            'selection_seed': selection_seed, 'limit': limit, 'selected_count': len(items),
            'partition_count': manifest['counts'][name][split],
            'item_ids': [i.item_id for i in items], 'cohort_sha256': object_hash(public),
            'topologies': list(topologies), 'roles': roles, 'checkpoint_sha256': checkpoint,
            'requests_per_topology': {t: per_topology for t in topologies},
            'generation_requests': per_topology * len(topologies),
            'maximum_output_tokens': per_topology * len(topologies) * config['max_output_tokens'],
            'estimate_scope': 'One successful response per planned slot; excludes metadata and recovery. '
                              'Not an estimate for paired-intervention label collection.',
            'source_sha256': code_digest(), 'versions': versions, 'python': platform.python_version(),
            'provider_calls_made': 0, 'live_access_verified': False}
    if name == 'mmlu':
        plan['subject_counts'] = dict(sorted(Counter(i.provenance['subject'] for i in items if i.provenance['subject'] is not None).items()))
        plan['missing_subject_count'] = sum(i.provenance['subject'] is None for i in items)
        plan['option_labels'] = 'ABCD'
    if name == 'humaneval':
        plan.update(answer_format='code', feature_semantics=CODE_FEATURE_SEMANTICS,
                    synthesis_requests_per_topology=len(items), evaluation_jobs_per_topology=len(items),
                    evaluation_scope='Custom held-out HumanEval subset; not all 164 standard tasks.')
    return plan


def write_plan(output: Path, prepared_data: Path, config: dict, **kwargs) -> dict:
    output = Path(output)
    if output.exists():
        raise ValueError('Plan output already exists; use a fresh path.')
    plan = build_plan(prepared_data, config, **kwargs)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, plan)
    return plan


def check_plan(path: Path) -> tuple[dict, list]:
    path = Path(path)
    plan = json.loads(path.read_text(encoding='utf-8'))
    expected = build_plan(Path(plan['prepared_data']), plan['config'], limit=plan['limit'],
                          selection_seed=plan['selection_seed'], topologies=tuple(plan['topologies']))
    if plan != expected:
        raise ValueError('Plan differs from current data, source, roles, checkpoint, or settings; prepare a new plan.')
    api = preparation_api(plan['config']['benchmark'])
    items = api.prepared_items(Path(plan['prepared_data']), plan['config']['benchmark'], plan['config']['split'],
                           plan['limit'], plan['selection_seed'], checked=True)
    return plan, items
