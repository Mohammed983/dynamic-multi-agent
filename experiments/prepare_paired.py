"""Offline preparation of paired collection designs bound to prepared data."""
import argparse
import json
from pathlib import Path
from src.code_support import ANSWER_FEATURE_SEMANTICS, CODE_FEATURE_SEMANTICS
from src.experiment_plan import check_plan, build_plan
from src.paired_execution import read_json, publish
from src.paired_plan import build_design, digest, validate_design, reasoning_descriptor, collection_identity


SUPPORTED_SEMANTICS = {ANSWER_FEATURE_SEMANTICS, CODE_FEATURE_SEMANTICS}


def semantics():
    from src.features import FEATURE_NAMES, FEATURE_VERSION
    from src.snapshots import SCHEMA_VERSION, SEMANTICS_VERSION
    return dict(snapshot_schema=SCHEMA_VERSION, snapshot_semantics=SEMANTICS_VERSION,
                feature_names=list(FEATURE_NAMES), feature_version=FEATURE_VERSION,
                intervention='single_next_round_edge_addition_v1', evaluation='benchmark_parser_vote_exact_match_v1')


def feature_semantics_for(prefix_plan: dict) -> str:
    """HumanEval/code plans use python_ast_v1; all other paired collections stay answer_agreement_v1."""
    config = prefix_plan['config']
    if config.get('benchmark') == 'humaneval' or prefix_plan.get('answer_format') == 'code':
        if prefix_plan.get('feature_semantics', CODE_FEATURE_SEMANTICS) != CODE_FEATURE_SEMANTICS:
            raise ValueError('HumanEval paired designs require python_ast_v1 feature semantics.')
        return CODE_FEATURE_SEMANTICS
    return ANSWER_FEATURE_SEMANTICS


def seal(binding):
    binding['semantics'] = semantics()
    design = binding['design']
    binding['generation_requests'] = design['prefix_requests'] + design['branch_requests']
    # Code prefixes and branches each add one synthesis call per question / side.
    # Pair count = candidates × 2 contexts × replicates × questions; each pair has two sides.
    if binding['feature_semantics'] == CODE_FEATURE_SEMANTICS:
        agents = design['agents']
        questions = len(design['item_ids'])
        pair_count = design['candidates'] * 2 * design['replicates'] * questions
        binding['generation_requests'] = (questions + pair_count * 2) * (agents + 1)
    binding['maximum_output_tokens'] = binding['generation_requests'] * binding['prefix_plan']['config']['max_output_tokens']
    return validate_binding({**binding, 'collection_id': collection_identity(binding)})


def prepare(prefix_plan, *, candidates=4, replicates=3, seed=42):
    plan, items = check_plan(prefix_plan)
    config = plan['config']
    if plan['topologies'] != ['empty'] or config['rounds'] != 1:
        raise ValueError('Prefix plan must use only empty topology and one round.')
    design = build_design(benchmark=config['benchmark'], split=config['split'],
                          item_ids=[i.item_id for i in items], agents=config['agents'],
                          candidates=candidates, replicates=replicates, seed=seed)
    binding = {'schema_version': 1, 'design': design, 'prefix_plan': plan,
               'prefix_plan_sha256': digest(plan),
               'feature_semantics': feature_semantics_for(plan),
               'backend_reasoning': reasoning_descriptor(config)}
    return seal(binding)


def validate_binding(value):
    required = {'schema_version', 'design', 'prefix_plan', 'prefix_plan_sha256', 'feature_semantics',
                'backend_reasoning', 'collection_id', 'semantics', 'generation_requests', 'maximum_output_tokens'}
    if set(value) != required or value['schema_version'] != 1:
        raise ValueError('Unsupported collection schema.')
    if value['feature_semantics'] not in SUPPORTED_SEMANTICS:
        raise ValueError('Unsupported feature semantics.')
    validate_design(value['design'])
    if value['semantics'] != semantics():
        raise ValueError('Collection semantics or workload differs.')
    unsigned = {k: v for k, v in value.items() if k != 'collection_id'}
    prefix = value['prefix_plan']
    if prefix['config'].get('horizon', 1) != 1 or prefix['config'].get('capture_round', 1) != 1:
        raise ValueError('Collection v1 requires round-1 sources and a one-round horizon.')
    if prefix['config'].get('max_retries', 0) != 0:
        raise ValueError('Automatic retries are unsupported for paired collection.')
    if value['collection_id'] != collection_identity(unsigned) or value['prefix_plan_sha256'] != digest(prefix):
        raise ValueError('Invalid collection binding.')
    if value['backend_reasoning'] != reasoning_descriptor(prefix['config']):
        raise ValueError('Frozen backend reasoning contract differs.')
    expected_design = build_design(benchmark=prefix['config']['benchmark'], split=prefix['config']['split'],
        item_ids=prefix['item_ids'], agents=prefix['config']['agents'], candidates=value['design']['candidates'],
        replicates=value['design']['replicates'], seed=value['design']['seed'])
    if expected_design != value['design'] or prefix['topologies'] != ['empty'] or prefix['config']['rounds'] != 1 or prefix['config'].get('allow_self_loops', False):
        raise ValueError('Collection and prefix plan differ.')
    expected_semantics = feature_semantics_for(prefix)
    if value['feature_semantics'] != expected_semantics:
        raise ValueError('Feature semantics do not match the prefix plan answer format.')
    # Recompute expected generation_requests the same way seal() does.
    design = value['design']
    expected_requests = design['prefix_requests'] + design['branch_requests']
    if value['feature_semantics'] == CODE_FEATURE_SEMANTICS:
        agents = design['agents']
        questions = len(design['item_ids'])
        pair_count = design['candidates'] * 2 * design['replicates'] * questions
        expected_requests = (questions + pair_count * 2) * (agents + 1)
    if value['generation_requests'] != expected_requests:
        raise ValueError('Collection semantics or workload differs.')
    if value['maximum_output_tokens'] != value['generation_requests'] * prefix['config']['max_output_tokens']:
        raise ValueError('Collection semantics or workload differs.')
    return value


def validate_current(value):
    value = validate_binding(value)
    prefix = value['prefix_plan']
    expected = build_plan(Path(prefix['prepared_data']), prefix['config'], limit=prefix['limit'],
                          selection_seed=prefix['selection_seed'], topologies=tuple(prefix['topologies']))
    if expected != prefix:
        raise ValueError('Prepared source, settings or executable changed; prepare a new design.')
    return value


def check(path):
    return validate_current(read_json(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan')
    inputs = plan.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--prefix-plan', type=Path)
    inputs.add_argument('--config', type=Path)
    plan.add_argument('--output', required=True, type=Path)
    plan.add_argument('--candidates', type=int, default=4)
    plan.add_argument('--replicates', type=int, default=3)
    plan.add_argument('--seed', type=int, default=42)
    inspect = commands.add_parser('check')
    inspect.add_argument('design', type=Path)
    args = parser.parse_args()
    if args.command == 'plan':
        if args.config:
            import yaml
            config = yaml.safe_load(args.config.read_text())
            config['rounds'] = 1
            prefix = build_plan(Path(config['prepared_data']), config, limit=config.get('limit'),
                                selection_seed=config.get('selection_seed', args.seed), topologies=('empty',))
            design = build_design(benchmark=config['benchmark'], split=config['split'], item_ids=prefix['item_ids'],
                agents=config['agents'], candidates=args.candidates, replicates=args.replicates, seed=args.seed)
            binding = dict(schema_version=1, design=design, prefix_plan=prefix,
                           prefix_plan_sha256=digest(prefix),
                           feature_semantics=feature_semantics_for(prefix),
                           backend_reasoning=reasoning_descriptor(config))
            value = seal(binding)
        else:
            value = prepare(args.prefix_plan, candidates=args.candidates, replicates=args.replicates, seed=args.seed)
        publish(args.output, value)
    else:
        value = check(args.design)
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
