"""Run a small explicit experiment and append reproducible JSONL records."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import uuid
import numpy as np
import yaml
from dotenv import dotenv_values, load_dotenv
from src.benchmarks import BenchmarkItem, GSM8K, AQUARAT, make_benchmark
from src.controllers.heuristic import HeuristicController
from src.evaluation import exact_match
from src.llm_client import DEMO_QUESTION, MockLLM
from src.runner import run_question
from src.roles import load_roles

ROOT = Path(__file__).resolve().parents[1]


def main(default_topology: str | None = None) -> None:
    with ExitStack() as stack:
        _main(stack, default_topology)


def _main(stack, default_topology=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--backend', choices=['mock', 'gemini'])
    parser.add_argument('--model')
    parser.add_argument('--topology', choices=['fully_connected', 'ring', 'empty', 'static_sparse', 'heuristic', 'mlp'])
    parser.add_argument('--benchmark', choices=['demo', 'gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval'])
    parser.add_argument('--prepared-data', type=Path)
    parser.add_argument('--prepared-plan', type=Path)
    parser.add_argument('--roles-config', type=Path)
    parser.add_argument('--split', choices=['train', 'validation', 'test'])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--limit', type=int)
    selection.add_argument('--all', action='store_true')
    parser.add_argument('--selection-seed', type=int)
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--agents', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--resume', action='store_true', help='Resume a journaled prepared execution.')
    parser.add_argument('--restart-item', action='append', default=[], help='Explicitly restart an incomplete question; repeat per ID.')
    args = parser.parse_args()
    if (args.resume or args.restart_item) and not args.prepared_plan:
        parser.error('Recovery requires --prepared-plan.')
    plan, planned_items, plan_sha256 = None, None, None
    if args.prepared_plan:
        from src.experiment_plan import check_plan
        if args.limit is not None or args.all or args.split is not None or args.selection_seed is not None:
            parser.error('Prepared plans freeze split, limit, and selection seed.')
        plan, planned_items = check_plan(args.prepared_plan)
        plan_sha256 = hashlib.sha256(args.prepared_plan.read_bytes()).hexdigest()
        config = dict(plan['config'])
        if args.config:
            supplied = yaml.safe_load(args.config.read_text(encoding='utf-8'))
            for key, value in supplied.items():
                if key in {'output', 'topology', 'limit', 'selection_seed'}:
                    continue
                if key in {'roles_config', 'prepared_data', 'mlp_checkpoint'} and value:
                    path = Path(value)
                    value = str((path if path.is_absolute() else ROOT / path).resolve())
                if config.get(key) != value:
                    parser.error(f'Configuration conflicts with prepared plan: {key}.')
        if args.topology not in plan['topologies']:
            parser.error('Select an explicit --topology listed in the prepared plan.')
        if args.output is None:
            parser.error('Prepared runs require a fresh --output path.')
        for key in ('backend', 'model', 'benchmark', 'rounds', 'agents'):
            if getattr(args, key) is not None and getattr(args, key) != config.get(key):
                parser.error(f'Override conflicts with prepared plan: {key}.')
        for argument, key in ((args.roles_config, 'roles_config'), (args.prepared_data, 'prepared_data'),
                              (args.checkpoint, 'mlp_checkpoint')):
            if argument is not None and str(argument.resolve()) != config.get(key):
                parser.error(f'Override conflicts with prepared plan: {key}.')
        if args.output.exists() and not args.resume:
            parser.error('Prepared run output already exists; refuse append/replay.')
        config['topology'] = args.topology
        config['limit'] = plan['selected_count']
        config['selection_seed'] = plan['selection_seed']
    else:
        config_path = args.config or ROOT / 'configs/baseline.yaml'
        config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        if default_topology is not None and args.config is None:
            config['topology'] = default_topology
    configured_benchmark = config.get('benchmark')
    for key in ('backend', 'model', 'topology', 'benchmark', 'split', 'limit', 'rounds', 'agents'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.prepared_data:
        config['prepared_data'] = str(args.prepared_data.resolve())
    elif config.get('prepared_data'):
        path = Path(config['prepared_data'])
        config['prepared_data'] = str((path if path.is_absolute() else ROOT / path).resolve())
    if args.selection_seed is not None:
        config['selection_seed'] = args.selection_seed
    if config['backend'] not in {'mock', 'gemini'}:
        parser.error('Unknown backend; choose mock or gemini.')
    if args.all and config['benchmark'] not in {'multi_arith', 'svamp', 'mmlu', 'humaneval'}:
        parser.error('--all supports prepared multi_arith, svamp, mmlu, and humaneval partitions.')
    if config['backend'] == 'mock' and config['benchmark'] != 'demo':
        parser.error('Mock backend is only a routing fixture for --benchmark demo.')
    benchmark = make_benchmark(config)
    if config['benchmark'] == 'mmlu':
        if config.get('option_labels', 'ABCD') != 'ABCD' or config.get('few_shot_demonstrations', False) is not False:
            parser.error('MMLU requires ABCD options and no few-shot demonstrations.')
        config.update(option_labels='ABCD', few_shot_demonstrations=False)
        if plan is None and args.limit is None and (args.config is None or configured_benchmark != 'mmlu'):
            config['limit'] = None  # Never inherit the apple/arithmetic default of 40.
    if config['benchmark'] == 'humaneval':
        if config.get('roles_config') or args.roles_config or config.get('prompt_style', 'default') != 'default':
            parser.error('HumanEval uses the same coding instruction and continuation format for every agent.')
        if plan is None and args.limit is None and (args.config is None or configured_benchmark != 'humaneval'):
            config['limit'] = None
    select_all = args.all or (config['benchmark'] in {'mmlu', 'humaneval'} and config.get('limit') is None)
    if planned_items is not None:
        items = planned_items
    elif config['benchmark'] == 'demo':
        items = [BenchmarkItem('demo:apples', DEMO_QUESTION, '#### 6', 'demo')]
    elif select_all:
        items = benchmark.load_all(config['split'], config.get('selection_seed', config['seed']))
    else:
        items = benchmark.load(config['split'], config['limit'], config.get('selection_seed', config['seed']))
    config['selected_count'] = len(items)
    config['selection_mode'] = 'all' if select_all or (plan is not None and plan['limit'] is None) else 'limit'
    output = args.output or ROOT / config['output']
    config['output'] = str(output)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    roles_path = args.roles_config or config.get('roles_config')
    roles = None
    if roles_path:
        roles_path = Path(roles_path)
        if not roles_path.is_absolute():
            roles_path = ROOT / roles_path
        roles = load_roles(roles_path, config['agents'])
        config['roles_config'] = str(roles_path)
        config['roles_sha256'] = hashlib.sha256(roles_path.read_bytes()).hexdigest()
    controller = None
    topology = config['topology']
    if topology == 'heuristic':
        controller = HeuristicController(config['heuristic_threshold'], config['top_k'],
                                         config.get('heuristic_disagreement_weight', .6),
                                         config.get('heuristic_consensus_weight', .2),
                                         config.get('heuristic_novelty_weight', .2))
    elif topology == 'mlp':
        from src.controllers.mlp import MLPController
        checkpoint = args.checkpoint or config.get('mlp_checkpoint')
        if not checkpoint:
            parser.error('MLP requires --checkpoint with a trained, validated model.')
        controller = MLPController.load(checkpoint, threshold=config.get('mlp_threshold', .5),
                                        top_k=config['top_k'])
        if not controller.provenance.get('validated'):
            parser.error('MLP checkpoint has no training/validation provenance; no inference was run.')
        config['mlp_checkpoint'] = str(checkpoint)
        config['mlp_checkpoint_sha256'] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    execution = None
    if plan is not None:
        from src.execution import Execution
        execution = Execution(output, config, items, plan_sha256, benchmark.answer_format,
                              resume=args.resume, restart_items=args.restart_item)
        stack.enter_context(execution)
        items = [item for item in items if item.item_id not in execution.completed]
        if not items:
            print('Execution already complete; no provider initialized.')
            return
    elif benchmark.answer_format == 'code':
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.with_suffix('.calls.jsonl').exists():
            parser.error('Code call journal already exists; use a fresh output prefix.')
        with output.open('x', encoding='utf-8'):
            pass
    load_dotenv(ROOT / '.env')
    if config['backend'] == 'gemini':
        local = dotenv_values(ROOT / '.env')
        if local.get('GEMINI_API_KEY') is not None:
            os.environ['GEMINI_API_KEY'] = local['GEMINI_API_KEY']
        config['model'] = config.get('model') or local.get('GEMINI_MODEL') or os.getenv('GEMINI_MODEL') or 'gemini-2.5-flash'
    else:
        config['model'] = config.get('model') or None
    if config['backend'] == 'gemini':
        from src.gemini_client import GeminiLLM
        backend = GeminiLLM(config['model'], config['max_output_tokens'], config['temperature'],
                            config['timeout'], config.get('gemini_thinking_budget', 0),
                            config.get('gemini_free_tier_confirmed', False), config.get('gemini_rate_limits'),
                            thinking_level=config.get('gemini_thinking_level'))
        try:
            backend.validate_free_access()  # No inference when account settings are unconfirmed.
        except Exception:
            backend.close()
            raise
    elif config['backend'] == 'mock':
        backend = MockLLM()
    if hasattr(backend, 'close'):
        stack.callback(backend.close)
    if execution is not None or benchmark.answer_format == 'code':
        from src.code_journal import JournalBackend
        backend = JournalBackend(backend, output.with_suffix('.calls.jsonl'), config['agents'], config['rounds'],
                                 execution_id=execution.manifest['execution_id'] if execution else None,
                                 resume=args.resume)
    output.parent.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ('google-genai', 'networkx', 'torch', 'datasets', 'numpy', 'pandas', 'scikit-learn'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    for item in items:
        attempt_id = execution.start(item.item_id) if execution else None
        if execution is not None or benchmark.answer_format == 'code':
            backend.start_question(item.item_id, topology, attempt_id)
        usage_start = len(backend.usage_records) if config['backend'] == 'gemini' else 0
        try:
            result = run_question(item.question, backend, config['agents'], config['rounds'],
                                  'dynamic' if controller is not None else topology, tuple(config['sparse_edges']),
                                  controller, config['allow_self_loops'], roles=roles,
                                  answer_format=benchmark.answer_format,
                                  option_labels=getattr(benchmark, 'option_labels', 'ABCDE'),
                                  prompt_style=config.get('prompt_style', 'default'))
        except BaseException as exc:
            if execution:
                execution.event('question_failed', item_id=item.item_id, attempt_id=attempt_id,
                                error_type=type(exc).__name__)
            raise
        if config['backend'] == 'gemini':
            result['provider_usage'] = [{**usage, 'round': i // config['agents'] + 1,
                                         'agent_id': i % config['agents']}
                                       if i < config['agents'] * config['rounds'] else {**usage, 'stage': 'synthesis', 'agent_id': None}
                                        for i, usage in enumerate(backend.usage_records[usage_start:])]
        result.update({'run_id': str(uuid.uuid4()), 'timestamp': datetime.now(timezone.utc).isoformat(),
                       'config': config, 'python': platform.python_version(), 'versions': versions,
                       'benchmark': config['benchmark'], 'split': item.split, 'item_id': item.item_id,
                       'seed': config['seed'], 'ground_truth': item.reference,
                       'correct': None if benchmark.answer_format == 'code' else benchmark.evaluate(result['prediction'], item.reference),
                       'dataset_provenance': item.provenance})
        if benchmark.answer_format == 'code':
            result.pop('ground_truth')
            result['evaluation_status'] = 'pending_isolated_evaluation'
        if config['benchmark'] == 'mmlu':
            result['subject'] = item.provenance['subject']
        if plan is not None:
            result.update({'plan_sha256': plan_sha256,
                           'preparation_sha256': plan['preparation_sha256'],
                           'partition_manifest_sha256': plan['partition_manifest_sha256'],
                           'cohort_sha256': plan['cohort_sha256']})
        if execution:
            result.update(execution_id=execution.manifest['execution_id'], attempt_id=attempt_id)
            execution.commit(result)
        else:
            from src.pilot import append_jsonl
            append_jsonl(output, result)
        print(json.dumps(result, indent=2))
    print(f'Saved {len(items)} evaluation records to {output}')


if __name__ == '__main__':
    main()
