"""Capture or collect a frozen paired experiment; new calls are explicit."""
import argparse
import json
from pathlib import Path
from src.paired_collection import load_collection, capture, collect, score_pairs, inspect


def backend_factory(config):
    """Credential loading is deferred until the first pending generation."""
    def create():
        import os
        from dotenv import dotenv_values
        from src.arithmetic_data import ROOT
        from src.gemini_client import GeminiLLM
        key = dotenv_values(ROOT / '.env').get('GEMINI_API_KEY')
        if key is not None:
            os.environ['GEMINI_API_KEY'] = key
        backend = GeminiLLM(config['model'], config['max_output_tokens'], config.get('temperature'),
            config['timeout'], config.get('gemini_thinking_budget', 0), config.get('gemini_free_tier_confirmed', False),
            config.get('gemini_rate_limits'), thinking_level=config.get('gemini_thinking_level'))
        try:
            backend.validate_free_access()
        except BaseException:
            backend.close()
            raise
        return backend
    return create


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['capture', 'collect', 'score'])
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, help='Published source inventory.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--operational-config', type=Path, help='YAML with timeout and/or gemini_rate_limits only.')
    parser.add_argument('--restart-item', action='append', default=[])
    parser.add_argument('--restart-branch', action='append', default=[])
    args = parser.parse_args()
    collection = load_collection(args.plan)
    config = dict(collection['prefix_plan']['config'])
    if args.operational_config:
        import yaml
        operational = yaml.safe_load(args.operational_config.read_text())
        if not isinstance(operational, dict) or set(operational) - {'timeout', 'gemini_rate_limits'}:
            parser.error('Operational overrides allow only timeout and gemini_rate_limits.')
        config.update(operational)
    if args.command == 'capture':
        if args.restart_branch or args.inventory:
            parser.error('Capture accepts only source restart flags.')
        capture(args.output, collection, backend_factory(config), resume=args.resume, restart=args.restart_item)
    elif args.command == 'collect':
        if args.inventory is None or args.restart_item:
            parser.error('Collect requires --inventory and accepts only branch restart flags.')
        if args.inventory.name != 'inventory.json' or not args.inventory.is_file():
            parser.error('--inventory must identify the published inventory.json file.')
        collect(args.output, args.inventory.parent, collection, backend_factory(config), resume=args.resume, restart=args.restart_branch)
        score_pairs(args.output, expected_collection=collection)
    else:
        if args.resume or args.restart_item or args.restart_branch:
            parser.error('Scoring is offline and accepts no restart flags.')
        score_pairs(args.output, expected_collection=collection)
    print(json.dumps(inspect(args.output), indent=2))


if __name__ == '__main__':
    main()
