"""Capture or collect a frozen paired experiment; new calls are explicit."""
import argparse
import json
from pathlib import Path
from src.paired_collection import load_collection, capture, collect, score_pairs, inspect


def backend_factory(config, max_calls=None):
    """Credential loading is deferred until the first pending generation."""
    def create():
        import os
        from dotenv import dotenv_values
        from src.arithmetic_data import ROOT
        if config.get('backend') == 'openai':
            from src.openai_client import OpenAILLM
            key = dotenv_values(ROOT / '.env').get('OPENAI_API_KEY')
            return OpenAILLM(api_key=key, model=config['model'], max_output_tokens=config['max_output_tokens'],
                             temperature=config['temperature'], timeout=config['timeout'], max_calls=max_calls)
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
    parser.add_argument('--max-calls', type=int, help='Required for OpenAI: hard per-process cap on API requests.')
    args = parser.parse_args()
    # Scoring re-labels sealed evidence; live source_sha256 may drift after code fixes.
    collection = load_collection(args.plan, current=args.command != 'score')
    config = dict(collection['prefix_plan']['config'])
    openai = config.get('backend') == 'openai'
    if args.command != 'score' and openai and (args.max_calls is None or args.max_calls < 1):
        parser.error('OpenAI runs require a positive --max-calls spend cap.')
    if args.max_calls is not None and not openai:
        parser.error('--max-calls applies only to OpenAI plans.')
    if args.operational_config:
        import yaml
        operational = yaml.safe_load(args.operational_config.read_text())
        allowed = {'timeout'} if openai else {'timeout', 'gemini_rate_limits'}
        if not isinstance(operational, dict) or set(operational) - allowed:
            parser.error('Operational overrides allow only ' + ' and '.join(sorted(allowed)) + '.')
        config.update(operational)
    def factory():
        # Constructed only for capture/collect; scoring never builds a provider factory.
        return backend_factory(config, args.max_calls) if openai else backend_factory(config)
    if args.command == 'capture':
        if args.restart_branch or args.inventory:
            parser.error('Capture accepts only source restart flags.')
        capture(args.output, collection, factory(), resume=args.resume, restart=args.restart_item)
    elif args.command == 'collect':
        if args.inventory is None or args.restart_item:
            parser.error('Collect requires --inventory and accepts only branch restart flags.')
        if args.inventory.name != 'inventory.json' or not args.inventory.is_file():
            parser.error('--inventory must identify the published inventory.json file.')
        collect(args.output, args.inventory.parent, collection, factory(), resume=args.resume, restart=args.restart_branch)
        score_pairs(args.output, expected_collection=collection)
    else:
        if args.resume or args.restart_item or args.restart_branch:
            parser.error('Scoring is offline and accepts no restart flags.')
        score_pairs(args.output, expected_collection=collection)
    print(json.dumps(inspect(args.output), indent=2))


if __name__ == '__main__':
    main()
