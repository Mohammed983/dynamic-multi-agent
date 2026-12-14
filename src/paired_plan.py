"""Canonical offline paired intervention designs."""
import hashlib
import json
import random


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def build_design(*, benchmark, split, item_ids, agents=4, candidates=4, replicates=3, seed=42):
    if benchmark not in {'multi_arith', 'svamp', 'mmlu', 'humaneval'} or split not in {'train', 'validation'}:
        raise ValueError('Unsupported collection benchmark/split.')
    if type(seed) is not int or type(agents) is not int or agents != 4 or type(candidates) is not int or not 1 <= candidates <= 12 or type(replicates) is not int or replicates < 1:
        raise ValueError('Invalid v1 collection dimensions.')
    if not item_ids or len(set(item_ids)) != len(item_ids) or any(not isinstance(x, str) or not x for x in item_ids):
        raise ValueError('Distinct nonempty item IDs required.')
    rng = random.Random(seed)
    ring = {(i, (i + 1) % agents) for i in range(agents)}
    pairs = []
    for item in item_ids:
        for edge in rng.sample([(i, j) for i in range(agents) for j in range(agents) if i != j], candidates):
            contexts = {(), tuple(sorted(ring - {edge}))}
            for context in sorted(contexts):
                for replicate in range(replicates):
                    pairs.append(dict(item_id=item, edge=list(edge), context=[list(e) for e in context], replicate=replicate))
    order = [i % 2 == 0 for i in range(len(pairs))]
    random.Random(seed + 1).shuffle(order)
    for pair, first in zip(pairs, order):
        pair['sides'] = ['with', 'without'] if first else ['without', 'with']
    value = dict(schema_version=1, benchmark=benchmark, split=split, item_ids=list(item_ids), agents=agents,
                 horizon=1, capture_round=1, seed=seed, branch_order_seed=seed + 1, candidates=candidates, replicates=replicates, pairs=pairs,
                 prefix_requests=len(item_ids)*agents, branch_requests=len(pairs)*2*agents)
    return {**value, 'design_id': digest(value)}


def validate_design(design):
    expected = build_design(**{k: design[k] for k in ('benchmark', 'split', 'item_ids', 'agents', 'candidates', 'replicates', 'seed')})
    if design != expected:
        raise ValueError('Collection design differs from canonical tasks.')
    return design


def reasoning_descriptor(config):
    """Resolve the provider generation contract offline, without a client."""
    if config.get('backend') == 'openai':
        from .openai_client import reasoning_descriptor as openai_descriptor
        return openai_descriptor(config['model'], config['max_output_tokens'], config.get('temperature'))
    from google.genai import types
    model = config['model']
    name = model.removeprefix('models/')
    budget, level = config.get('gemini_thinking_budget', 0), config.get('gemini_thinking_level')
    if name.startswith('gemini-3'):
        if budget not in (None, 0):
            raise ValueError('Gemini 3 requires thinking_level.')
        level = level or ('minimal' if name == 'gemini-3.5-flash-lite' else None)
        thinking = types.ThinkingConfig(thinking_level=level.upper()) if level else None
    else:
        if level is not None:
            raise ValueError('Gemini 2.5 requires numeric thinking budget.')
        thinking = types.ThinkingConfig(thinking_budget=budget) if budget is not None else None
    generation = types.GenerateContentConfig(max_output_tokens=config['max_output_tokens'],
        temperature=config.get('temperature'), candidate_count=1, response_modalities=['TEXT'],
        thinking_config=thinking, automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)).model_dump(mode='json', exclude_none=True)
    for field in ('temperature', 'thinking_config'):
        generation.setdefault(field, 'provider_default')
    return dict(provider='gemini', model=model, simulated=False, generation=generation)


def collection_identity(binding):
    """Exclude physical locators and raw locator-bearing plan hashes from IDs."""
    import copy
    logical = copy.deepcopy(binding)
    logical.pop('collection_id', None)
    logical.pop('prefix_plan_sha256', None)
    prefix = logical['prefix_plan']
    prefix.pop('prepared_data', None)
    for key in ('prepared_data', 'roles_config', 'mlp_checkpoint', 'output'):
        prefix['config'].pop(key, None)
    return digest(logical)
