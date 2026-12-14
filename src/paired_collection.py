"""Source capture, evidence-backed evaluation, and deterministic training bundles.

Only backend factories perform access/credential work. All inspectors are offline.
"""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid
from .agents import Agent, Response
from .benchmarks import make_benchmark
from .code_journal import CodeJournalBackend
from .communication import route_messages
from .evaluation import extract_for_format, vote_for_format
from .execution import Execution, inspect_execution, paths
from .features import FeatureExtractor, FEATURE_NAMES, FEATURE_VERSION
from .paired_plan import digest
from .paired_execution import publish, read_json, read_rows, writer, bind, tasks, execute, reconcile, ensure_journal, sync_directory
from .roles import ReasoningRole
from .runner import run_question
from .snapshots import load_snapshot, save_snapshot
from .topology import make_topology
from .training import EdgeTrainingExample, _validate_example


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_collection(path, *, current=True):
    from experiments.prepare_paired import check, validate_binding
    value = read_json(path)
    validate_binding(value)
    if current:
        return check(path)
    return value


def items_for(collection):
    from .experiment_plan import preparation_api
    p = collection['prefix_plan']
    return preparation_api(p['config']['benchmark']).prepared_items(Path(p['prepared_data']),
        p['config']['benchmark'], p['config']['split'], p['limit'], p['selection_seed'])


def verify_auxiliary(root, collection, results=None):
    seen = set()
    for session in read_rows(Path(root) / 'sessions.jsonl'):
        if set(session) != {'session_id', 'timestamp', 'backend'} or session['session_id'] in seen or session['backend']['reasoning'] != collection['backend_reasoning']:
            raise ValueError('Invalid session evidence.')
        seen.add(session['session_id'])
    for event in read_rows(Path(root) / 'evaluation_errors.jsonl'):
        if results is None or event.get('task_id') not in results or event.get('result_digest') != digest(results[event['task_id']]):
            raise ValueError('Foreign evaluation error evidence.')


def source_path(root, item, attempt):
    return Path(root) / 'snapshots' / (digest([item, attempt]) + '.json')


def _expected_answer_format(collection):
    c = collection['prefix_plan']['config']
    if c['benchmark'] == 'humaneval' or collection.get('feature_semantics') == 'python_ast_v1':
        return 'code'
    if c['benchmark'] == 'mmlu':
        return 'option'
    return 'numeric'


def verify_snapshot(snapshot, item, collection):
    state = snapshot.to_dict()['state']
    c = collection['prefix_plan']['config']
    roles = collection['prefix_plan']['roles']
    expected_roles = roles['definitions'] if roles else [None] * c['agents']
    expected_format = _expected_answer_format(collection)
    expected_labels = 'ABCD' if c['benchmark'] == 'mmlu' else 'ABCDE'
    if (state['question'] != item.question or item.split != collection['design']['split']
        or state['completed_round'] != 1 or len(state['agents']) != c['agents']
        or state['backend'] != collection['backend_reasoning']
        or state['topology'] != 'empty' or state['configured_edges'] or state['controller'] is not None
        or state['allow_self_loops'] or [a['role'] for a in state['agents']] != expected_roles
        or state['prompt_style'] != c.get('prompt_style', 'default')
        or state['answer_format'] != expected_format
        or state['option_labels'] != expected_labels):
        raise ValueError('Snapshot differs from collection source contract.')
    return state


def check_trace(state, result, calls, *, edges, prefix=False):
    """Rebuild exact prompts and parsed/voted answers against durable call text."""
    round_number = 1 if prefix else 2
    if result['rounds'] != round_number or result['question'] != state['question'] or result['agents'] != len(state['agents']):
        raise ValueError('Result reasoning identity differs.')
    code = state['answer_format'] == 'code'
    if not prefix:
        prior = result['trace'][:-1]
        if code:
            from copy import deepcopy
            prior = deepcopy(prior)
            for row in prior:
                for response in row['responses']:
                    response.pop('code_result', None)
                feats = row.get('candidate_features')
                if isinstance(feats, dict):
                    feats.pop('feature_semantics', None)
        if prior != state['trace']:
            raise ValueError('Branch mutated source trace.')
    record = result['trace'][-1]
    if record['edges'] != edges or record['round'] != round_number:
        raise ValueError('Trace graph differs from intervention.')
    previous = {a['agent_id']: Response(**a['history'][-1]) for a in state['agents']}
    inboxes = {i: () for i in previous} if prefix else route_messages(make_topology('static_sparse', len(previous), edges), previous)
    answers = []
    for i, agent in enumerate(state['agents']):
        a = Agent(i, None, role=ReasoningRole(**agent['role']) if agent['role'] else None,
                  answer_format=state['answer_format'], prompt_style=state['prompt_style'], option_labels=state['option_labels'])
        if not prefix:
            a.history = [Response(**r) for r in agent['history']]
        call = calls[i]
        if call['call_index'] != i or call['agent_id'] != i or call['round'] != round_number or call['stage'] != 'reasoning':
            raise ValueError('Call round/agent mapping differs.')
        completion = call['completion']
        response = dict(record['responses'][i])
        response.pop('code_result', None)  # runner annotates this after snapshot capture
        if code:
            from .code_support import parse_continuation
            answer = parse_continuation(state['question'], completion['text']).structural_key
        else:
            answer = extract_for_format(completion['text'], state['answer_format'], prompt_style=state['prompt_style'], option_labels=state['option_labels'])
        if (call['prompt'] != a.build_prompt(state['question'], inboxes[i])
            or response != dict(agent_id=i, round=round_number, text=completion['text'], answer=answer,
                input_tokens=completion['input_tokens'], output_tokens=completion['output_tokens'], latency=completion['latency'])
            or record['messages'][str(i)] != [asdict(m) for m in inboxes[i]]):
            raise ValueError('Prompt/response does not match request evidence.')
        answers.append(answer)
    if code:
        from .code_support import parse_continuation, synthesis_prompt
        synth = calls.get(len(state['agents']))
        if synth is None or synth.get('stage') != 'synthesis' or synth.get('call_index') != len(state['agents']):
            raise ValueError('Code result lacks a matching synthesis call.')
        def _as_response(row):
            payload = {k: row[k] for k in ('agent_id', 'round', 'text', 'answer',
                                           'input_tokens', 'output_tokens', 'latency')}
            return Response(**payload)

        expected_prompt = synthesis_prompt(state['question'],
                                           tuple(_as_response(r) for r in record['responses']))
        if synth['prompt'] != expected_prompt:
            raise ValueError('Synthesis prompt does not match request evidence.')
        parsed = parse_continuation(state['question'], synth['completion']['text'])
        prediction = parsed.continuation
        if result['prediction'] != prediction or result['final_answers'] != answers:
            raise ValueError('Stored prediction differs from bound synthesizer.')
        if result.get('synthesis', {}).get('text') != synth['completion']['text']:
            raise ValueError('Stored synthesis text differs from call evidence.')
        # Token totals include synthesis for code.
        totals = {k: sum(r[k] for row in result['trace'] for r in row['responses']) for k in ('input_tokens', 'output_tokens')}
        totals['input_tokens'] += synth['completion']['input_tokens']
        totals['output_tokens'] += synth['completion']['output_tokens']
        totals['total_tokens'] = totals['input_tokens'] + totals['output_tokens']
    else:
        prediction = vote_for_format(answers, state['answer_format'], option_labels=state['option_labels'])
        if result['prediction'] != prediction or result['final_answers'] != answers:
            raise ValueError('Stored prediction differs from bound parser/voter.')
        totals = {k: sum(r[k] for row in result['trace'] for r in row['responses']) for k in ('input_tokens', 'output_tokens')}
        totals['total_tokens'] = totals['input_tokens'] + totals['output_tokens']
    if any(result[k] != v for k, v in totals.items()):
        raise ValueError('Result token totals differ from physical response evidence.')
    if not prefix:
        inherited = {k: sum(r[k] for a in state['agents'] for r in a['history']) for k in ('input_tokens', 'output_tokens')}
        inherited['total_tokens'] = inherited['input_tokens'] + inherited['output_tokens']
        if result['inherited_usage'] != inherited or result['combined_usage'] != totals or result['continuation_usage'] != {k: totals[k] - inherited[k] for k in totals}:
            raise ValueError('Inherited/new usage differs.')
    return prediction


def budgeted_backend(factory, prior_calls):
    backend = factory()
    # This is a conservative local collection allowance, never an account quota.
    if hasattr(backend, '_issued') and hasattr(backend, 'rate_limits'):
        backend._issued += prior_calls
        if backend._issued >= backend.rate_limits['rpd']:
            backend.close()
            raise ValueError('Collection local request allowance exhausted, including earlier attempts.')
    return backend


def capture(root, collection, backend_factory, *, resume=False, restart=()):
    from experiments.prepare_paired import validate_current
    validate_current(collection)
    root = Path(root)
    items = items_for(collection)
    config = {**collection['prefix_plan']['config'], 'topology': 'empty'}
    benchmark = make_benchmark(config)
    with writer(root):
        bind(root, 'collection.json', collection, resume)
        if (root / 'inventory.json').exists():
            if restart:
                raise ValueError('Published source inventory is pinned.')
            verify_inventory(root, collection)
            return
        with Execution(root / 'prefix.jsonl', config, items, collection['prefix_plan_sha256'],
                       benchmark.answer_format, resume=resume, restart_items=restart) as execution:
            ensure_journal(paths(root / 'prefix.jsonl')['calls'])
            ensure_journal(root / 'sessions.jsonl')
            pending = [i for i in items if i.item_id not in execution.completed]
            if pending:
                prior_calls = inspect_execution(root / 'prefix.jsonl')['attempted_calls']
                backend = budgeted_backend(backend_factory, prior_calls)
                try:
                    # An injected fixture is explicitly distinguished by its descriptor.
                    from .snapshots import backend_descriptor
                    if backend_descriptor(backend)['reasoning'] != collection['backend_reasoning']:
                        raise ValueError('Prefix backend model differs from frozen model.')
                    from .pilot import append_jsonl
                    from .execution import now
                    append_jsonl(root / 'sessions.jsonl', dict(timestamp=now(), session_id=str(uuid.uuid4()), backend=backend_descriptor(backend)))
                    journal = CodeJournalBackend(backend, paths(root / 'prefix.jsonl')['calls'], config['agents'], 1,
                        execution_id=execution.manifest['execution_id'], resume=True)
                    roles = collection['prefix_plan']['roles']
                    roles = tuple(ReasoningRole(**r) for r in roles['definitions']) if roles else None
                    for item in pending:
                        attempt = execution.start(item.item_id)
                        journal.start_question(item.item_id, 'empty', attempt)
                        target = source_path(root, item.item_id, attempt)
                        target.parent.mkdir(exist_ok=True)
                        sync_directory(root)
                        try:
                            result = run_question(item.question, journal, count=config['agents'], rounds=1, topology='empty',
                                roles=roles, answer_format=benchmark.answer_format,
                                prompt_style=config.get('prompt_style', 'default'), option_labels=getattr(benchmark, 'option_labels', 'ABCDE'),
                                on_round_complete=lambda snap: save_snapshot(snap, target),
                                snapshot_metadata={'collection_id': collection['collection_id'], 'item_id': item.item_id,
                                    'split': item.split, 'execution_id': execution.manifest['execution_id'], 'attempt_id': attempt})
                        except BaseException as exc:
                            execution.event('question_failed', item_id=item.item_id, attempt_id=attempt, error_type=type(exc).__name__)
                            raise
                        result.update(item_id=item.item_id, split=item.split, config=config, plan_sha256=collection['prefix_plan_sha256'],
                                      execution_id=execution.manifest['execution_id'], attempt_id=attempt)
                        execution.commit(result)
                finally:
                    if hasattr(backend, 'close'):
                        backend.close()
        inventory = build_inventory(root, collection)
        publish(root / 'inventory.json', inventory)


def build_inventory(root, collection):
    root = Path(root)
    verify_auxiliary(root, collection)
    report = inspect_execution(root / 'prefix.jsonl')
    if report['generation_status'] != 'complete' or report['plan_sha256'] != collection['prefix_plan_sha256']:
        raise ValueError('Source execution is incomplete or foreign.')
    manifest = read_json(paths(root / 'prefix.jsonl')['manifest'])
    if manifest['config'] != {**collection['prefix_plan']['config'], 'topology': 'empty'} or manifest['item_ids'] != collection['design']['item_ids']:
        raise ValueError('Prefix manifest differs from collection.')
    results = {r['item_id']: r for r in read_rows(root / 'prefix.jsonl')}
    calls = read_rows(paths(root / 'prefix.jsonl')['calls'])
    sources = []
    for item in items_for(collection):
        result = results[item.item_id]
        attempt = result['attempt_id']
        path = source_path(root, item.item_id, attempt)
        snapshot = load_snapshot(path)
        state = verify_snapshot(snapshot, item, collection)
        metadata = snapshot.to_dict()['provenance']['metadata']
        expected = dict(collection_id=collection['collection_id'], item_id=item.item_id, split=item.split,
                        execution_id=report['execution_id'], attempt_id=attempt)
        result_trace = result['trace']
        if state['answer_format'] == 'code':
            # run_question annotates code_result onto responses after on_round_complete saves the snapshot.
            from copy import deepcopy
            result_trace = deepcopy(result['trace'])
            for record in result_trace:
                for response in record['responses']:
                    response.pop('code_result', None)
        if metadata != expected or result_trace != state['trace']:
            raise ValueError('Snapshot is not bound to committed prefix attempt.')
        completed = {c['call_index']: c for c in calls if c['attempt_id'] == attempt and c['event'] == 'call_completed'}
        expected_calls = collection['design']['agents'] + (1 if state['answer_format'] == 'code' else 0)
        if set(completed) != set(range(expected_calls)):
            raise ValueError('Incomplete source calls.')
        check_trace(state, result, completed, edges=[], prefix=True)
        history = (tuple(Response(**a['history'][0]) for a in state['agents']),)
        features = FeatureExtractor().extract(history, answer_format=state['answer_format'], option_labels=state['option_labels'])
        feature_record = dict(names=list(FEATURE_NAMES), version=FEATURE_VERSION,
                              semantics=collection['feature_semantics'],
                              edges=[list(e) for e in features.edges], values=features.values.tolist())
        sources.append(dict(**expected, snapshot_id=snapshot.snapshot_id, artifact_digest=file_digest(path),
                            result_digest=digest(result), features=feature_record))
    value = dict(schema_version=1, collection_id=collection['collection_id'], sources=sources)
    return {**value, 'inventory_id': digest(value)}


def verify_inventory(root, collection):
    inventory = read_json(Path(root) / 'inventory.json')
    if inventory != build_inventory(root, collection):
        raise ValueError('Source inventory changed or failed verification.')
    return inventory


def collect(root, source_root, collection, backend_factory, *, resume=False, restart=()):
    from experiments.prepare_paired import validate_current
    validate_current(collection)
    root, source_root = Path(root), Path(source_root)
    if not resume and root.exists() and any(root.iterdir()):
        raise ValueError('Collection destination must be fresh.')
    inventory = verify_inventory(source_root, collection)
    include_synthesis = collection['feature_semantics'] == 'python_ast_v1'
    manifest = dict(schema_version=1, collection_id=collection['collection_id'], inventory_id=inventory['inventory_id'],
                    agents=collection['design']['agents'], tasks=tasks(collection, inventory),
                    include_synthesis=include_synthesis)
    if resume:
        previous = read_json(root / 'execution.json')
        manifest['execution_id'] = previous['execution_id']
    else:
        manifest['execution_id'] = str(uuid.uuid4())
    # Locators deliberately live outside logical identities.
    with writer(root):
        root.mkdir(parents=True, exist_ok=True)
        if not resume:
            publish(root / 'collection.json', collection)
            publish(root / 'inventory.json', inventory)
            publish(root / 'locators.json', {'source_root': str(source_root.resolve())})
        elif read_json(root / 'collection.json') != collection or read_json(root / 'inventory.json') != inventory:
            raise ValueError('Collection resume binding changed.')
        lookup = {s['item_id']: s for s in inventory['sources']}
        def snapshot_for(t):
            s = lookup[t['item_id']]
            return load_snapshot(source_path(source_root, s['item_id'], s['attempt_id']))
        if resume:
            verified_branches(root)
        prior = inspect_execution(source_root / 'prefix.jsonl')['attempted_calls']
        if resume:
            prior += reconcile(root, manifest)['attempted_calls']
        execute(root, manifest, snapshot_for, lambda: budgeted_backend(backend_factory, prior), resume=resume, restart=restart, locked=True)


def verified_branches(root, *, current=True):
    root = Path(root)
    # current=False: re-score sealed evidence after code fixes without requiring
    # the live executable fingerprint to still match the frozen prefix plan.
    # Live inspect/capture paths keep current=True.
    collection = load_collection(root / 'collection.json', current=current)
    source_root = Path(read_json(root / 'locators.json')['source_root'])
    inventory = verify_inventory(source_root, collection)
    if inventory != read_json(root / 'inventory.json'):
        raise ValueError('Collection inventory differs.')
    manifest = read_json(root / 'execution.json')
    if manifest['tasks'] != tasks(collection, inventory) or manifest['collection_id'] != collection['collection_id'] or manifest['inventory_id'] != inventory['inventory_id'] or manifest['agents'] != collection['design']['agents']:
        raise ValueError('Branch manifest differs from frozen tasks.')
    report = reconcile(root, manifest)
    verify_auxiliary(root, collection, report['results'])
    sources = {s['item_id']: s for s in inventory['sources']}
    snapshots = {item: load_snapshot(source_path(source_root, item, s['attempt_id'])) for item, s in sources.items()}
    run_ids = [a['result']['run_id'] for a in report['results'].values()]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError('Duplicate continuation run IDs.')
    for task, artifact in report['results'].items():
        t, r = artifact['task'], artifact['result']
        snap = snapshots[t['item_id']]
        if r['model'] != snap.to_dict()['state']['backend']['model'] or r['simulated'] != snap.to_dict()['state']['backend']['simulated']:
            raise ValueError('Branch model identity differs.')
        if r['parent_snapshot_id'] != snap.snapshot_id or not r['run_id'] or r['continuation_policy'] != dict(topology='static_sparse', configured_edges=t['edges'], controller=None):
            raise ValueError('Branch ancestry/policy differs.')
        evidence = {i: report['evidence'][(artifact['attempt_id'], i)] for i in range(manifest['agents'])}
        if manifest.get('include_synthesis'):
            evidence[manifest['agents']] = report['evidence'][(artifact['attempt_id'], manifest['agents'])]
        check_trace(snap.to_dict()['state'], r, evidence, edges=t['edges'])
    return collection, inventory, report, snapshots


def expected_score(artifact, collection, item, *, evaluator=None):
    prediction = artifact['result']['prediction']
    config = collection['prefix_plan']['config']
    benchmark = make_benchmark(config)
    if config.get('benchmark') == 'humaneval':
        if evaluator is None:
            from .code_evaluator import ContainerEvaluator
            evaluator = ContainerEvaluator(config.get('evaluator', {}))
        # HumanEval.evaluate requires an attached isolated evaluator.
        benchmark.evaluator = evaluator
    return dict(schema_version=1, task_id=artifact['task_id'], result_digest=digest(artifact),
                evaluator=collection['prefix_plan']['source_sha256'],
                correctness=bool(benchmark.evaluate(prediction, item.reference)),
                status='invalid_answer' if prediction is None else 'valid_answer')


def expected_pair(pair_id, sides, collection, inventory, snapshots, scores):
    with_, without = sides['with'], sides['without']
    t = with_['task']
    snap = snapshots[t['item_id']]
    state = snap.to_dict()['state']
    features = next(s['features'] for s in inventory['sources'] if s['item_id'] == t['item_id'])
    if features.get('semantics') != collection['feature_semantics']:
        raise ValueError('Inventory feature semantics differ from the collection binding.')
    values = tuple(features['values'][features['edges'].index(t['edge'])])
    utility = int(scores[with_['task_id']]['correctness']) - int(scores[without['task_id']]['correctness'])
    example = EdgeTrainingExample(t['item_id'], collection['design']['split'], tuple(t['edge']), values, utility,
        tuple(tuple(e) for e in t['context']), t['replicate'], collection['collection_id'], snap.snapshot_id,
        without['result']['run_id'], with_['result']['run_id'],
        feature_semantics=collection['feature_semantics'])
    _validate_example(example)
    pair = dict(schema_version=1, pair_id=pair_id, collection_id=collection['collection_id'],
        inventory_id=inventory['inventory_id'], feature_names=list(FEATURE_NAMES), feature_version=FEATURE_VERSION,
        example=json.loads(json.dumps(asdict(example))),
        outcomes={side: dict(task_id=a['task_id'], attempt_id=a['attempt_id'], result_digest=digest(a), score=scores[a['task_id']]) for side, a in sides.items()})
    return pair


def _check_scoring_binding(root, expected_collection):
    """Compare a validated expectation with a freshly validated stored binding."""
    stored = load_collection(root / 'collection.json', current=False)
    if stored['collection_id'] != expected_collection['collection_id']:
        raise ValueError('Scoring plan binding differs: supplied collection '
                         f"{expected_collection['collection_id']}, stored collection {stored['collection_id']}.")


def score_pairs(root, *, expected_collection=None):
    """Score offline against stored evidence, optionally asserting a supplied plan.

    Both bindings must be current-valid and share the existing logical collection
    ID. Without an expectation, only the stored collection is used. No generation
    can be requested here; repeated scoring preserves equal artifacts.
    """
    root = Path(root)
    if expected_collection is not None:
        from experiments.prepare_paired import validate_binding
        validate_binding(expected_collection)
        # Reject ordinary binding errors without even creating a writer lock/root.
        _check_scoring_binding(root, expected_collection)
    with writer(root):
        if expected_collection is not None:
            # The stored binding may have changed since the unlocked preflight.
            _check_scoring_binding(root, expected_collection)
        collection, inventory, report, snapshots = verified_branches(root, current=False)
        items = {i.item_id: i for i in items_for(collection)}
        evaluator = None
        if collection['prefix_plan']['config'].get('benchmark') == 'humaneval':
            from .code_evaluator import ContainerEvaluator
            evaluator = ContainerEvaluator(collection['prefix_plan']['config'].get('evaluator', {}))
        scores, pairs = {}, {}
        for task, artifact in report['results'].items():
            try:
                score = expected_score(artifact, collection, items[artifact['task']['item_id']],
                                      evaluator=evaluator)
            except Exception as exc:
                from .pilot import append_jsonl
                from .execution import now
                append_jsonl(root / 'evaluation_errors.jsonl', dict(task_id=task, result_digest=digest(artifact),
                    error_type=type(exc).__name__, timestamp=now()))
                raise
            path = root / 'scores' / (task + '.json')
            if path.exists():
                if read_json(path) != score:
                    raise ValueError('Conflicting scored result.')
            else:
                publish(path, score)
            scores[task] = score
        grouped = {}
        for task, artifact in report['results'].items():
            grouped.setdefault(artifact['task']['pair_id'], {})[artifact['task']['side']] = artifact
        for pair_id, sides in grouped.items():
            if set(sides) != {'with', 'without'}:
                continue
            with_, without = sides['with'], sides['without']
            t = with_['task']
            if with_['result']['run_id'] == without['result']['run_id']:
                raise ValueError('Branches share a run ID.')
            pair = expected_pair(pair_id, sides, collection, inventory, snapshots, scores)
            path = root / 'pairs' / (pair_id + '.json')
            if path.exists():
                if read_json(path) != pair:
                    raise ValueError('Conflicting pair evidence.')
            else:
                publish(path, pair)
            pairs[pair_id] = pair
        return pairs


def inspect(root):
    root = Path(root)
    if not (root / 'execution.json').exists():
        collection = load_collection(root / 'collection.json')
        report = inspect_execution(root / 'prefix.jsonl')
        if (root / 'inventory.json').exists():
            verify_inventory(root, collection)
        return {'phase': 'capture', 'inventory_ready': (root / 'inventory.json').exists(), **report}
    collection, inventory, report, snapshots = verified_branches(root)
    by_pair = {}
    for task in tasks(collection, inventory):
        by_pair.setdefault(task['pair_id'], []).append(report['states'][task['task_id']])
    states = {}
    for pair, branches in by_pair.items():
        states[pair] = 'ready_to_label' if branches == ['completed', 'completed'] else ('partial' if 'completed' in branches else 'pending')
    item_map = {i.item_id: i for i in items_for(collection)}
    evaluator = None
    if collection['prefix_plan']['config'].get('benchmark') == 'humaneval':
        from .code_evaluator import ContainerEvaluator
        evaluator = ContainerEvaluator(collection['prefix_plan']['config'].get('evaluator', {}))
    score_records = {}
    for path in (root / 'scores').glob('*.json'):
        artifact = report['results'].get(path.stem)
        if artifact is None or read_json(path) != expected_score(
                artifact, collection, item_map[artifact['task']['item_id']], evaluator=evaluator):
            raise ValueError('Foreign or conflicting evaluation record.')
        score_records[path.stem] = read_json(path)
    # Inspection is read-only; recompute persisted scores/pairs through verifier below.
    existing = list((root / 'pairs').glob('*.json'))
    for path in existing:
        pair = read_json(path)
        if path.stem not in states or states[path.stem] != 'ready_to_label':
            raise ValueError('Foreign/incomplete persisted pair.')
        verify_pair(pair, report, collection, inventory, snapshots)
        if any(o['task_id'] not in score_records or score_records[o['task_id']] != o['score'] for o in pair['outcomes'].values()):
            raise ValueError('Pair lacks durable evaluation records.')
        states[path.stem] = 'labeled'
    prefix = inspect_execution(Path(read_json(root / 'locators.json')['source_root']) / 'prefix.jsonl')
    labels = Counter(read_json(p)['example']['utility'] for p in existing)
    records = [read_json(p) for p in existing]
    neutral = Counter('both_correct' if p['outcomes']['with']['score']['correctness'] else 'both_incorrect' for p in records if p['example']['utility'] == 0)
    grouped_labels = {}
    for pair in records:
        e = pair['example']
        key = digest({'context': e['context_edges'], 'edge': e['edge']})
        group = grouped_labels.setdefault(key, dict(context=e['context_edges'], edge=e['edge'], labels=Counter()))
        group['labels'][str(e['utility'])] += 1
    return dict(phase='collection', benchmark=collection['design']['benchmark'], split=collection['design']['split'],
                completion_counts=dict(Counter(states.values())), neutral_cases=dict(neutral),
                invalid_answers=sum(s['status'] == 'invalid_answer' for s in score_records.values()),
                labels_by_context_edge=grouped_labels, lock_present=(root / 'writer.lock').exists(), branch_states=report['states'], pair_states=states,
                labels={str(k): v for k, v in sorted(labels.items())},
                attempted_calls=report['attempted_calls'] + prefix['attempted_calls'],
                known_tokens={k: v + prefix['known_tokens'][k] for k, v in report['known_tokens'].items()},
                unknown_usage_attempts=report['unknown_usage_attempts'] + prefix['unknown_usage_attempts'],
                unresolved_request_starts=report['unresolved_request_starts'] + prefix['unresolved_request_starts'])


def verify_pair(pair, report, collection, inventory, snapshots):
    outcomes = pair.get('outcomes', {})
    if set(outcomes) != {'with', 'without'}:
        raise ValueError('Invalid pair outcomes.')
    sides, scores = {}, {}
    items = {i.item_id: i for i in items_for(collection)}
    for side, outcome in outcomes.items():
        artifact = report['results'].get(outcome['task_id'])
        if not artifact or artifact['task']['pair_id'] != pair['pair_id'] or artifact['task']['side'] != side:
            raise ValueError('Pair result binding differs.')
        sides[side] = artifact
        scores[artifact['task_id']] = expected_score(artifact, collection, items[artifact['task']['item_id']])
    if pair != expected_pair(pair['pair_id'], sides, collection, inventory, snapshots, scores):
        raise ValueError('Pair features, utility or evidence differ.')


def export(root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise ValueError('Export destination exists; use a fresh bundle path.')
    pairs = score_pairs(root)
    inspect(root)
    output.mkdir(parents=True, exist_ok=False)
    sync_directory(output.parent)
    rows = [pairs[k]['example'] for k in sorted(pairs)]
    raw = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n' for r in rows)
    import os
    with (output / 'examples.jsonl').open('x') as h:
        h.write(raw)
        h.flush()
        os.fsync(h.fileno())
    publish(output / 'pairs.json', [pairs[k] for k in sorted(pairs)])
    collection = read_json(root / 'collection.json')
    inventory = read_json(root / 'inventory.json')
    manifest = dict(schema_version=1, collection_id=collection['collection_id'], inventory_id=inventory['inventory_id'],
                    source_sha256=collection['prefix_plan']['source_sha256'], pair_ids=sorted(pairs), row_count=len(rows),
                    members={name: file_digest(output / name) for name in ('examples.jsonl', 'pairs.json')})
    publish(output / 'manifest.json', manifest)
    publish(output / 'COMMITTED.json', {'manifest_digest': digest(manifest)})
    return manifest


def load_export(bundle, *, evidence_root=None, unchecked=False):
    bundle = Path(bundle)
    manifest = read_json(bundle / 'manifest.json')
    if read_json(bundle / 'COMMITTED.json') != {'manifest_digest': digest(manifest)} or manifest['schema_version'] != 1:
        raise ValueError('Incomplete/invalid export bundle.')
    if set(manifest['members']) != {'examples.jsonl', 'pairs.json'} or any(file_digest(bundle / n) != h for n, h in manifest['members'].items()):
        raise ValueError('Export member digest differs.')
    pairs = read_json(bundle / 'pairs.json')
    rows = read_rows(bundle / 'examples.jsonl')
    ids = [p['pair_id'] for p in pairs]
    if ids != sorted(set(ids)) or ids != manifest['pair_ids'] or len(rows) != manifest['row_count'] or rows != [p['example'] for p in pairs]:
        raise ValueError('Duplicate or mismatched export rows.')
    if evidence_root is None:
        if not unchecked:
            raise ValueError('Full verification requires --evidence-root; otherwise use explicit unchecked mode.')
    else:
        inspect(evidence_root)
        collection, inventory, report, snapshots = verified_branches(evidence_root)
        if manifest['source_sha256'] != collection['prefix_plan']['source_sha256']:
            raise ValueError('Export source fingerprint differs.')
        if collection['collection_id'] != manifest['collection_id'] or inventory['inventory_id'] != manifest['inventory_id']:
            raise ValueError('Export collection identity differs.')
        for pair in pairs:
            verify_pair(pair, report, collection, inventory, snapshots)
            if read_json(Path(evidence_root) / 'pairs' / (pair['pair_id'] + '.json')) != pair:
                raise ValueError('Export pair differs from collection evidence.')
    examples = [EdgeTrainingExample(**r) for r in rows]
    for e in examples:
        _validate_example(e)
    return examples, {**manifest, 'evidence_verified': evidence_root is not None}


def inspect_archive(root):
    """Verify archived structural evidence without executing current scoring semantics."""
    from .experiment_plan import code_digest
    root = Path(root)
    collection = load_collection(root / 'collection.json', current=False)
    branch_mode = (root / 'execution.json').exists()
    source = Path(read_json(root / 'locators.json')['source_root']) if branch_mode else root
    prefix = inspect_execution(source / 'prefix.jsonl')
    inventory_path = source / 'inventory.json'
    if inventory_path.exists():
        inventory = read_json(inventory_path)
        unsigned = {k: v for k, v in inventory.items() if k != 'inventory_id'}
        if inventory['collection_id'] != collection['collection_id'] or inventory['inventory_id'] != digest(unsigned):
            raise ValueError('Archived inventory identity differs.')
        results = {r['item_id']: r for r in read_rows(source / 'prefix.jsonl')}
        if [s['item_id'] for s in inventory['sources']] != collection['design']['item_ids']:
            raise ValueError('Archived source cohort differs.')
        for s in inventory['sources']:
            snapshot_path = source_path(source, s['item_id'], s['attempt_id'])
            snap = load_snapshot(snapshot_path)
            result = results[s['item_id']]
            if file_digest(snapshot_path) != s['artifact_digest'] or snap.snapshot_id != s['snapshot_id'] or digest(result) != s['result_digest'] or result['attempt_id'] != s['attempt_id']:
                raise ValueError('Archived source evidence differs.')
    elif branch_mode:
        raise ValueError('Branch source inventory is missing.')
    result = dict(phase='collection' if branch_mode else 'capture', verification='structural_only',
                  executable_compatible=code_digest() == collection['prefix_plan']['source_sha256'], prefix=prefix)
    if branch_mode:
        if read_json(root / 'inventory.json') != inventory:
            raise ValueError('Archived collection inventory differs.')
        manifest = read_json(root / 'execution.json')
        if manifest['tasks'] != tasks(collection, inventory):
            raise ValueError('Archived task manifest differs.')
        report = reconcile(root, manifest)
        result.update(branch_states=report['states'], known_branch_tokens=report['known_tokens'],
                      unknown_branch_usage_attempts=report['unknown_usage_attempts'])
    return result
