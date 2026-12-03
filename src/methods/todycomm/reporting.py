"""Offline scoring of committed final predictions; never a generation fallback."""
from ...evaluation import exact_match, option_exact_match
from . import SEMANTICS
from .aggregation import aggregate
from .execution import inspect, read_events, valid_usage, cost
from .plan import check, summary
from .prompts import PROMPT_VERSION


def report(root):
    state = inspect(root)
    result = {k: v for k, v in state.items() if k not in {'episodes', 'last_hash'}}
    result['completed_episodes'] = len(state['episodes'])
    result['outcomes'] = {k: dict(prediction=r['final']['prediction'], status=r['final']['status'],
                                  benchmark=r['task']['benchmark'], logical_calls=r['logical_calls'])
                          for k, r in state['episodes'].items()}
    result['scope'] = 'Offline fixtures only; synthetic costs and outputs are not benchmark results.'
    benchmarks, contexts = {}, {}
    for event in read_events(root)[1:]:
        if event['event'] == 'reserved':
            contexts[event['call_id']] = event['context']
        elif event['event'] in {'request_started', 'response', 'request_failed'}:
            context = contexts[event['call_id']]
            name = context.get('benchmark', 'unspecified')
            row = benchmarks.setdefault(name, dict(simulated_dispatches=0, completed_calls=0,
                    failed_calls=0, truncated_calls=0, refused_calls=0,
                    input_tokens=0, output_tokens=0, cached_input_tokens=0, known_cost_nano_usd=0))
            if event['event'] == 'request_started':
                row['simulated_dispatches'] += 1
            else:
                row['completed_calls' if event['event'] == 'response' else 'failed_calls'] += 1
                row['truncated_calls'] += event.get('finish_reason') == 'length'
                row['refused_calls'] += bool(event.get('refusal'))
                if valid_usage(event.get('usage')):
                    for key in ('input_tokens', 'output_tokens', 'cached_input_tokens'):
                        row[key] += event['usage'][key]
                    row['known_cost_nano_usd'] += cost(event['usage'], state['rates'])
    result['benchmarks'] = benchmarks
    return result


def score(plan_path, root):
    manifest, tasks, refs = check(plan_path, current=False)
    state = inspect(root)
    if state['identity'] != manifest['plan_id']:
        raise ValueError('Run is not bound to this plan. Generic fixture runs cannot be benchmark scores.')
    known = {t.key: t for t in tasks}
    if not set(state['episodes']) <= set(known):
        raise ValueError('Run contains items outside the frozen cohort.')
    rows = []
    for task in tasks:
        episode = state['episodes'].get(task.key)
        status, correct = ('unsupported' if task.answer_format == 'code' else 'missing'), None
        if episode is not None:
            if episode['task'] != vars(task) or task.answer_format == 'code':
                raise ValueError('Committed public task differs from the plan.')
            if (episode['settings'] != manifest['config']['settings'] or episode['semantics'] != SEMANTICS or
                    episode['prompt_version'] != PROMPT_VERSION or episode.get('stop_reason') != 'fixed_horizon'):
                raise ValueError('Episode settings/semantics differ from the plan.')
            independently_aggregated = aggregate([r['answer'] for r in episode['trace'][-1]['outputs']],
                    episode['final_potentials'], tau=episode['settings']['tau'],
                    answer_format=task.answer_format, option_labels=task.option_labels)
            if independently_aggregated != episode['final']:
                raise ValueError('Final prediction does not agree with the committed final vote.')
            prediction = episode['final']['prediction']
            correct = (exact_match(prediction, refs[task.key]) if task.answer_format == 'numeric' else
                       option_exact_match(prediction, refs[task.key], option_labels=task.option_labels))
            status = episode['final']['status']
        rows.append(dict(key=task.key, benchmark=task.benchmark, status=status, correct=correct))
    metrics = {}
    for name, count in manifest['counts'].items():
        group = [r for r in rows if r['benchmark'] == name]
        scored = sum(r['correct'] is not None for r in group)
        correct = sum(r['correct'] is True for r in group)
        metrics[name] = dict(planned=count, scored=scored, correct=correct,
                             unsupported=count if name == 'humaneval' else 0,
                             accuracy=None if name == 'humaneval' or scored != count else correct / count,
                             correctness_bounds=None if name == 'humaneval' else [correct / count, (correct + count - scored) / count])
    return dict(plan=summary(manifest), simulated=True, benchmark_evidence=False,
                scope='Offline diagnostic scoring; not evidence of trained TodyComm performance.',
                benchmarks=metrics, rows=rows, accounting=report(root))
