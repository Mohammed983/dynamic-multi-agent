"""Offline custom-subset HumanEval accounting, including unknown infrastructure outcomes."""
from collections import Counter
import math
from pathlib import Path

from .arithmetic_data import digest
from .code_evaluator import CANDIDATE_STATUSES


def wilson(correct: int, count: int) -> list[float] | None:
    if count == 0:
        return None
    z, p = 1.959963984540054, correct / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def summarize_records(generations: list[dict], evaluations: list[dict], plan_path: Path,
                      *, generation_hash: str | None = None, calls: list[dict] = ()) -> dict:
    from experiments.evaluate_humaneval import validate_records
    plan, expected = validate_records(generations, plan_path)
    generated = {r['item_id']: r for r in generations}
    seen, results = set(), []
    from .code_support import parse_continuation
    import hashlib
    for row in evaluations:
        identifier = row.get('task_id')
        if identifier in seen or identifier not in generated or row.get('item_id') != identifier:
            raise ValueError('Unexpected or duplicate evaluated task ID.')
        seen.add(identifier)
        if (row.get('plan_sha256') != digest(plan_path) or row.get('cohort_sha256') != plan['cohort_sha256']
                or row.get('method') != generated[identifier]['config']['topology']
                or generation_hash is not None and row.get('generation_file_sha256') != generation_hash):
            raise ValueError('Evaluation belongs to a different experiment.')
        prediction = generated[identifier]['prediction']
        parsed = parse_continuation(generated[identifier]['question'], prediction or '')
        program_hash = hashlib.sha256((generated[identifier]['question'] + (parsed.continuation or '')).encode()).hexdigest()
        if row.get('program_sha256') != program_hash:
            raise ValueError('Evaluation program hash differs from frozen generation.')
        if row.get('status') == 'infrastructure_error':
            if row.get('passed') is not None:
                raise ValueError('Infrastructure outcomes must remain unknown.')
        elif row.get('status') not in CANDIDATE_STATUSES or type(row.get('passed')) is not bool or row['passed'] != (row['status'] == 'passed'):
            raise ValueError('Inconsistent evaluation status/pass flag.')
        if row.get('environment', {}).get('settings') != plan['config']['evaluator']:
            raise ValueError('Evaluation limits/image differ from plan.')
        results.append(row)
    scorable = [r for r in results if r['passed'] is not None]
    passed = sum(r['passed'] for r in scorable)
    complete = len(scorable) == len(expected)
    method = generations[0]['config']['topology']
    slots, completed_calls, call_states = plan['config']['agents'] * plan['config']['rounds'] + 1, [], {}
    for event in calls:
        index, kind = event.get('call_index'), event.get('event')
        if (event.get('item_id') not in expected or event.get('topology') != method
                or type(index) is not int or not 0 <= index < slots
                or kind not in {'request_started', 'call_completed', 'call_failed'}):
            raise ValueError('Call journal contains an unplanned item, method, or slot.')
        key = (event['item_id'], event.get('attempt_id'), index)
        if kind == 'request_started':
            if key in call_states:
                raise ValueError('Call journal repeats an inference slot.')
            call_states[key] = kind
        else:
            if call_states.get(key) != 'request_started':
                raise ValueError('Call journal has an unmatched or repeated outcome.')
            call_states[key] = kind
            if kind == 'call_completed':
                completed_calls.append(event)
    failure_calls = [e for e in calls if e.get('event') == 'call_failed']
    return {'benchmark': 'humaneval', 'scope': 'Custom task split; not complete standard HumanEval.',
            'split': plan['config']['split'], 'method': method, 'feature_semantics': plan['feature_semantics'],
            'plan_sha256': digest(plan_path), 'cohort_sha256': plan['cohort_sha256'],
            'preparation_sha256': plan['preparation_sha256'],
            'planned_tasks': len(expected), 'generated_tasks': len(generated), 'evaluated_tasks': len(results),
            'scorable_tasks': len(scorable), 'passed_tasks': passed,
            'pass_at_1_returned_scorable': passed / len(scorable) if scorable else None,
            'pass_at_1_planned': passed / len(expected) if complete else None,
            'wilson_95_returned_scorable': wilson(passed, len(scorable)),
            'cohort_status': 'complete' if complete else 'partial_or_unknown',
            'missing_generation_ids': sorted(set(expected) - set(generated)),
            'missing_evaluation_ids': sorted(set(generated) - seen),
            'status_counts': dict(Counter(r['status'] for r in results)),
            'provider_failure_events': len(failure_calls), 'provider_failures_verified': bool(calls),
            'inference_slots_left_started': sum(s == 'request_started' for s in call_states.values()),
            'journal_completed_calls': len(completed_calls),
            'journal_completed_input_tokens': sum(e['completion']['input_tokens'] for e in completed_calls),
            'journal_completed_output_tokens': sum(e['completion']['output_tokens'] for e in completed_calls),
            'journal_completed_call_seconds': sum(e['completion']['latency'] for e in completed_calls),
            'reasoning_input_tokens': sum(r['reasoning_input_tokens'] for r in generations),
            'reasoning_output_tokens': sum(r['reasoning_output_tokens'] for r in generations),
            'synthesis_input_tokens': sum(r['synthesis']['input_tokens'] for r in generations),
            'synthesis_output_tokens': sum(r['synthesis']['output_tokens'] for r in generations),
            'total_tokens_successful_questions': sum(r['total_tokens'] for r in generations),
            'inference_wall_seconds_successful_questions': sum(r['latency'] for r in generations),
            'synthesis_seconds': sum(r['synthesis']['latency'] for r in generations),
            'execution_seconds': sum(r.get('execution_seconds', 0.) for r in results),
            'container_wall_seconds': sum(r.get('container_wall_seconds', 0.) for r in results),
            'active_edges_by_round': [{'round': n + 1, 'mean_active_edges': sum(r['trace'][n]['active_edges'] for r in generations) / len(generations)}
                                      for n in range(plan['config']['rounds'])],
            'accounting_note': 'Usage totals above cover completed question records; call journal retains partial/failed call evidence. '
                               'Infrastructure failures are unknown, never silently counted as incorrect. '
                               'Wilson interval treats tasks as independent; repeated generations do not replace distinct tasks.'}
