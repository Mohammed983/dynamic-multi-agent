"""Reference-bearing offline summaries; never used by agents or edge features."""
from collections import defaultdict
import math
from pathlib import Path

from .arithmetic_data import digest, object_hash
from .evaluation import option_exact_match, vote_for_format


def summarize_records(records: list[dict], plan_path: Path | None = None) -> dict:
    if not records:
        raise ValueError('No MMLU results to summarize.')
    plan, expected = None, None
    if plan_path is not None:
        from .experiment_plan import check_plan
        plan, items = check_plan(plan_path)
        if plan['config']['benchmark'] != 'mmlu':
            raise ValueError('Summary requires an MMLU plan.')
        expected = {i.item_id: i for i in items}
    groups = defaultdict(list)
    for row in records:
        if row.get('benchmark') != 'mmlu' or row.get('answer_format') != 'option' or row.get('option_labels') != 'ABCD':
            raise ValueError('Summary requires MMLU ABCD results.')
        config = {k: v for k, v in row['config'].items() if k != 'output'}
        if row.get('subject') != row['dataset_provenance'].get('subject'):
            raise ValueError('Result subject/provenance mismatch.')
        if row.get('subject') is None and row['split'] != 'train':
            raise ValueError('Evaluation result has no subject.')
        if row.get('model') != config.get('model') or row.get('split') != config.get('split'):
            raise ValueError('Result settings mismatch.')
        if row.get('agents') != config.get('agents') or row.get('rounds') != config.get('rounds'):
            raise ValueError('Result agents/rounds mismatch.')
        method = config['topology']
        if row.get('topology') != ('dynamic' if method in ('heuristic', 'mlp') else method):
            raise ValueError('Result topology mismatch.')
        if expected is not None:
            if (row.get('plan_sha256') != digest(Path(plan_path)) or row.get('cohort_sha256') != plan['cohort_sha256']
                    or row.get('preparation_sha256') != plan['preparation_sha256']
                    or row.get('partition_manifest_sha256') != plan['partition_manifest_sha256']
                    or row['item_id'] not in expected or method not in plan['topologies']):
                raise ValueError('Result does not belong to supplied plan/cohort.')
            item = expected[row['item_id']]
            if row['ground_truth'] != item.reference or row['subject'] != item.provenance['subject'] or row['question'] != item.question:
                raise ValueError('Result differs from planned question/reference.')
            for key, value in plan['config'].items():
                if config.get(key) != value:
                    raise ValueError(f'Result conflicts with planned setting: {key}.')
        answers = row['final_answers']
        if not isinstance(answers, list) or len(answers) != row['agents']:
            raise ValueError('Invalid final agent slots.')
        prediction = vote_for_format(answers, 'option', option_labels='ABCD')
        correct = option_exact_match(prediction, row['ground_truth'], option_labels='ABCD')
        if row.get('prediction') != prediction or type(row.get('correct')) is not bool or row['correct'] != correct:
            raise ValueError('Stored prediction/correctness disagrees with recomputed vote.')
        if row['ground_truth'] not in tuple('ABCD'):
            raise ValueError('Invalid MMLU reference label.')
        for key in ('input_tokens', 'output_tokens'):
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError('Invalid token accounting.')
        if not isinstance(row.get('latency'), (int, float)) or not math.isfinite(row['latency']) or row['latency'] < 0:
            raise ValueError('Invalid latency.')
        if len(row.get('trace', [])) != row['rounds']:
            raise ValueError('Missing round traces.')
        for number, trace in enumerate(row['trace'], 1):
            if (trace.get('round') != number or type(trace.get('active_edges')) is not int or trace['active_edges'] < 0
                    or len(trace.get('responses', [])) != row['agents']):
                raise ValueError('Invalid round trace.')
        signature = {'config': config, 'model': row['model'], 'simulated': row['simulated'],
                     'cohort_sha256': row.get('cohort_sha256'), 'plan_sha256': row.get('plan_sha256'),
                     'preparation_sha256': row.get('preparation_sha256'), 'partition_manifest_sha256': row.get('partition_manifest_sha256')}
        groups[object_hash(signature)].append(row)
    summaries = []
    for group_hash, rows in sorted(groups.items()):
        ids = [r['item_id'] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate result IDs within one experiment group; do not merge repeated runs.')
        by_subject = defaultdict(list)
        for row in rows:
            by_subject[row['subject']].append(row)
        subjects = [{'subject': s, 'correct': sum(r['correct'] for r in values), 'evaluated': len(values),
                     'accuracy': sum(r['correct'] for r in values) / len(values)}
                    for s, values in sorted(by_subject.items(), key=lambda pair: pair[0] or '') if s is not None]
        missing = sorted(set(expected) - set(ids)) if expected is not None else None
        row = rows[0]
        summaries.append({'group_sha256': group_hash, 'benchmark': 'mmlu', 'model': row['model'],
            'simulated': row['simulated'], 'split': row['split'], 'method': row['config']['topology'],
            'config': {k: v for k, v in row['config'].items() if k != 'output'},
            'cohort_sha256': row.get('cohort_sha256'), 'plan_sha256': row.get('plan_sha256'),
            'evaluated_questions': len(rows), 'correct_questions': sum(r['correct'] for r in rows),
            'question_weighted_accuracy': sum(r['correct'] for r in rows) / len(rows),
            'subjects': subjects, 'represented_subject_count': len(subjects),
            'unweighted_represented_subject_accuracy': sum(s['accuracy'] for s in subjects) / len(subjects) if subjects else None,
            'missing_subject_questions': len(by_subject.get(None, [])),
            'final_invalid_agent_answers': sum(a not in tuple('ABCD') for r in rows for a in r['final_answers']),
            'all_round_invalid_agent_answers': sum(response['answer'] not in tuple('ABCD') for r in rows for t in r['trace'] for response in t['responses']),
            'invalid_system_predictions': sum(r['prediction'] is None for r in rows),
            'input_tokens': sum(r['input_tokens'] for r in rows), 'output_tokens': sum(r['output_tokens'] for r in rows),
            'total_tokens': sum(r['input_tokens'] + r['output_tokens'] for r in rows),
            'latency_seconds': sum(r['latency'] for r in rows),
            'mean_active_edges_by_round': [{'round': n + 1, 'mean_active_edges': sum(r['trace'][n]['active_edges'] for r in rows) / len(rows)} for n in range(row['rounds'])],
            'planned_questions': len(expected) if expected is not None else None,
            'missing_item_ids': missing, 'cohort_status': 'unverified_without_plan' if missing is None else 'partial' if missing else 'complete',
            'full_eligible_partition': plan['limit'] is None if plan else None,
            'full_published_test_result': bool(plan and row['split'] == 'test' and plan['limit'] is None and not missing),
            'accuracy_denominator': 'Returned question records only; missing planned records are listed separately.'})
    return {'schema_version': 1, 'groups': summaries}
