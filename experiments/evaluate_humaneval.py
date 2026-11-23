"""Score frozen HumanEval generation records in containers; never makes LLM calls."""
import argparse
import json
from pathlib import Path

from src.arithmetic_data import digest
from src.code_evaluator import ContainerEvaluator
from src.experiment_plan import check_plan
from src.humaneval_data import evaluator_tasks
from src.pilot import append_jsonl


def validate_records(rows: list[dict], plan_path: Path) -> tuple[dict, dict]:
    plan, items = check_plan(plan_path)
    if plan['config']['benchmark'] != 'humaneval':
        raise ValueError('HumanEval evaluation requires a HumanEval plan.')
    expected, seen, methods = {i.item_id: i for i in items}, set(), set()
    from src.code_support import parse_continuation, synthesis_prompt
    from types import SimpleNamespace
    for row in rows:
        identifier = row.get('item_id')
        if identifier not in expected or identifier in seen:
            raise ValueError('Unexpected/duplicate generated task ID.')
        seen.add(identifier)
        if (row.get('benchmark') != 'humaneval' or row.get('answer_format') != 'code'
                or row.get('plan_sha256') != digest(plan_path)
                or any(row.get(k) != plan[k] for k in ('cohort_sha256', 'preparation_sha256', 'partition_manifest_sha256'))
                or row.get('question') != expected[identifier].question or row.get('split') != expected[identifier].split
                or row.get('feature_semantics') != plan['feature_semantics']):
            raise ValueError('Generated record differs from frozen HumanEval plan.')
        for key, value in plan['config'].items():
            if row['config'].get(key) != value:
                raise ValueError(f'Generated settings differ from plan: {key}.')
        method = row['config']['topology']
        if method not in plan['topologies']:
            raise ValueError('Unplanned topology.')
        methods.add(method)
        parsed = parse_continuation(row['question'], row['synthesis']['text'])
        if parsed.continuation != row['prediction'] or row['synthesis']['code_result'] != parsed.__dict__:
            raise ValueError('Frozen final continuation differs from raw synthesis output.')
        if row.get('final_program') != (row['question'] + parsed.continuation if parsed.syntax_status == 'valid' else None):
            raise ValueError('Assembled program differs from frozen continuation.')
        config = plan['config']
        if (row.get('model') != config['model'] or row.get('simulated') is not False
                or row.get('agents') != config['agents'] or row.get('rounds') != config['rounds']
                or len(row['trace']) != config['rounds']):
            raise ValueError('Generation model or reasoning dimensions differ from plan.')
        responses = []
        for number, round_row in enumerate(row['trace'], 1):
            current = round_row['responses']
            if round_row['round'] != number or [r['agent_id'] for r in current] != list(range(config['agents'])):
                raise ValueError('Reasoning trace has incomplete or reordered agent responses.')
            for response in current:
                code = parse_continuation(row['question'], response['text'])
                if response['round'] != number or response['code_result'] != code.__dict__ or response['answer'] != code.structural_key:
                    raise ValueError('Reasoning trace differs from static code extraction.')
            responses.extend(current)
        final = row['trace'][-1]['responses']
        if (row['synthesis']['prompt'] != synthesis_prompt(row['question'], [SimpleNamespace(**r) for r in final])
                or row['final_answers'] != [r['answer'] for r in final]):
            raise ValueError('Synthesis input differs from frozen final agent responses.')
        for kind in ('input_tokens', 'output_tokens'):
            reasoning = sum(r[kind] for r in responses)
            if row['reasoning_' + kind] != reasoning or row[kind] != reasoning + row['synthesis'][kind]:
                raise ValueError('Reasoning/synthesis token accounting is inconsistent.')
        if row['total_tokens'] != row['input_tokens'] + row['output_tokens']:
            raise ValueError('Total token accounting is inconsistent.')
    if not rows or len(methods) != 1:
        raise ValueError('Evaluate one nonempty topology run at a time.')
    return plan, expected


def evaluate_records(input_path: Path, plan_path: Path, output: Path) -> dict:
    if output.exists() or output.with_suffix('.journal.jsonl').exists():
        raise ValueError('Evaluation output exists; refuse replay/overwrite.')
    rows = [json.loads(line) for line in input_path.read_text(encoding='utf-8').splitlines()]
    plan, _ = validate_records(rows, plan_path)
    tasks = evaluator_tasks(Path(plan['prepared_data']), plan['config']['split'])
    evaluator = ContainerEvaluator(plan['config']['evaluator'])
    generation_hash, plan_hash = digest(input_path), digest(plan_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve before any execution. An interrupted run remains visibly incomplete.
    with output.open('x', encoding='utf-8'):
        pass
    for row in rows:
        event = {'item_id': row['item_id'], 'method': row['config']['topology'], 'plan_sha256': plan_hash,
                 'generation_file_sha256': generation_hash, 'cohort_sha256': plan['cohort_sha256']}
        append_jsonl(output.with_suffix('.journal.jsonl'), {**event, 'event': 'evaluation_started'})
        result = evaluator.evaluate(tasks[row['item_id']], row['prediction'])
        scored = {**event, **result}
        append_jsonl(output, scored)
        append_jsonl(output.with_suffix('.journal.jsonl'), {**event, 'event': 'evaluation_finished', 'status': result['status']})
        if result['passed'] is None:
            return {'status': 'halted_infrastructure_failure', 'provider_calls': 0}
    return {'status': 'evaluated_returned_records', 'questions': len(rows), 'provider_calls': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_records(args.input, args.plan, args.output)
    print(json.dumps(result, indent=2))
    if result['status'] == 'halted_infrastructure_failure':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
