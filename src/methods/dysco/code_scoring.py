"""Committed-program scoring, separate from public runtime and simulated tests."""
from pathlib import Path
import hashlib
from ...arithmetic_data import ROOT, digest, object_hash
from ...method_protocol import TaskView, MethodCompletion
from .runner import execute
from .policy import Policy


def identity(m,item,result):
    return dict(code_contract=m['code_contract'],task_id=item['item_id'],cohort_id=m['cohort_id'],
        scaffold_sha256=hashlib.sha256(item['question'].encode()).hexdigest(),
        continuation_sha256=hashlib.sha256((result['prediction'] or '').encode()).hexdigest(),
        program_sha256=hashlib.sha256((item['question']+(result['prediction'] or '')).encode()).hexdigest(),
        code_evaluator_sha256=m['source']['src/code_evaluator.py'],
        extraction_sha256=m['source']['src/code_support.py'],
        evaluator_settings=m['evaluator'],evaluator_source_sha256=m['evaluator_source_sha256'])


def validate_score(m,item,result,score,simulated):
    evaluation=score.get('evaluation')
    if (score.get('simulated') is not simulated or
            score.get('correct') is not bool(evaluation and evaluation.get('passed')) or
            score.get('code_identity')!=identity(m,item,result)):
        raise ValueError('Code score identity mismatch.')


def score_code(root,m,item,result,state,artifact,simulated):
    for name in ('src/code_evaluator.py','src/code_support.py'):
        if digest(ROOT/name)!=m['source'][name]:
            raise ValueError('Code scorer changed; use frozen runtime.')
    visited=[]
    def cached(slot,request):
        visited.append(slot)
        response=state['responses'][slot]
        start=state['attempts'][response['attempt']]['start']
        from dataclasses import asdict
        if start['request_sha256']!=object_hash(asdict(request)):
            raise ValueError('Code replay prompt differs.')
        return MethodCompletion(**response['completion'])
    from .parsing import ProtocolError
    try:
        replay=execute(TaskView.from_item(item),Policy(**m['policy']),cached,code_contract=m['code_contract'])
        if any(replay[k]!=result[k] for k in replay):
            raise ValueError('Code outcome does not match cached replay.')
    except ProtocolError as exc:
        if result['status']!='invalid' or result.get('reason')!=str(exc):
            raise ValueError('Invalid replay claimed valid.')
    if sorted(visited)!=result['call_slots']:
        raise ValueError('Code replay call slots differ.')
    evaluation=None
    if result['status']=='completed' and not simulated:
        from ...final_cohort import check
        check(Path(root)/'plan/cohort',current=True)
        from ...code_evaluator import ContainerEvaluator, evaluator_source_hash
        from ...humaneval_data import evaluator_tasks
        if evaluator_source_hash()!=m['evaluator_source_sha256']:
            raise ValueError('Container source changed.')
        tasks=evaluator_tasks(Path(m['humaneval_prepared']),'test')
        from ...final_test_sample import humaneval_test_keys
        if list(tasks)!=[k.removeprefix('humaneval/') for k in humaneval_test_keys()]:
            raise ValueError('Wrong HumanEval evaluator partition.')
        task=tasks[item['item_id']]
        if task['prompt']!=item['question']:
            raise ValueError('Evaluator scaffold differs.')
        import uuid
        try:
            evaluation=ContainerEvaluator(m['evaluator']).evaluate(task,result['prediction'])
        except (RuntimeError,OSError) as exc:
            artifact(root,'evaluation_errors',[item['key'],uuid.uuid4().hex],m['plan_id'],
                dict(key=item['key'],result_sha256=object_hash(result),category=type(exc).__name__))
            raise
        if evaluation.get('program_sha256')!=identity(m,item,result)['program_sha256']:
            raise ValueError('Evaluator executed a different program.')
        if evaluation['passed'] is None:
            artifact(root,'evaluation_errors',[item['key'],uuid.uuid4().hex],m['plan_id'],
                dict(key=item['key'],result_sha256=object_hash(result),evaluation=evaluation))
            raise RuntimeError('Evaluator infrastructure failure; candidate retained for scoring recovery.')
    correct=bool(evaluation and evaluation['passed'])
    artifact(root,'scores',item['key'],m['plan_id'],dict(key=item['key'],result_sha256=object_hash(result),
        correct=correct,evaluator_sha256=m['source']['src/evaluation.py'],code_identity=identity(m,item,result),
        evaluation=evaluation,simulated=simulated))
