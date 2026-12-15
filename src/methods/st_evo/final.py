"""Final-test-only lifecycle. Preparation is not paid inference authorization."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import json
import torch

from ... import single_agent_poc as poc
from ...arithmetic_data import object_hash
from ...method_execution import Ledger,writer
from ...pilot import append_jsonl
from . import study,final_plan,final_contract,artifacts
from .runtime import execute,InvalidIntermediateResponse


def authorize(plan_path, output, *, funding_confirmed=False, stage='smoke', smoke_reviewed=False):
    plan=final_plan.check(plan_path)[0]
    allowed = {'sample'} if plan.get('membership')=='final_test_sample_580_v1' else {'smoke','poster','remaining'}
    if (stage not in allowed or funding_confirmed is not True or
            (stage=='remaining' and smoke_reviewed is not True)):
        raise ValueError('Separate final-test funding and operational smoke review required.')
    output=Path(output)
    if not output.name.endswith('_approval.json') or output.exists():
        raise ValueError('Use a fresh private _approval.json filename.')
    hours=24 if stage in {'poster','sample'} else 1
    receipt=dict(schema_version=1,plan_id=plan['plan_id'],phase='final_test',stage=stage,
                 budget_nano_usd=plan['config']['budget_nano_usd'],funding_confirmed=True,
                 smoke_reviewed=smoke_reviewed,expires_at=(datetime.now(timezone.utc)+timedelta(hours=hours)).isoformat())
    # The study-wide ledger reserves each request before dispatch. The proposed
    # cap is a hard stop, not a guarantee the full theoretical context envelope fits.
    poc.write_json(output,receipt);output.chmod(0o600)
    return dict(plan_id=plan['plan_id'],authorization_written=True,phase='final_test',stage=stage,provider_calls=0)


def _invalid_outcome(root,plan,item,slot,ledger):
    full=f"final_test/{item['key']}/{slot}";event=ledger.inspect()['responses'][full]
    row=dict(plan_id=plan['plan_id'],key=item['key'],terminal_slot=full,
             final_response_sha256=event['sha256'],trace=[],
             parsed=dict(prediction=None,invalid=True,status='invalid_intermediate'),
             local_compute_seconds=0.,partial_trajectory=True)
    row['sha256']=object_hash(row);append_jsonl(Path(root)/'outcomes.jsonl',row)
    return row


def run(plan_path,root,*,stage='smoke',authorization_file=None):
    plan,items,refs,embeddings=final_plan.check(plan_path)
    if plan.get('membership')=='final_test_sample_580_v1':
        if stage!='sample':
            raise ValueError('The 580-question ST-EVO plan runs with stage sample.')
        by_key={i['key']: i for i in items}
        selected=[by_key[key] for key in plan['selected_keys']]
    else:
        if stage not in {'smoke','poster','remaining'}:
            raise ValueError('Final-test execution requires smoke, poster, or remaining stage.')
        if stage=='poster':
            from ...poster_subset import restrict
            selected=restrict(items)
            if len(selected)!=120:
                raise ValueError('ST-EVO poster scope escaped the locked 120 questions.')
        else:
            selected=[i for i in items if (i['key'] in plan['smoke_keys'])==(stage=='smoke')]
    existing=Ledger(root,plan['plan_id'],plan['config'])
    outcomes,scores=study._records(root,plan,existing)
    if not set(outcomes)<={i['key'] for i in items}:
        raise ValueError('Final run contains an unknown question.')
    if stage=='remaining' and not all(k in scores for k in plan['smoke_keys']):
        raise ValueError('Complete the frozen final-test smoke before remaining execution.')
    if any(i['key'] not in outcomes for i in selected):
        study._authorization(authorization_file,plan,stage)
    del existing
    with writer(root):
        study._bind_run(plan_path,root,plan,stage if plan.get('membership')=='final_test_sample_580_v1' else None)
        ledger=Ledger(root,plan['plan_id'],plan['config'])
        calls=study._Calls(ledger,plan,authorization_file,stage,())
        try:
            evaluator,tasks=study._evaluator(plan,[i for i in selected if i['key'] not in scores])
            for item in selected:
                key=item['key']
                if key not in outcomes:
                    scheduler,memory,_=artifacts.load_checkpoint(Path(plan_path)/'checkpoints'/f"{item['benchmark']}.pt",benchmark=item['benchmark'])
                    scheduler.eval();before=artifacts.tensor_fingerprint(scheduler,memory)
                    features,query=artifacts.vectors(embeddings,item)
                    try:
                        with torch.random.fork_rng(),torch.no_grad():
                            torch.manual_seed(int(object_hash([plan['seed'],key])[:8],16))
                            trajectory=execute(item,scheduler,features,query,memory,
                                lambda suffix,request:calls.call(item,suffix,request),request_builder=final_contract.build_request)
                        outcomes[key]=study._outcome(root,plan,item,trajectory,ledger,parser=final_contract.parse_final)
                    except InvalidIntermediateResponse as exc:
                        state=ledger.inspect()
                        if state['blocking_unknown_usage_attempts'] or state['bound_violations'] or state['model_errors']:
                            raise RuntimeError('Unsafe accounting after invalid response; stop dispatch.') from None
                        outcomes[key]=_invalid_outcome(root,plan,item,exc.slot,ledger)
                    finally:
                        if before!=artifacts.tensor_fingerprint(scheduler,memory):
                            raise RuntimeError('Final testing mutated scheduler/memory/popularity.')
                if key not in scores:
                    scores[key]=study._score(root,plan,item,refs[key],outcomes[key],evaluator,tasks)
        finally:
            calls.close()
    del calls,ledger
    return report(plan_path,root)


def score(plan_path,root):
    plan,items,refs,_=final_plan.check(plan_path)
    with writer(root):
        study._bind_run(plan_path,root,plan)
        ledger=Ledger(root,plan['plan_id'],plan['config']);outcomes,scores=study._records(root,plan,ledger)
        if not set(outcomes)<={i['key'] for i in items}:
            raise ValueError('Unknown final-test question.')
        selected=[i for i in items if i['key'] in outcomes and i['key'] not in scores]
        evaluator,tasks=study._evaluator(plan,selected)
        for item in selected:study._score(root,plan,item,refs[item['key']],outcomes[item['key']],evaluator,tasks)
    del ledger
    return report(plan_path,root)


def report(plan_path,root):
    result=study.report(plan_path,root,checker=final_plan.check)
    result.update(evaluation_split='test',study='final_test_2286_v1',
                  code_parser=final_contract.PARSER,prompt_version=final_contract.VERSION)
    result['caveats']=['Final held-out cohort; weights, memory and popularity frozen.',
                       'Controlled tool-free adaptation; trained v2 checkpoints reused with a new inference contract.',
                       'No claim of improved accuracy or paper reproduction from offline readiness.']
    return result


def preflight(plan_path):
    plan,items,_,_=final_plan.check(plan_path)
    from ...code_evaluator import ContainerEvaluator
    evaluator=ContainerEvaluator(plan['evaluator'])
    from ...humaneval_data import evaluator_tasks
    tasks=evaluator_tasks(Path(plan['humaneval_prepared']),'test')
    if set(tasks)!={i['item_id'] for i in items if i['benchmark']=='humaneval'}:
        raise ValueError('Final HumanEval scorer membership differs from the frozen test cohort.')
    toy=dict(task_id='STEVOPreflight/add',prompt='def add(a, b):\n    """Return the sum."""\n',
             entry_point='add',test='def check(candidate):\n    assert candidate(2,3)==5\n')
    parsed=final_contract.parse_final(dict(answer_format='code',question=toy['prompt']),
                                    '```python\n    return a + b\n```',False,'stop')
    evaluation=evaluator.evaluate(toy,parsed['prediction'])
    if evaluation['passed'] is not True:
        raise RuntimeError('Isolated toy evaluator preflight failed.')
    return dict(plan_id=plan['plan_id'],questions=len(items),evaluation_split='test',
                evaluator=evaluator.environment,toy_evaluator_passed=True,
                humaneval_test_task_count=len(tasks),final_test_programs_executed=0,provider_calls=0)
