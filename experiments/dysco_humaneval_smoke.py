"""Bounded, separately identified v2 validation smoke; never final-test inference."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import yaml

from src.arithmetic_data import ROOT, object_hash, digest
from src.paired_execution import publish, read_json, read_rows, writer, ensure_journal
from src.method_protocol import TaskView
from src.methods.dysco.code import CONTRACT
from src.methods.dysco.runner import execute
from src.methods.dysco.parsing import ProtocolError
from src.methods.dysco.final_plan import configuration, source_identity
from src.methods.dysco.final_execution import Coordinator
from src.methods.dysco.execution import artifact, Backend


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--offset',type=int,choices=(0,2),default=0)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    root=args.output.resolve()
    cfg,method,generation,policy,profile=configuration(ROOT/'configs/dysco_final_fast.yaml')
    lock=yaml.safe_load((ROOT/'configs/humaneval_sources_v2.yaml').read_text())
    prepared=ROOT/'data/prepared/humaneval_v2'
    public=read_rows(prepared/'humaneval_validation_questions.jsonl')
    by_id={i['item_id']:i for i in public}
    items=[dict(by_id[i],key='humaneval/'+i,benchmark='humaneval',answer_format='code',option_labels='ABCDE')
        for i in lock['split_membership']['validation'][args.offset:args.offset+2]]
    prior_cost = 0
    if args.offset:
        from src.method_execution import Ledger
        from src.methods.dysco.final_execution import config
        prior_root=ROOT/'results/dysco_humaneval_validation_smoke_v2'
        prior=read_json(prior_root/'manifest.json')
        state=Ledger(prior_root,prior['plan_id'],config(prior)).inspect()
        if state['unknown_usage_attempts'] or state['reserved_exposure_nano_usd']:
            raise ValueError('Prior smoke has unknown exposure.')
        prior_cost=state['known_cost_nano_usd']
    m=dict(schema=1,phase='validation',evaluation_split='validation',code_contract=CONTRACT,
        generation=generation,policy=asdict(policy),scheduling=profile,supported_keys=[i['key'] for i in items],
        maximum_calls=156,maximum_calls_per_question=78,budget_nano_usd=500_000_000-prior_cost,prior_cost_nano_usd=prior_cost,
        context_token_limit=method['context_token_limit'],source=source_identity(),python_version=sys.version,
        preparation_sha256=digest(prepared/'manifest.json'),
        files={p.name:digest(p) for p in prepared.glob('*') if p.is_file()},items=items)
    m['plan_id']=object_hash(m)
    if root.exists():
        if read_json(root/'manifest.json')!=m:
            raise ValueError('Smoke source/plan differs; preserve old evidence and choose a fresh directory.')
    else:
        root.mkdir(parents=True)
        publish(root/'manifest.json',m)
        for name in m['source']:
            destination=root/'source_snapshot'/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes((ROOT/name).read_bytes())
    if not args.live:
        print(json.dumps(dict(plan_id=m['plan_id'],keys=m['supported_keys'],cap_usd=.50,provider_calls=0)))
        return
    from src.code_evaluator import ContainerEvaluator
    evaluator_cfg=yaml.safe_load((ROOT/'configs/humaneval.yaml').read_text())['evaluator']
    evaluator=ContainerEvaluator(evaluator_cfg)
    # Read only the named credential, never print file contents or secrets.
    if not os.environ.get('OPENAI_API_KEY'):
        env=ROOT/'.env'
        if env.exists():
            for line in env.read_text().splitlines():
                name,sep,value=line.removeprefix('export ').partition('=')
                if sep and name.strip()=='OPENAI_API_KEY':
                    os.environ['OPENAI_API_KEY']=value.strip().strip('\"\'')
    key=os.environ.get('OPENAI_API_KEY','').strip()
    if not key:
        raise ValueError('OPENAI_API_KEY unavailable; no provider constructed.')
    with writer(root):
        if not (root/'authorization.json').exists():
            publish(root/'authorization.json',dict(plan_id=m['plan_id'],phase='validation',
                budget_nano_usd=m['budget_nano_usd'],maximum_calls=156,
                authority='User requested implementation and real validation smoke tests.'))
        ensure_journal(root/'calls.jsonl')
        coordinator=Coordinator(root,m)
        for item in items:
            result=artifact(root,'results',item['key'],m['plan_id'])
            if result is None:
                holder=[]
                def factory():
                    return Backend(api_key=key,**{k:generation[k] for k in ('model','temperature','max_output_tokens','timeout')})
                try:
                    result=execute(TaskView.from_item(item),policy,
                        lambda slot,request:coordinator.call(slot,request,factory,holder),code_contract=CONTRACT)
                except ProtocolError as exc:
                    result=dict(key=item['key'],status='invalid',prediction=None,reason=str(exc))
                finally:
                    if holder: holder[0].close()
                artifact(root,'results',item['key'],m['plan_id'],result)
            if artifact(root,'scores',item['key'],m['plan_id']) is None:
                evaluation=None
                if result['status']=='completed':
                    from src.humaneval_data import evaluator_tasks
                    tasks=evaluator_tasks(prepared,'validation')
                    if tasks[item['item_id']]['prompt']!=item['question']:
                        raise ValueError('Scaffold mismatch.')
                    evaluation=evaluator.evaluate(tasks[item['item_id']],result['prediction'])
                    if evaluation['passed'] is None:
                        raise RuntimeError('Evaluator infrastructure failure; generation retained.')
                artifact(root,'scores',item['key'],m['plan_id'],dict(result_sha256=object_hash(result),
                    correct=bool(evaluation and evaluation['passed']),evaluation=evaluation))
        state=coordinator.ledger.inspect()
        report=dict(plan_id=m['plan_id'],phase='validation',questions=len(items),
            scores=[artifact(root,'scores',i['key'],m['plan_id']) for i in items],
            calls=state['physical_calls'],cost_nano_usd=state['known_cost_nano_usd'],
            held_nano_usd=state['reserved_exposure_nano_usd'],journal_sha256=digest(root/'calls.jsonl'))
        publish(root/'review.json',report)
        print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
