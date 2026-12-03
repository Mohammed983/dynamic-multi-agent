"""Bounded supplemental development coverage; never resumes an interrupted item.

Old ledgers remain immutable and their entire held exposure remains budgeted.
This command selects previously unattempted historical development questions,
not final-test questions, and binds the selection and launcher before dispatch.
"""
import argparse
import json
import os
from pathlib import Path
import shutil

from src import single_agent_poc as poc
from src.code_evaluator import preflight
from src.method_protocol import TaskView
from src.methods.dytopo import plan, study
from src.methods.dytopo.encoder import MiniLMEncoder
from src.methods.dytopo.execution import Backend, Caller
from src.methods.dytopo.orchestrator import run_task
from src.methods.dytopo.schemas import roles
from src.paired_execution import publish, read_json, writer


def select(items, completed, attempts, target=10):
    """Use frozen order and execution status only; never inspect scores/labels."""
    attempted = {a['start']['slot'].split('/round/')[0] for a in attempts.values()}
    counts = {name: sum(i['key'] in completed for i in items if i['benchmark'] == name)
              for name in poc.NAMES}
    selected = []
    for item in items:
        name, key = item['benchmark'], item['key']
        if counts[name] < target and key not in attempted and key not in completed:
            selected.append(key)
            counts[name] += 1
    if any(count < target for count in counts.values()):
        raise ValueError('Not enough unattempted development questions for target coverage.')
    return selected


def prior_state(root):
    root = Path(root)
    if (root / 'writer.lock').exists():
        raise ValueError('Prior run has a writer lock; do not run concurrently.')
    # Historical evidence is inspected under its original hashes; never execute
    # or rewrite its manifest using the newer shared sources.
    p, items, _ = plan.check(root / 'plan', current=False)
    state = Caller(root, p, call_limit=p['nominal_call_cap']).ledger.inspect()
    # Preserve pre-dispatch holds. Never route around ambiguous physical sends.
    if (state['unknown_usage_attempts'] or state['bound_violations'] or state['model_errors']
            or any(a['status'] == 'dispatched' for a in state['attempts'].values())):
        raise ValueError('Prior run has unresolved physical dispatch/accounting evidence.')
    completed = study._artifacts(root, 'results', p)
    return p, items, state, completed


def prepare(prior, output, *, target=10, budget='0.50'):
    prior, output = Path(prior).resolve(), Path(output).resolve()
    old, items, state, completed = prior_state(prior)
    keys = select(items, completed, state['attempts'], target)
    extra = poc.money(budget)
    if extra <= 0 or state['known_cost_nano_usd'] + state['reserved_exposure_nano_usd'] + extra > old['budget_nano_usd']:
        raise ValueError('Supplemental budget plus prior cost/holds exceeds approved total.')
    output.mkdir(parents=True, exist_ok=False)
    plan.prepare(plan.ROOT / 'configs/dytopo.yaml', output / 'plan', budget)
    p, _, _ = plan.check(output / 'plan')
    if any(p[k] != old[k] for k in ('config', 'generation', 'encoder', 'versions', 'cohort_plan_id')):
        raise ValueError('Supplemental execution must preserve the reviewed method/settings.')
    chosen = [i for i in items if i['key'] in keys]
    scope = dict(schema_version=1, purpose='supplemental_development_operational_validation',
                 plan_id=p['plan_id'], prior_run=str(prior), prior_plan_id=old['plan_id'],
                 prior_journal_sha256=poc.digest(prior / 'calls.jsonl'),
                 prior_result_hashes={k:poc.object_hash(v) for k,v in completed.items()},
                 prior_source_sha256=old['source_sha256'], source_sha256=p['source_sha256'],
                 source_policy='separate fresh-source development evidence; no historical generation resumed',
                 prior_known_cost_nano_usd=state['known_cost_nano_usd'],
                 prior_held_exposure_nano_usd=state['reserved_exposure_nano_usd'],
                 approved_total_nano_usd=old['budget_nano_usd'], target_per_benchmark=target,
                 keys=keys, call_cap=sum((len(roles(TaskView.from_item(i)))+1)*p['config']['rounds'] for i in chosen),
                 launcher_sha256=poc.digest(Path(__file__)), selection='frozen cohort order; previously unattempted only; no score-based selection')
    scope['scope_id'] = poc.object_hash(scope)
    publish(output / 'scope.json', scope)
    return scope


def check(root):
    root = Path(root)
    scope = read_json(root / 'scope.json')
    if poc.object_hash({k:v for k,v in scope.items() if k != 'scope_id'}) != scope['scope_id']:
        raise ValueError('Invalid supplemental scope identity.')
    if scope['launcher_sha256'] != poc.digest(Path(__file__)):
        raise ValueError('Launcher changed; prepare a fresh scope.')
    p, items, _ = plan.check(root / 'plan')
    old, previous, state, completed = prior_state(scope['prior_run'])
    if (p['plan_id'] != scope['plan_id'] or old['plan_id'] != scope['prior_plan_id']
            or p['source_sha256'] != scope['source_sha256'] or old['source_sha256'] != scope['prior_source_sha256']
            or poc.digest(Path(scope['prior_run'])/'calls.jsonl') != scope['prior_journal_sha256']
            or {k:poc.object_hash(v) for k,v in completed.items()} != scope['prior_result_hashes']
            or select(previous, completed, state['attempts'], scope['target_per_benchmark']) != scope['keys']):
        raise ValueError('Prior evidence or frozen supplemental selection changed.')
    if (state['known_cost_nano_usd'] != scope['prior_known_cost_nano_usd']
            or state['reserved_exposure_nano_usd'] != scope['prior_held_exposure_nano_usd']
            or old['budget_nano_usd'] != scope['approved_total_nano_usd']
            or state['known_cost_nano_usd'] + state['reserved_exposure_nano_usd'] + p['budget_nano_usd'] > old['budget_nano_usd']):
        raise ValueError('Combined budget exposure changed.')
    return p, items, scope


def run(root, *, funding_confirmed=False, backend_factory=None, encoder_factory=None):
    root = Path(root)
    p, items, scope = check(root)
    if not funding_confirmed:
        raise ValueError('Explicit funding confirmation required.')
    approval = dict(scope_id=scope['scope_id'], plan_id=p['plan_id'], stage='supplemental_development',
                    budget_nano_usd=p['budget_nano_usd'], approved=True)
    receipt = root/'supplemental_approval.json'
    if receipt.exists():
        if read_json(receipt) != approval:
            raise ValueError('Authorization mismatch.')
    else:
        publish(receipt, approval)
        receipt.chmod(0o600)
    output = root/'run'
    with writer(output):
        if not (output/'execution.json').exists():
            shutil.copytree(root/'plan', output/'plan')
            publish(output/'execution.json', dict(schema_version=1, plan_id=p['plan_id']))
        done = study._artifacts(output, 'results', p)
        if not set(done) <= set(scope['keys']):
            raise ValueError('Unselected supplemental output.')
        pending = [i for i in items if i['key'] in scope['keys'] and i['key'] not in done]
        if not pending:
            return study.report(output)
        if any(v['status']=='invalid_protocol' for v in done.values()):
            raise ValueError('Committed protocol failure blocks further dispatch.')
        caller = Caller(output, p, call_limit=scope['call_cap'])
        s = caller.ledger.inspect()
        if (s['unknown_usage_attempts'] or s['bound_violations'] or s['model_errors']
                or any(a['status'] in {'reserved','dispatched'} for a in s['attempts'].values())):
            raise ValueError('Unresolved supplemental stage; no provider constructed.')
        if any(i['answer_format']=='code' for i in pending):
            preflight(p['evaluator'])
        encoder = (encoder_factory or MiniLMEncoder)(p['config']['encoder_path'], p['encoder'])
        backend = (backend_factory or Backend)(api_key=os.environ.get('OPENAI_API_KEY',''),
                    **{k:p['generation'][k] for k in ('model','temperature','max_output_tokens','timeout')})
        caller.backend = backend
        try:
            for item in pending:
                check(root)  # Recheck immutable prior evidence and shared budget before each item.
                task = TaskView.from_item(item)
                cfg = p['config']
                result = run_task(task, caller, encoder, rounds=cfg['rounds'], threshold=cfg['threshold'],
                                  max_in_degree=cfg['max_in_degree'], early_stop=cfg['early_stop'], checkpoint=caller.checkpoint)
                caller.result(task,result)
                if result['status']=='invalid_protocol':
                    raise RuntimeError('Protocol failure committed; no automatic replacements.')
        finally:
            backend.close()
    return study.report(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=['prepare','check','run','score'])
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--prior-run',type=Path)
    cli.add_argument('--funding-confirmed',action='store_true')
    args=cli.parse_args()
    if args.command=='prepare':
        result=prepare(args.prior_run,args.output)
    elif args.command=='check':
        result=check(args.output)[2]
    elif args.command=='run':
        result=run(args.output,funding_confirmed=args.funding_confirmed)
    else:
        check(args.output)
        result=study.score(args.output/'plan',args.output/'run')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
