"""Plan-bound authorize/run/resume/score/report operations for DyTopo."""
from collections import Counter
import hashlib
import os
from pathlib import Path
import shutil

from ... import single_agent_poc as poc
from ...code_evaluator import ContainerEvaluator, preflight
from ...humaneval_data import evaluator_tasks
from ...method_protocol import TaskView
from ...paired_execution import publish, read_json, writer
from ...evaluation import exact_match, option_exact_match
from .encoder import MiniLMEncoder
from .execution import Backend, Caller
from .orchestrator import run_task
from .plan import check, summary


def _artifacts(root, name, plan):
    results = {}
    for path in sorted((Path(root) / name).glob('*.json')):
        value = read_json(path)
        if (value['binding']['plan_id'] != plan['plan_id'] or
                value['sha256'] != poc.object_hash(value['output']) or
                path.stem != poc.object_hash(value['binding'])):
            raise ValueError('Invalid committed method artifact.')
        key = value['binding']['inputs']['key']
        if key in results:
            raise ValueError('Duplicate committed item artifact.')
        results[key] = value['output']
    return results


def report(root, *, current=False):
    root = Path(root)
    plan, items, refs = check(root / 'plan', current=current)
    binding = read_json(root / 'execution.json')
    expected = dict(plan_id=plan['plan_id'], schema_version=1)
    if binding.get('scope') == 'poster':
        expected['scope'] = 'poster'
    if binding != expected:
        raise ValueError('Run/plan binding mismatch.')
    caller = Caller(root, plan, call_limit=plan['nominal_call_cap'])
    state = caller.ledger.inspect()
    results, scores = _artifacts(root, 'results', plan), _artifacts(root, 'scores', plan)
    by_key = {i['key']: i for i in items}
    if not set(results) <= set(by_key) or not set(scores) <= set(results):
        raise ValueError('Unknown or uncommitted score/result identity.')
    for key, score in scores.items():
        if score['result_sha256'] != poc.object_hash(results[key]):
            raise ValueError('Score bound to a different final result.')
        item, result = by_key[key], results[key]
        if result['task'] != vars(TaskView.from_item(item)) or type(score.get('correct')) is not bool:
            raise ValueError('Score/result task binding mismatch.')
        if item['answer_format'] != 'code':
            expected = (exact_match(result['prediction'], refs[key]) if item['answer_format'] == 'numeric' else
                        option_exact_match(result['prediction'], refs[key], option_labels=item['option_labels']))
            if score['correct'] is not expected:
                raise ValueError('Score differs from the frozen benchmark evaluator.')
        elif result['status'] == 'valid':
            evaluation = score.get('evaluation') or {}
            program_hash = hashlib.sha256((item['question'] + result['prediction']).encode()).hexdigest()
            if (evaluation.get('passed') is not score['correct'] or evaluation.get('task_id') != refs[key] or
                    evaluation.get('program_sha256') != program_hash or
                    evaluation.get('environment', {}).get('evaluator_source_sha256') != plan['evaluator_source_sha256'] or
                    evaluation.get('environment', {}).get('settings') != plan['evaluator']):
                raise ValueError('HumanEval score lacks bound program/evaluator evidence.')
        elif score['correct']:
            raise ValueError('Invalid final program cannot be correct.')
    benchmarks = {}
    for name in poc.NAMES:
        keys = [i['key'] for i in items if i['benchmark'] == name]
        done = [k for k in keys if k in results]
        scored = [k for k in keys if k in scores]
        correct = sum(scores[k]['correct'] for k in scored)
        attempts = [a for a in state['attempts'].values() if a['start']['slot'].split('/round/')[0] in keys]
        known_tokens = dict.fromkeys(state['known_tokens'], 0)
        cost, physical, unknown = 0, 0, 0
        for attempt in attempts:
            physical += attempt['status'] != 'reserved'
            outcome = attempt.get('outcome', {})
            usage = outcome.get('completion', {}).get('usage') if attempt['status'] == 'response' else outcome.get('usage')
            if usage is None:
                unknown += attempt['status'] != 'reserved'
            else:
                cost += caller.ledger.cost(usage)
                for field in known_tokens:
                    known_tokens[field] += usage[field]
        benchmarks[name] = dict(planned=len(keys), completed=len(done), scored=len(scored), correct=correct,
                                accuracy=correct / len(keys), completed_accuracy=correct / len(scored) if scored else None,
                                wilson=poc._wilson(correct, len(keys)), provisional=len(scored) != len(keys),
                                invalid=sum(results[k]['status'] != 'valid' for k in done),
                                statuses=dict(Counter(results[k]['status'] for k in done)),
                                stop_reasons=dict(Counter(results[k]['stop_reason'] for k in done)),
                                executed_rounds=sum(results[k]['rounds'] for k in done),
                                induced_edges=sum(len(r['edges']) for k in done for r in results[k]['trace']),
                                physical_calls=physical, unknown_usage_attempts=unknown,
                                known_tokens=known_tokens, known_cost_nano_usd=cost,
                                support='paper_task_family_continuation_adaptation' if name == 'humaneval' else 'unvalidated_transfer')
        if plan.get('evaluation_split') == 'test':
            benchmarks[name].update(missing=len(keys)-len(scored), unsupported=0,
                accuracy_lower_bound=correct/len(keys),
                accuracy_upper_bound=(correct+len(keys)-len(scored))/len(keys))
    smoke = plan['smoke_keys']
    smoke_ready = (all(k in scores for k in smoke) and
                   sum(results[k]['status'] != 'valid' for k in smoke if k in results) <= 1 and
                   not any(results[k]['status'] == 'invalid_protocol' for k in smoke if k in results) and
                   not state['unknown_usage_attempts'] and not state['bound_violations'])
    routed = any(r['inboxes'] and any(r['inboxes']) and r['deliveries_consumed']
                 for key in smoke if key in results for r in results[key]['trace'])
    local_batches, local_texts, local_seconds = 0, 0, 0.
    for path in (root / 'local').glob('*.json'):
        artifact = read_json(path)
        if (artifact['binding']['plan_id'] != plan['plan_id'] or
                path.stem != poc.object_hash(artifact['binding']) or
                artifact['sha256'] != poc.object_hash(artifact['output'])):
            raise ValueError('Invalid local embedding evidence.')
        local_batches += 1
        local_texts += len(artifact['binding']['inputs']['texts'])
        local_seconds += artifact['local_compute_seconds']
    result = dict(**summary(plan), physical_calls=state['physical_calls'], known_tokens=state['known_tokens'],
                known_cost_nano_usd=state['known_cost_nano_usd'],
                known_cost_usd=poc.dollars(state['known_cost_nano_usd']),
                reserved_exposure_nano_usd=state['reserved_exposure_nano_usd'],
                unknown_usage_attempts=state['unknown_usage_attempts'], bound_violations=state['bound_violations'],
                benchmarks=benchmarks, smoke_ready=smoke_ready, smoke_has_cross_round_delivery=routed,
                local_encoder=dict(batches=local_batches, descriptor_texts=local_texts,
                                   compute_seconds=local_seconds, api_calls=0),
                official_parity='unavailable',
                caveats=['No pooled six-benchmark headline accuracy.',
                         'Missing outcomes remain in intended-cohort denominators; provisional until scored.',
                         'MiniLM local compute is separate from provider tokens and API calls.',
                         'Manager completion is not benchmark correctness.'])
    if plan.get('evaluation_split') == 'test':
        result.update(study=plan['study'], evaluation_split='test', smoke_ready=None,
                      complete=all(b['scored']==b['planned'] for b in benchmarks.values()),
                      policies=plan['policies'])
    return result


def _smoke_identity(root, plan):
    results, scores = _artifacts(root, 'results', plan), _artifacts(root, 'scores', plan)
    return poc.object_hash(dict(plan_id=plan['plan_id'],
                                results={key: poc.object_hash(results[key]) for key in plan['smoke_keys']},
                                scores={key: scores[key] for key in plan['smoke_keys']}))


def authorize(plan_path, output, *, funding_confirmed=False, stage='smoke', run_output=None):
    plan, _, _ = check(plan_path)
    if plan.get('evaluation_split') == 'test':
        raise ValueError('Use the separate dytopo_final authorization lifecycle for test plans.')
    if stage not in {'smoke', 'remaining'} or funding_confirmed is not True:
        raise ValueError('A fresh plan-bound funded authorization is required.')
    smoke_hash = None
    if stage == 'remaining':
        if run_output is None:
            raise ValueError('Supply the scored smoke output for remaining-stage review.')
        smoke = report(run_output, current=True)
        if smoke['plan_id'] != plan['plan_id'] or not smoke['smoke_ready']:
            raise ValueError('All 12 smoke items must pass the scoring/protocol/accounting gate.')
        # If no live edge was consumed, the offline trace tests remain the mechanics evidence.
        # Do not silently add more live questions to find an edge.
        smoke_hash = _smoke_identity(run_output, plan)
    output = Path(output)
    if not output.name.endswith('_approval.json'):
        raise ValueError('Use an ignored filename ending in _approval.json.')
    receipt = dict(schema_version=1, method='dytopo', plan_id=plan['plan_id'], approved=True,
                   funding_confirmed=True, stage=stage, budget_nano_usd=plan['budget_nano_usd'],
                   model=plan['generation']['model'], smoke_report_sha256=smoke_hash)
    publish(output, receipt)
    output.chmod(0o600)
    return dict(authorization_file=str(output), provider_calls_made=0, stage=stage, plan_id=plan['plan_id'])


def _authorization(path, plan, stage):
    if path is None:
        raise ValueError('No funding authorization supplied; no client created.')
    value = read_json(path)
    expected = dict(schema_version=1, method='dytopo', plan_id=plan['plan_id'], approved=True,
                    funding_confirmed=True, stage=stage, budget_nano_usd=plan['budget_nano_usd'],
                    model=plan['generation']['model'])
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError('Funding receipt does not match this DyTopo plan/stage.')
    return value


def run(plan_path, root, *, stage='smoke', authorization_file=None, resume=False,
        backend_factory=None, encoder_factory=None, retry_slots=()):
    plan, items, _ = check(plan_path)
    if plan.get('evaluation_split') == 'test':
        raise ValueError('Use the separate dytopo_final execution lifecycle for test plans.')
    if stage not in {'smoke', 'remaining'}:
        raise ValueError('Select smoke or remaining stage.')
    receipt = _authorization(authorization_file, plan, stage)
    root = Path(root)
    with writer(root):
        binding = dict(plan_id=plan['plan_id'], schema_version=1)
        if (root / 'execution.json').exists():
            if not resume or read_json(root / 'execution.json') != binding:
                raise ValueError('Existing output requires matching plan and explicit resume.')
            check(root / 'plan')
        else:
            if resume or any(p.name != 'writer.lock' for p in root.iterdir()):
                raise ValueError('New output required; preserve partial evidence.')
            shutil.copytree(plan_path, root / 'plan')
            publish(root / 'execution.json', binding)
        if stage == 'remaining':
            smoke = report(root, current=True)
            if (not smoke['smoke_ready'] or
                    receipt.get('smoke_report_sha256') != _smoke_identity(root, plan)):
                raise ValueError('Remaining stage requires a scored smoke review.')
        keys = set(plan['smoke_keys'])
        selected = [i for i in items if (i['key'] in keys) == (stage == 'smoke')]
        done = _artifacts(root, 'results', plan)
        pending = [i for i in selected if i['key'] not in done]
        if not pending:
            return report(root)
        # Validate durable exposure before constructing a provider or local model.
        caller = Caller(root, plan, call_limit=plan['smoke_call_cap'] if stage == 'smoke' else plan['nominal_call_cap'],
                        retry_slots=retry_slots)
        state = caller.ledger.inspect()
        if state['unknown_usage_attempts'] or state['bound_violations']:
            raise RuntimeError('Unresolved prior billing/token bounds; no provider created.')
        for slot in retry_slots:
            attempt = state['attempts'].get(state['latest'].get(slot), {})
            if (not resume or attempt.get('status') != 'failed' or
                    slot.split('/round/')[0] not in {i['key'] for i in pending}):
                raise ValueError('Explicit retry must name a failed stage of a pending selected item.')
        if any(i['answer_format'] == 'code' for i in pending):
            preflight(plan['evaluator'])
        encoder = (encoder_factory or MiniLMEncoder)(plan['config']['encoder_path'], plan['encoder'])
        generation = {k: plan['generation'][k] for k in ('model', 'temperature', 'max_output_tokens', 'timeout')}
        backend = (backend_factory or Backend)(api_key=os.environ.get('OPENAI_API_KEY', ''), **generation)
        caller.backend = backend
        try:
            for item in pending:
                task = TaskView.from_item(item)
                cfg = plan['config']
                result = run_task(task, caller, encoder, rounds=cfg['rounds'], threshold=cfg['threshold'],
                                  max_in_degree=cfg['max_in_degree'], early_stop=cfg['early_stop'],
                                  checkpoint=caller.checkpoint)
                caller.result(task, result)
                if result['status'] == 'invalid_protocol':
                    raise RuntimeError('DyTopo protocol failure committed; smoke/study stopped.')
        finally:
            backend.close()
    return report(root)


def score(plan_path, root):
    plan, items, refs = check(plan_path)
    root = Path(root)
    with writer(root):
        saved = read_json(root / 'execution.json')
        expected = dict(plan_id=plan['plan_id'], schema_version=1)
        if saved.get('scope') == 'poster':
            expected['scope'] = 'poster'
        if saved != expected:
            raise ValueError('Score/run plan mismatch.')
        results, scores = _artifacts(root, 'results', plan), _artifacts(root, 'scores', plan)
        evaluator, tasks = None, None
        for item in items:
            key = item['key']
            if key not in results or key in scores:
                continue
            result = results[key]
            prediction, detail = result['prediction'], None
            if item['answer_format'] == 'code' and result['status'] == 'valid':
                if evaluator is None:
                    evaluator = ContainerEvaluator(plan['evaluator'])
                    tasks = evaluator_tasks(Path(plan['humaneval_prepared']), plan.get('evaluation_split', 'validation'))
                detail = evaluator.evaluate(tasks[refs[key]], prediction)
                if detail.get('passed') is None:
                    raise RuntimeError('HumanEval infrastructure failed; generation preserved, scoring pending.')
                correct = detail['passed']
            elif item['answer_format'] == 'numeric':
                correct = exact_match(prediction, refs[key])
            elif item['answer_format'] == 'option':
                correct = option_exact_match(prediction, refs[key], option_labels=item['option_labels'])
            else:
                correct = False
            artifact = dict(correct=bool(correct), evaluation=detail, result_sha256=poc.object_hash(result))
            Caller(root, plan, call_limit=plan['nominal_call_cap'])._cached('scores', {'key': key}, lambda: artifact)
    return report(root)


def paired_comparison(root, baseline_root):
    """Offline item pairing against the historical POC; no response reuse."""
    root = Path(root)
    plan, items, _ = check(root / 'plan', current=False)
    baseline = poc.inspect_run(baseline_root, current=False)
    if baseline['plan']['plan_id'] != plan['cohort_plan_id']:
        raise ValueError('Baseline does not use the same frozen historical cohort.')
    scores = _artifacts(root, 'scores', plan)
    result = {}
    for name in poc.NAMES:
        keys = [i['key'] for i in items if i['benchmark'] == name]
        paired = [k for k in keys if k in scores and k in baseline['scores']]
        differences = [dict(key=k, dytopo_correct=scores[k]['correct'],
                            baseline_correct=baseline['scores'][k]['correct']) for k in paired]
        ours = sum(d['dytopo_correct'] and not d['baseline_correct'] for d in differences)
        theirs = sum(d['baseline_correct'] and not d['dytopo_correct'] for d in differences)
        result[name] = dict(planned=len(keys), paired=len(paired), dytopo_only_correct=ours,
                            baseline_only_correct=theirs, provisional=len(paired) != len(keys),
                            accuracy_delta_on_paired=(ours - theirs) / len(paired) if paired else None,
                            items=differences)
    return dict(plan_id=plan['plan_id'], baseline_plan_id=baseline['plan']['plan_id'], benchmarks=result,
                caveat='Descriptive paired changes; validation reuse and duplicate groups preclude independent-sample claims.')
