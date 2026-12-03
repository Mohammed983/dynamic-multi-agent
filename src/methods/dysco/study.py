"""Plan-bound study operations; only authorized run constructs a live provider."""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
import shutil
import time
import uuid

from ...arithmetic_data import ROOT, digest, object_hash
from ...evaluation import exact_match, option_exact_match
from ...method_protocol import TaskView, MethodCompletion
from ...paired_execution import publish, read_json, writer
from . import VARIANT
from .execution import Backend, Caller, artifact, inspect_ledger
from .parsing import ProtocolError
from .plan import check
from .policy import Policy
from .runner import execute, SUPPORTED


def authorize(plan_path, output, *, funding_confirmed=False, stage='smoke', smoke_reviewed=False):
    plan, _, _ = check(plan_path)
    if stage not in {'smoke', 'remaining'} or not funding_confirmed or (stage == 'remaining' and not smoke_reviewed):
        raise ValueError('Confirm funding/model access and, for remaining, review the smoke evidence first.')
    now = datetime.now(timezone.utc)
    receipt = dict(variant=VARIANT, plan_id=plan['plan_id'], stage=stage,
                   model=plan['generation']['model'], budget_nano_usd=plan['budget_nano_usd'],
                   maximum_calls=plan['smoke_maximum_calls'] if stage == 'smoke' else plan['maximum_calls'],
                   funding_confirmed=True, smoke_reviewed=smoke_reviewed,
                   created_at=now.isoformat(), expires_at=(now+timedelta(hours=1)).isoformat())
    publish(output, receipt)
    return receipt


def _authorization(path, plan, stage):
    if path is None:
        raise ValueError('A fresh plan-bound funding authorization is required before live dispatch.')
    row = read_json(path)
    maximum = plan['smoke_maximum_calls'] if stage == 'smoke' else plan['maximum_calls']
    now = datetime.now(timezone.utc)
    created, expires = datetime.fromisoformat(row['created_at']), datetime.fromisoformat(row['expires_at'])
    if (row.get('plan_id') != plan['plan_id'] or row.get('variant') != VARIANT or row.get('stage') != stage or
            row.get('model') != plan['generation']['model'] or row.get('budget_nano_usd') != plan['budget_nano_usd'] or
            row.get('maximum_calls') != maximum or row.get('funding_confirmed') is not True or
            (stage == 'remaining' and row.get('smoke_reviewed') is not True) or
            not created <= now < expires or expires-created > timedelta(hours=1)):
        raise ValueError('Expired or incompatible DySCo authorization.')
    return row


def _binding(root, plan, *, simulated=None):
    row = read_json(Path(root)/'execution.json')
    if (set(row) != {'schema', 'variant', 'plan_id', 'simulated'} or row['schema'] != 1 or
            row['variant'] != VARIANT or row['plan_id'] != plan['plan_id'] or type(row['simulated']) is not bool or
            (simulated is not None and row['simulated'] != simulated)):
        raise ValueError('Incompatible DySCo execution identity.')
    return row


def _key():
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not key:
        raise ValueError('OPENAI_API_KEY is required in the process environment; no provider initialized.')
    return key


def _live_backend(plan, authorization, stage):
    _authorization(authorization, plan, stage)
    if datetime.now(timezone.utc).date() >= date(2027, 1, 14):
        raise ValueError('Saved snapshot shutdown guard reached; no model fallback.')
    cfg = plan['generation']
    return Backend(api_key=_key(), **{k: cfg[k] for k in ('model', 'max_output_tokens', 'temperature', 'timeout')})


def run(plan_path, root, *, stage='smoke', authorization=None, resume=False, restart_slots=(),
        fixture_backend=None):
    plan, items, _ = check(plan_path)
    if stage not in {'smoke', 'remaining'}:
        raise ValueError('Unknown DySCo stage.')
    if len(set(restart_slots)) != len(restart_slots):
        raise ValueError('Duplicate restart slots.')
    simulated = fixture_backend is not None
    if simulated and getattr(fixture_backend, 'simulated', None) is not True:
        raise ValueError('Fixture execution requires an explicitly simulated backend.')
    root, plan_path = Path(root).resolve(), Path(plan_path).resolve()
    if root == plan_path or root in plan_path.parents or plan_path in root.parents:
        raise ValueError('Plan/run destinations must be separate and non-nested.')
    targets = plan['smoke_keys'] if stage == 'smoke' else [k for k in plan['supported_keys'] if k not in plan['smoke_keys']]
    if root.exists():
        if not resume:
            raise ValueError('Run exists; explicit --resume required.')
        _binding(root, plan, simulated=simulated)
        frozen, _, _ = check(root/'plan')
        if frozen != plan:
            raise ValueError('Run plan differs from selected plan.')
        pending = [k for k in targets if artifact(root, 'results', k, plan['plan_id']) is None]
    else:
        if resume or stage != 'smoke':
            raise ValueError('A new run must start with smoke without --resume.')
        pending = targets
    if pending and not simulated:
        _authorization(authorization, plan, stage)  # Before creating artifacts or reading a key.
    with writer(root):
        if not (root/'execution.json').exists():
            shutil.copytree(plan_path, root/'plan')
            publish(root/'execution.json', dict(schema=1, variant=VARIANT, plan_id=plan['plan_id'], simulated=simulated))
        _binding(root, plan, simulated=simulated)
        if stage == 'remaining':
            for key in plan['smoke_keys']:
                result = artifact(root, 'results', key, plan['plan_id'])
                scored = artifact(root, 'scores', key, plan['plan_id'])
                if result is None or scored is None:
                    raise ValueError('Complete and score the fixed smoke before remaining execution.')
        _, state = inspect_ledger(root, plan, simulated=simulated)
        failures = {s for s in state['failed_slots'] if any(s.startswith(k+'/round/') for k in pending)}
        if set(restart_slots) != failures:
            raise ValueError('Explicit restart slots must exactly match known failures in this stage.')
        stage_key = root/'stages'/f'{stage}.json'
        if not stage_key.exists():
            publish(stage_key, dict(plan_id=plan['plan_id'], started_at=time.time()))
        start = read_json(stage_key)
        if set(start) != {'plan_id', 'started_at'} or start['plan_id'] != plan['plan_id']:
            raise ValueError('Invalid stage timing binding.')
        deadline = start['started_at']+plan['smoke_deadline_seconds'] if stage == 'smoke' and not simulated else None
        factory = (lambda: fixture_backend) if simulated else lambda: _live_backend(plan, authorization, stage)
        caller = Caller(root, plan, factory, simulated=simulated,
                        call_limit=plan['smoke_maximum_calls'] if stage == 'smoke' else plan['maximum_calls'],
                        restart_slots=restart_slots, deadline=deadline)
        policy = Policy(**plan['policy'])
        session_id = uuid.uuid4().hex
        session_start = time.time()
        artifact(root, 'sessions', session_id, plan['plan_id'],
                 dict(stage=stage, started_at=session_start, simulated=simulated))
        try:
            # Preserve unsupported cohort members explicitly without constructing a provider.
            for item in items:
                if item['benchmark'] not in SUPPORTED:
                    result = execute(TaskView.from_item(item), policy, caller.call)
                    artifact(root, 'results', item['key'], plan['plan_id'], result)
            for item in items:
                if item['key'] not in pending:
                    continue
                task = TaskView.from_item(item)
                try:
                    result = execute(task, policy, caller.call, checkpoint=caller.checkpoint)
                except ProtocolError as exc:
                    # Returned malformed/truncated content is a terminal outcome, not retry permission.
                    result = dict(variant=VARIANT, key=task.key, status='invalid', prediction=None,
                                  reason=str(exc), completed_rounds=None, trace=[])
                result['call_slots'] = sorted(s for s in caller.ledger.inspect()['responses']
                                               if s.startswith(task.key+'/round/'))
                artifact(root, 'results', task.key, plan['plan_id'], result)
        finally:
            try:
                caller.close()
            finally:
                artifact(root, 'session_ends', session_id, plan['plan_id'],
                         dict(ended_at=time.time(), elapsed_seconds=time.time()-session_start))
        _score_locked(root, plan, items)
        artifact(root, 'stage_completions', stage, plan['plan_id'],
                 artifact(root, 'stage_completions', stage, plan['plan_id']) or
                 dict(completed_at=time.time(), started_at=start['started_at']))
    return report(root)


def _score_locked(root, plan, items):
    # Labels are loaded only in the offline scoring path and never passed to execute/caller.
    if digest(ROOT/'src/evaluation.py') != plan['source']['src/evaluation.py']:
        raise ValueError('Frozen evaluator implementation changed; preserve outcomes before rescoring.')
    _, _, references = check(Path(root)/'plan', current=False)
    for item in items:
        key = item['key']
        result = artifact(root, 'results', key, plan['plan_id'])
        if result is None or result['status'] == 'unsupported_method':
            continue
        prediction = result['prediction']
        correct = (exact_match(prediction, references[key]) if item['answer_format'] == 'numeric' else
                   option_exact_match(prediction, references[key], option_labels=item['option_labels']))
        artifact(root, 'scores', key, plan['plan_id'], dict(key=key, result_sha256=object_hash(result),
                 evaluator_sha256=plan['source']['src/evaluation.py'], correct=correct))


def score(root):
    plan, items, _ = check(Path(root)/'plan', current=False)
    _binding(root, plan)
    with writer(root):
        _score_locked(root, plan, items)
    return report(root)


def report(root):
    from .reporting import acceptance
    result = _report(root)
    result['acceptance'] = acceptance(root, result)
    return result


def _report(root):
    root = Path(root)
    plan, items, _ = check(root/'plan', current=False)
    binding = _binding(root, plan)
    ledger, state = inspect_ledger(root, plan, simulated=binding['simulated'])
    results, scores = {}, {}
    for item in items:
        key = item['key']
        result = artifact(root, 'results', key, plan['plan_id'])
        value = artifact(root, 'scores', key, plan['plan_id'])
        if result is not None:
            if result.get('key') != key or result.get('variant') != VARIANT or result.get('status') not in {
                    'completed', 'unresolved', 'invalid', 'unsupported_method'}:
                raise ValueError('Invalid result identity/status.')
            slots = result.get('call_slots', [])
            expected = sorted(s for s in state['responses'] if s.startswith(key+'/round/'))
            if result['status'] == 'unsupported_method':
                if expected or item['benchmark'] in SUPPORTED or result['prediction'] is not None:
                    raise ValueError('Unsupported outcome contains generation evidence.')
            elif slots != expected or not slots:
                raise ValueError('Final outcome lacks exact committed call evidence.')
            results[key] = result
        if value is not None:
            if (result is None or result['status'] == 'unsupported_method' or value.get('key') != key or
                    value.get('result_sha256') != object_hash(result) or type(value.get('correct')) is not bool or
                    value.get('evaluator_sha256') != plan['source']['src/evaluation.py']):
                raise ValueError('Score lacks a matching committed supported outcome.')
            scores[key] = value
    # Reject unexpected slots (including a forged HumanEval dispatch) rather than
    # allowing per-benchmark totals to hide them from reports.
    public_prefixes = [i['key']+'/round/' for i in items if i['benchmark'] in SUPPORTED]
    if any(not any(a['start']['slot'].startswith(prefix) for prefix in public_prefixes)
           for a in state['attempts'].values()):
        raise ValueError('Call journal contains a foreign or unsupported task slot.')
    benchmarks = {}
    for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval'):
        keys = {i['key'] for i in items if i['benchmark'] == name}
        relevant = [a for a in state['attempts'].values()
                    if any(a['start']['slot'].startswith(k+'/round/') for k in keys)]
        physical = sum(a['status'] != 'reserved' for a in relevant)
        known = dict(input_tokens=0, output_tokens=0, total_tokens=0, cached_input_tokens=0)
        cost = held = latency = 0
        for a in relevant:
            outcome = a.get('outcome', {})
            latency += outcome.get('completion', {}).get('latency', 0)
            usage = outcome.get('completion', {}).get('usage') if a['status'] == 'response' else outcome.get('usage')
            if usage is None:
                held += a['start']['reservation']
            else:
                cost += ledger.cost(usage)
                for k in known:
                    known[k] += usage[k]
        applicable = name in SUPPORTED
        nscored = sum(k in scores for k in keys)
        correct = sum(scores[k]['correct'] for k in keys if k in scores)
        statuses = Counter(results[k]['status'] for k in keys if k in results)
        benchmarks[name] = dict(eligible=len(keys), supported=len(keys) if applicable else 0,
            unsupported=0 if applicable else len(keys), missing=len(keys)-len(keys & results.keys()),
            attempted=sum(any(a['start']['slot'].startswith(k+'/round/') and a['status'] != 'reserved'
                              for a in relevant) for k in keys), outcomes=dict(statuses), scored=nscored,
            correct=correct, accuracy=correct/nscored if nscored else None,
            accuracy_denominator='scored_supported_outcomes', provisional=nscored != len(keys) if applicable else False,
            correct_bounds_on_supported_cohort=[correct, correct+len(keys)-nscored] if applicable else None,
            physical_api_calls=0 if binding['simulated'] else physical,
            simulated_dispatches=physical if binding['simulated'] else 0,
            known_tokens=known, known_cost_nano_usd=cost, held_reservation_nano_usd=held,
            provider_latency_sum_seconds=latency,
            failed_calls=sum(a['status'] == 'failed' for a in relevant),
            ambiguous_calls=sum(a['status'] == 'dispatched' for a in relevant))
    sessions = []
    for path in sorted((root/'sessions').glob('*.json')):
        row = read_json(path)
        session = artifact(root, 'sessions', row['key'], plan['plan_id'])
        end = artifact(root, 'session_ends', row['key'], plan['plan_id'])
        sessions.append(dict(**session, ending=end))
    return dict(variant=VARIANT, plan_id=plan['plan_id'], simulated=binding['simulated'], reproduction=False,
                model=plan['generation']['model'], benchmarks=benchmarks,
                physical_api_calls=0 if binding['simulated'] else state['physical_calls'],
                simulated_dispatches=state['physical_calls'] if binding['simulated'] else 0,
                known_tokens=state['known_tokens'], known_cost_nano_usd=state['known_cost_nano_usd'],
                cost_kind='synthetic_estimate' if binding['simulated'] else 'provider_tokens_at_frozen_rates',
                held_reservation_nano_usd=state['reserved_exposure_nano_usd'],
                unknown_usage_attempts=state['unknown_usage_attempts'], failed_slots=state['failed_slots'],
                unresolved_slots=state['unresolved_slots'], model_mismatches=state['model_mismatches'],
                bound_violations=state['bound_violations'],
                timing=dict(execution='sequential_with_synchronous_round_barriers', sessions=sessions,
                            active_session_seconds=sum(s['ending']['elapsed_seconds'] for s in sessions if s['ending']),
                            unclosed_sessions=sum(s['ending'] is None for s in sessions),
                            provider_latency_sum_seconds=sum(b['provider_latency_sum_seconds'] for b in benchmarks.values()),
                            interpretation='Session time includes routing and pacing; provider latency is separate. '
                                           'Stage span may include resume downtime. No inferred parallel speedup.'),
                caveats=['Paper-guided adaptation; no official-code parity or reported-result reproduction.',
                         'HumanEval unsupported; no pooled 282-question accuracy.',
                         'Accuracy is conditional on scored outcomes; coverage and correctness bounds are separate.'])


class ConsensusFixture:
    """Synthetic constant answers, never selected using references; for wiring checks only."""
    simulated = True

    def __init__(self):
        self.last_response = None

    def generate_request(self, request):
        text = request.messages[0]['content']
        answer = 'A' if 'uppercase option letter' in text else '6'
        if 'Agreement: <' in text:
            output = 'Agreement: agree\nKey Reason: Fixture check.\nPossible Issue: None\nSuggested Revision: None'
        elif 'Decision: <' in text:
            output = (f'Decision: keep\nNew Final Answer: {answer}\nRevision Reason: Fixture unchanged.'
                      '\nAdopted Feedback: None\nNew Confidence: 0.8')
        elif 'Score: <' in text:
            output = 'Score: 1\nRationale: Synthetic fixture score.'
        else:
            output = f'Final Answer: {answer}\nKey Reasoning: Synthetic fixture reasoning.\nConfidence: 0.8'
        input_tokens, output_tokens = len(text.split()), len(output.split())
        usage = dict(input_tokens=input_tokens, output_tokens=output_tokens,
                     total_tokens=input_tokens+output_tokens, cached_input_tokens=0)
        return MethodCompletion(output, usage, 'gpt-4o-mini-2024-07-18', None, 'stop', False, None, 0.0)
