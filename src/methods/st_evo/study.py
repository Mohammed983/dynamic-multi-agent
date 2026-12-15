"""Plan-bound ST-EVO evaluation/training with replay and offline scoring."""
from dataclasses import asdict
from datetime import datetime, timedelta, timezone, date
import json
import math
import os
from pathlib import Path
from time import perf_counter
import torch

from ...arithmetic_data import digest, object_hash
from ...code_evaluator import ContainerEvaluator
from ...execution import read_rows
from ...humaneval_data import evaluator_tasks
from ...method_backend import OpenAIMethodLLM
from ...method_cohort import EXPECTED_MANIFEST
from ...method_execution import Ledger, writer
from ...pilot import append_jsonl
from ...reasoning_modes import parse_response
from ...evaluation import exact_match, option_exact_match
from ... import single_agent_poc as poc
from .artifacts import (vectors, new_scheduler, save_checkpoint, load_checkpoint, tensor_fingerprint)
from .memory import TrajectoryMemory
from .entropy import token_entropies
from .planning import check
from .runtime import execute


def authorize(plan_path, output, *, funding_confirmed=False, stage='smoke', smoke_reviewed=False):
    plan = check(plan_path)[0]
    allowed = {'training'} if plan['phase'] == 'training' else ({'holdout'} if plan['phase'] == 'internal_holdout' else {'smoke', 'poster', 'remaining'})
    if stage not in allowed or not funding_confirmed or (stage == 'remaining' and not smoke_reviewed):
        raise ValueError('Confirm active funding, phase/stage, and smoke review before authorization.')
    if not str(output).endswith('_approval.json'):
        raise ValueError('Use an ignored authorization filename ending in _approval.json.')
    cfg = plan['config']
    count = len(plan['smoke_keys'])*13 if stage == 'smoke' else 120*13 if stage == 'poster' else plan['nominal_calls']
    worst_per_call = ((cfg['context_token_limit']-cfg['max_output_tokens'])*cfg['pricing']['input_nano_usd_per_token'] +
                      cfg['max_output_tokens']*cfg['pricing']['output_nano_usd_per_token'])
    if (count+plan.get('recovery_call_allowance', 0))*worst_per_call > cfg['budget_nano_usd']:
        raise ValueError('Budget is below the conservative authorized-stage call/context bound.')
    if datetime.now(timezone.utc).date() >= date(2027, 1, 14):
        raise ValueError('Frozen model dispatch cutoff reached; no fallback.')
    receipt = dict(schema_version=1, plan_id=plan['plan_id'], phase=plan['phase'], stage=stage,
                   budget_nano_usd=plan['config']['budget_nano_usd'], funding_confirmed=True,
                   smoke_reviewed=smoke_reviewed,
                   expires_at=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())
    poc.write_json(Path(output), receipt)
    return dict(plan_id=plan['plan_id'], stage=stage, authorization_written=True, provider_calls=0)


def _authorization(path, plan, stage):
    if path is None:
        raise ValueError('No ST-EVO access authorization; no provider constructed.')
    receipt = json.loads(Path(path).read_text())
    if (receipt.get('schema_version') != 1 or receipt.get('plan_id') != plan['plan_id'] or
            receipt.get('phase') != plan['phase'] or receipt.get('stage') != stage or
            receipt.get('budget_nano_usd') != plan['config']['budget_nano_usd'] or
            receipt.get('funding_confirmed') is not True or
            (stage == 'remaining' and receipt.get('smoke_reviewed') is not True) or
            datetime.fromisoformat(receipt['expires_at']) <= datetime.now(timezone.utc)):
        raise ValueError('Expired/incompatible ST-EVO authorization.')
    if datetime.now(timezone.utc).date() >= date(2027, 1, 14):
        raise ValueError('Frozen model dispatch cutoff reached; no fallback.')


def _records(root, plan, ledger):
    outcomes, scores = {}, {}
    responses = ledger.inspect()['responses']
    for row in read_rows(Path(root)/'outcomes.jsonl'):
        if (row.get('plan_id') != plan['plan_id'] or row['key'] in outcomes or
                object_hash({k: v for k, v in row.items() if k != 'sha256'}) != row.get('sha256')):
            raise ValueError('Invalid or duplicate ST-EVO outcome.')
        slot = f"{plan['phase']}/{row['key']}/final"
        if plan['phase'] == 'final_test' and row['parsed'].get('status') == 'invalid_intermediate':
            slot = row.get('terminal_slot', '')
            if not slot.startswith(f"final_test/{row['key']}/round/"):
                raise ValueError('Invalid intermediate terminal response binding.')
        final = responses.get(slot)
        if plan['phase'] == 'final_test' and row['parsed'].get('status') == 'invalid_intermediate' and final:
            value = final['completion']
            if value['finish_reason'] == 'stop' and not value['refusal']:
                raise ValueError('Normal response cannot be reclassified as invalid intermediate.')
        if not final or row['final_response_sha256'] != final['sha256']:
            raise ValueError('ST-EVO outcome lacks its committed final response.')
        outcomes[row['key']] = row
    for row in read_rows(Path(root)/'scores.jsonl'):
        if (row.get('plan_id') != plan['plan_id'] or row['key'] in scores or row['key'] not in outcomes or
                row['outcome_sha256'] != outcomes[row['key']]['sha256'] or type(row.get('correct')) is not bool or
                row.get('sha256') != object_hash({k: v for k, v in row.items() if k != 'sha256'})):
            raise ValueError('Invalid or duplicate ST-EVO score binding.')
        scores[row['key']] = row
    return outcomes, scores


def _outcome(root, plan, item, trajectory, ledger, *, parser=None):
    final = trajectory.final
    parsed = (parser(item, final.text, final.refusal, final.finish_reason) if parser else
              parse_response(item | {'reasoning_mode': 'vanilla'}, final.text, final.refusal, final.finish_reason))
    row = dict(plan_id=plan['plan_id'], key=item['key'], parsed=parsed,
               final_response_sha256=ledger.inspect()['responses'][f"{plan['phase']}/{item['key']}/final"]['sha256'],
               trace=trajectory.trace, uncertainty=trajectory.uncertainty,
               local_compute_seconds=trajectory.local_compute_seconds,
               agent_completion_tokens=trajectory.agent_completion_tokens)
    row['sha256'] = object_hash(row)
    append_jsonl(Path(root)/'outcomes.jsonl', row)
    return row


def _evaluator(plan, items):
    if any(i['answer_format'] == 'code' for i in items):
        evaluator = ContainerEvaluator(plan['evaluator'])
        if evaluator.environment['evaluator_source_sha256'] != plan['evaluator_source_sha256']:
            raise ValueError('Evaluator source differs from frozen plan.')
        split = 'train' if plan['phase'] in {'training', 'internal_holdout'} else 'validation'
        if plan['phase'] == 'final_test':
            if plan.get('evaluation_split') != 'test':
                raise ValueError('Final-test scoring must use the test partition.')
            split = 'test'
        tasks = evaluator_tasks(Path(plan['humaneval_prepared']), split)
        return evaluator, tasks
    return None, {}


def _score(root, plan, item, ref, outcome, evaluator, tasks):
    prediction = outcome['parsed']['prediction']
    evaluation = None
    if item['answer_format'] == 'code':
        evaluation = evaluator.evaluate(tasks[ref], prediction)
        if evaluation['passed'] is None:
            append_jsonl(Path(root)/'evaluation_errors.jsonl', dict(key=item['key'], plan_id=plan['plan_id'],
                          outcome_sha256=outcome['sha256'], category='evaluator_infrastructure_error'))
            raise RuntimeError('Evaluator failed; committed response preserved for offline scoring.')
        correct = evaluation['passed']
    elif item['answer_format'] == 'numeric':
        correct = exact_match(prediction, ref)
    else:
        correct = option_exact_match(prediction, ref, option_labels=item['option_labels'])
    row = dict(plan_id=plan['plan_id'], key=item['key'], outcome_sha256=outcome['sha256'],
               correct=bool(correct), evaluation=evaluation)
    row['sha256'] = object_hash(row)
    append_jsonl(Path(root)/'scores.jsonl', row)
    return row


def _bind_run(plan_path, root, plan, stage=None):
    root = Path(root)
    identity = root/'execution.json'
    expected = dict(schema_version=1, plan_id=plan['plan_id'], phase=plan['phase'],
                    plan_path=str(Path(plan_path).resolve()))
    if identity.exists():
        saved = json.loads(identity.read_text())
        if stage is None and saved.get('stage') in {'smoke', 'poster', 'remaining'}:
            expected['stage'] = saved['stage']
        elif stage is not None:
            expected['stage'] = stage
        if saved != expected:
            raise ValueError('ST-EVO run identity mismatch.')
    else:
        if stage is not None:
            expected['stage'] = stage
        if any((root/name).exists() for name in ('calls.jsonl', 'outcomes.jsonl', 'scores.jsonl', 'checkpoint.pt')):
            raise ValueError('Run evidence exists without an execution identity.')
        poc.write_json(identity, expected)


def _scope(root, scope, validate_only=False):
    path = Path(root)/'benchmark_scope.json'
    if path.exists():
        if json.loads(path.read_text()) != scope:
            raise ValueError('Immutable benchmark scope mismatch.')
    elif scope is not None:
        if any((Path(root)/name).exists() for name in ('calls.jsonl', 'outcomes.jsonl', 'scores.jsonl')):
            raise ValueError('Cannot scope an existing unscoped journal.')
        if not validate_only:
            poc.write_json(path, scope)


class _Calls:
    def __init__(self, ledger, plan, authorization, stage, restart_slots, scope=None):
        self.ledger, self.plan = ledger, plan
        self.authorization, self.stage = authorization, stage
        self.restart_slots, self.backend = set(restart_slots), None
        self.scope = scope

    def call(self, item, suffix, request):
        if self.scope is not None and item["key"] not in self.scope["keys"]:
            raise RuntimeError("Call outside immutable benchmark scope.")
        slot = f"{self.plan['phase']}/{item['key']}/{suffix}"
        state = self.ledger.inspect()
        if (state['bound_violations'] or state['model_errors'] or state['blocking_unknown_usage_attempts'] or
                any(a['status'] in {'reserved', 'dispatched'} for a in state['attempts'].values())):
            raise RuntimeError('Unsafe/ambiguous call evidence; no backend constructed or dispatch.')
        lease = None
        event_cursor = len(self.ledger.events)
        try:
            if slot not in state['responses']:
                limit = (len(self.plan['smoke_keys'])*13 if self.stage == 'smoke' else 120*13 if self.stage == 'poster' else self.plan['nominal_calls'])
                if self.scope is not None:
                    limit = 13 * (sum(k in self.plan['smoke_keys'] for k in self.scope['keys']) if self.stage == 'smoke' else len(self.scope['keys']))
                limit += self.plan.get('recovery_call_allowance', 0)
                if state['physical_calls'] >= limit:
                    raise RuntimeError('ST-EVO physical-call ceiling reached; no dispatch.')
                # Recheck authorization/cutoff before every physical request.
                _authorization(self.authorization, self.plan, self.stage)
                if self.plan.get('execution_rate_policy'):
                    from .rate_gate import admit
                    def guard():
                        _authorization(self.authorization, self.plan, self.stage)
                    lease = admit(self.plan['execution_rate_policy'], request,
                                  self.plan['config']['max_output_tokens'], self.plan['plan_id'], slot, guard)
                    guard()
                if self.backend is None:
                    from dotenv import load_dotenv
                    load_dotenv(poc.ROOT/'.env')
                    cfg = self.plan['config']
                    self.backend = OpenAIMethodLLM(api_key=os.getenv('OPENAI_API_KEY'), model=cfg['model'],
                                                  max_output_tokens=cfg['max_output_tokens'],
                                                  temperature=cfg['temperature'], timeout=cfg['timeout'])
            result = self.ledger.call(slot, request, self.backend, restart=slot in self.restart_slots)
            if lease is not None and result.usage and result.usage['input_tokens'] > lease['prompt_bound']:
                raise RuntimeError('Actual prompt usage exceeded rate reservation; response retained.')
            return result
        finally:
            if lease is not None:
                from .rate_gate import complete
                dispatches = [e['time'] for e in self.ledger.events[event_cursor:]
                              if e['event'] == 'dispatched' and e['slot'] == slot]
                if len(dispatches) > 1:
                    raise RuntimeError('Multiple dispatches for one rate admission.')
                complete(self.plan['execution_rate_policy'], lease['id'],
                         dispatched_at=dispatches[0] if dispatches else None)

    def close(self):
        if self.backend is not None:
            self.backend.close()


def _check_restarts(ledger, slots, phase, selected):
    state = ledger.inspect()
    prefixes = [f"{phase}/{i['key']}/" for i in selected]
    if len(set(slots)) != len(slots):
        raise ValueError('Duplicate recovery slot.')
    for slot in slots:
        attempt = state['latest'].get(slot)
        if (not attempt or state['attempts'][attempt]['status'] not in {'failed', 'abandoned'} or
                not any(slot.startswith(p) for p in prefixes)):
            raise ValueError('Recovery must name exactly a failed slot in this stage.')


def run(plan_path, root, *, stage='smoke', authorization_file=None, restart_slots=(), benchmark=None):
    plan, items, refs, embeddings = check(plan_path)
    if not ((plan['phase'] == 'evaluation' and stage in {'smoke', 'remaining'}) or
            (plan['phase'] == 'internal_holdout' and stage == 'holdout')):
        raise ValueError('run requires an evaluation smoke/remaining or internal holdout stage.')
    scope = None
    if benchmark is not None:
        if plan['phase'] != 'evaluation' or not plan.get('execution_rate_policy') or benchmark not in poc.NAMES:
            raise ValueError('Benchmark workers require a fresh rate-bound evaluation plan.')
        scope = dict(plan_id=plan['plan_id'], benchmark=benchmark,
                     keys=[i['key'] for i in items if i['benchmark'] == benchmark])
        items = [i for i in items if i['benchmark'] == benchmark]
    _scope(root, scope, validate_only=True)
    selected = items if stage == 'holdout' else [i for i in items if (i['key'] in plan['smoke_keys']) == (stage == 'smoke')]
    existing = Ledger(root, plan['plan_id'], plan['config'],
                      allow_abandoned=bool(plan.get('recovery_call_allowance', 0)))
    _check_restarts(existing, restart_slots, plan['phase'], selected)
    outcomes, scores = _records(root, plan, existing)
    if stage == 'remaining' and not all(k in scores for k in plan['smoke_keys'] if scope is None or k in scope['keys']):
        raise ValueError('Complete and review the smoke scores before remaining generation.')
    if any(i['key'] not in outcomes for i in selected):
        _authorization(authorization_file, plan, stage)
    # Re-read under the writer lock, but release the preliminary journal first.
    del existing
    with writer(root):
        _bind_run(plan_path, root, plan)
        _scope(root, scope)
        ledger = Ledger(root, plan['plan_id'], plan['config'],
                      allow_abandoned=bool(plan.get('recovery_call_allowance', 0)))
        calls = _Calls(ledger, plan, authorization_file, stage, restart_slots, scope)
        try:
            pending_scores = [i for i in selected if i['key'] not in scores]
            evaluator, tasks = _evaluator(plan, pending_scores)
            for item in selected:
                key = item['key']
                if key not in outcomes:
                    scheduler, memory, _ = load_checkpoint(Path(plan_path)/'checkpoints'/f"{item['benchmark']}.pt", benchmark=item['benchmark'])
                    scheduler.eval()
                    before = tensor_fingerprint(scheduler, memory)
                    features, query = vectors(embeddings, item)
                    with torch.random.fork_rng(), torch.no_grad():
                        torch.manual_seed(int(object_hash([plan['seed'], key])[:8], 16))
                        trajectory = execute(item, scheduler, features, query, memory,
                                             lambda suffix, request: calls.call(item, suffix, request))
                    if before != tensor_fingerprint(scheduler, memory):
                        raise RuntimeError('Evaluation mutated scheduler or trajectory memory.')
                    outcomes[key] = _outcome(root, plan, item, trajectory, ledger)
                if key not in scores:
                    scores[key] = _score(root, plan, item, refs[key], outcomes[key], evaluator, tasks)
        finally:
            calls.close()
    del calls, ledger
    return report(plan_path, root)


def score(plan_path, root):
    plan, items, refs, _ = check(plan_path)
    with writer(root):
        _bind_run(plan_path, root, plan)
        ledger = Ledger(root, plan['plan_id'], plan['config'],
                      allow_abandoned=bool(plan.get('recovery_call_allowance', 0)))
        outcomes, scores = _records(root, plan, ledger)
        pending = [i for i in items if i['key'] in outcomes and i['key'] not in scores]
        evaluator, tasks = _evaluator(plan, pending)
        for item in pending:
            _score(root, plan, item, refs[item['key']], outcomes[item['key']], evaluator, tasks)
    del ledger
    return report(plan_path, root)


def train(plan_path, root, *, authorization_file=None, restart_slots=()):
    plan, items, refs, embeddings = check(plan_path)
    if plan['phase'] != 'training' or any(i['split'] != 'train' for i in items):
        raise ValueError('train requires a partition-audited training plan.')
    root, checkpoint = Path(root), Path(root)/'checkpoint.pt'
    if checkpoint.exists():
        _, _, finished = load_checkpoint(checkpoint, benchmark=plan['benchmark'], require_trained=False)
        if (finished['provenance']['training_plan_id'] == plan['plan_id'] and
                finished['training_complete'] and finished['updates'] == len(items)//4 and not restart_slots):
            return report(plan_path, root)
    if any(i.get('data_role', 'training') != 'training' for i in items):
        raise ValueError('Internal holdout cannot be optimized.')
    # No training model update, including initialization, without explicit authorization.
    _authorization(authorization_file, plan, 'training')
    with writer(root):
        _bind_run(plan_path, root, plan)
        ledger = Ledger(root, plan['plan_id'], plan['config'],
                      allow_abandoned=bool(plan.get('recovery_call_allowance', 0)))
        outcomes, scores = _records(root, plan, ledger)
        _check_restarts(ledger, restart_slots, plan['phase'], items)
        if checkpoint.exists():
            scheduler, memory, payload = load_checkpoint(checkpoint, benchmark=plan['benchmark'], require_trained=False)
            if payload['provenance']['training_plan_id'] != plan['plan_id']:
                raise ValueError('Training checkpoint belongs to another plan.')
            updated = payload['updates']
        else:
            scheduler, memory, updated = new_scheduler(plan['seed']), TrajectoryMemory(), 0
            payload = None
        optimizer = torch.optim.Adam(scheduler.parameters(), lr=.1)
        statistics = payload.get('statistics', {}) if payload is not None else {}
        if payload is not None:
            optimizer.load_state_dict(payload['optimizer'])
        calls = _Calls(ledger, plan, authorization_file, 'training', restart_slots)
        try:
            evaluator, tasks = _evaluator(plan, items[updated*4:])
            scheduler.train()
            for batch in range(updated, len(items)//4):
                losses, candidates = [], []
                # Preserve pre-batch cache for all four trajectories, like released graph copies.
                for item in items[batch*4:(batch+1)*4]:
                    features, query = vectors(embeddings, item)
                    with torch.random.fork_rng():
                        torch.manual_seed(int(object_hash([plan['seed'], batch, item['key']])[:8], 16))
                        trajectory = execute(item, scheduler, features, query, memory,
                                             lambda suffix, request: calls.call(item, suffix, request))
                    outcome = outcomes.get(item['key'])
                    if outcome is None:
                        outcome = outcomes[item['key']] = _outcome(root, plan, item, trajectory, ledger)
                    elif outcome['trace'] != json.loads(json.dumps(trajectory.trace)):
                        raise ValueError('Training replay graph differs from committed outcome.')
                    scored = scores.get(item['key'])
                    if scored is None:
                        scored = scores[item['key']] = _score(root, plan, item, refs[item['key']], outcome, evaluator, tasks)
                    reward = float(scored['correct']) * math.exp(-trajectory.uncertainty)
                    losses.append(-trajectory.log_probability * reward + .1*trajectory.regular_loss)
                    candidates.append((item, query, trajectory, scored['correct']))
                optimization_start = perf_counter()
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss) or not loss.requires_grad:
                    raise RuntimeError('Nonfinite or disconnected training loss; no checkpoint update.')
                optimizer.zero_grad()
                loss.backward()
                gradients = [p.grad for p in scheduler.parameters() if p.grad is not None]
                if not gradients or any(not torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError('Invalid scheduler gradients; no checkpoint update.')
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in scheduler.parameters()):
                    raise RuntimeError('Nonfinite scheduler update; previous checkpoint preserved.')
                statistics = dict(local_optimization_seconds=statistics.get('local_optimization_seconds', 0.) +
                                  perf_counter()-optimization_start, last_loss=float(loss.detach()),
                                  last_gradient_norm=math.sqrt(sum(float(g.detach().double().square().sum()) for g in gradients)))
                for item, query, trajectory, correct in candidates:
                    memory.admit(query, trajectory.latents, trajectory.agent_completion_tokens, trajectory.uncertainty,
                                 split=item['split'], correct=correct, source_id=item['key'])
                provenance = dict(training_plan_id=plan['plan_id'], training_keys=[i['key'] for i in items],
                                  training_manifest=plan,
                                  cohort_manifest_sha256=EXPECTED_MANIFEST, encoder_identity=plan['encoder_identity'],
                                  selection=plan['selection'], audit=plan['audit'],
                                  embedding_sha256=plan['files']['embeddings.json'],
                                  training_call_chain=ledger.events[-1]['sha256'],
                                  training_run_path=str(root.resolve()),
                                  training_ledger_files={name: digest(root/name) for name in
                                                         ('calls.jsonl', 'outcomes.jsonl', 'scores.jsonl',
                                                          'migration.json', 'interruption_evidence.json') if (root/name).is_file()})
                cost_state = ledger.inspect()
                provenance['training_accounting'] = {key: cost_state[key] for key in
                    ('physical_calls', 'known_cost_nano_usd', 'reserved_exposure_nano_usd', 'known_tokens', 'unknown_usage_attempts')}
                save_checkpoint(checkpoint, scheduler, memory, benchmark=plan['benchmark'], provenance=provenance,
                                seed=plan['seed'], updates=batch+1, optimizer=optimizer,
                                statistics=statistics,
                                training_complete=batch+1 == len(items)//4)
        finally:
            calls.close()
    del calls, ledger
    return report(plan_path, root)


def report(plan_path, root, *, checker=None):
    plan, items, _, embeddings = (checker or check)(plan_path, current=False)
    ledger = Ledger(root, plan['plan_id'], plan['config'],
                      allow_abandoned=bool(plan.get('recovery_call_allowance', 0)))
    state = ledger.inspect()
    outcomes, scores = _records(root, plan, ledger)
    keys = {i['key'] for i in items}
    scope_path = Path(root)/'benchmark_scope.json'
    if scope_path.exists():
        scope = json.loads(scope_path.read_text())
        expected = dict(plan_id=plan['plan_id'], benchmark=scope['benchmark'],
                        keys=[i['key'] for i in items if i['benchmark'] == scope['benchmark']])
        if scope != expected or scope['benchmark'] not in poc.NAMES:
            raise ValueError('Invalid benchmark report scope.')
        keys = set(scope['keys'])
        prefixes = tuple(f"{plan['phase']}/{key}/" for key in keys)
        if any(not event.get('slot', '').startswith(prefixes) for event in ledger.events if 'slot' in event):
            raise ValueError('Paid evidence outside benchmark scope.')
    if not set(outcomes) <= keys or not set(scores) <= keys:
        raise ValueError('Unknown item in ST-EVO run evidence.')
    statuses = {}
    for item in items:
        key = item['key']
        prefix = f"{plan['phase']}/{key}/"
        attempts = [state['attempts'][a] for slot, a in state['latest'].items() if slot.startswith(prefix)]
        committed = [e for slot, e in state['responses'].items() if slot.startswith(prefix)]
        if key in scores:
            status = 'scored'
        elif key in outcomes:
            status = 'needs_offline_scoring'
        elif any(a['status'] in {'reserved', 'dispatched'} for a in attempts):
            status = 'ambiguous'
        elif any(a['status'] == 'failed' for a in attempts):
            status = 'failed_requires_explicit_recovery'
        elif any(e['completion']['refusal'] or e['completion']['finish_reason'] != 'stop' for e in committed):
            status = 'invalid_intermediate'
        elif prefix+'final' in state['responses']:
            status = 'needs_outcome_commit_replay'
        else:
            status = 'partial' if attempts else 'not_started'
            for e in committed:
                try:
                    token_entropies(e['completion']['logprobs'])
                except ValueError:
                    status = 'invalid_entropy_evidence'
        statuses[key] = status
    checkpoint_status = None
    if plan['phase'] == 'training' and (Path(root)/'checkpoint.pt').exists():
        _, _, payload = load_checkpoint(Path(root)/'checkpoint.pt', require_trained=False)
        if payload['provenance']['training_plan_id'] != plan['plan_id']:
            raise ValueError('Checkpoint report identity differs from training study.')
        checkpoint_status = dict(updates=payload['updates'], training_complete=payload['training_complete'],
                                 statistics=payload['statistics'], sha256=digest(Path(root)/'checkpoint.pt'))
    rows = {}
    for name in poc.NAMES:
        selected = [i for i in items if i['benchmark'] == name]
        if not selected:
            continue
        ids = {i['key'] for i in selected}
        correct = sum(scores[k]['correct'] for k in ids if k in scores)
        per_calls = [e for e in ledger.events if e.get('slot', '').split('/round/')[0].split('/final')[0]
                     in {f"{plan['phase']}/{k}" for k in ids}]
        # Aggregate usage independently by completed physical attempt, including known failed attempts.
        known = {k: 0 for k in state['known_tokens']}
        cost = calls = unknown = 0
        for e in per_calls:
            calls += e['event'] == 'dispatched'
            if e['event'] in {'response', 'failed'}:
                usage = e['completion']['usage'] if e['event'] == 'response' else e['usage']
                if usage is not None:
                    for k in known:
                        known[k] += usage[k]
                    cost += ledger.cost(usage)
                else:
                    unknown += 1
        rows[name] = dict(planned=len(ids), completed=sum(k in outcomes for k in ids), scored=sum(k in scores for k in ids),
                          correct=correct, accuracy=correct/len(ids), provisional=any(k not in scores for k in ids),
                          invalid=sum(outcomes[k]['parsed']['invalid'] for k in ids if k in outcomes),
                          incomplete_statuses={status: sum(statuses[k] == status for k in ids)
                                               for status in sorted({statuses[k] for k in ids if k not in scores})},
                          physical_calls=calls, known_tokens=known, known_api_cost_usd=poc.dollars(cost),
                          local_compute_seconds=sum(outcomes[k].get('local_compute_seconds', 0.) for k in ids if k in outcomes),
                          unknown_usage_attempts=unknown,
                          metric='empirical_final_program_pass@1' if name == 'humaneval' else 'accuracy')
    return dict(plan_id=plan['plan_id'], profile=plan['profile'], phase=plan['phase'], benchmarks=rows,
                checkpoint=checkpoint_status,
                item_statuses=statuses,
                physical_calls=state['physical_calls'], logical_completed_slots=len(state['responses']),
                known_tokens=state['known_tokens'], known_api_cost_usd=poc.dollars(state['known_cost_nano_usd']),
                actual_api_cost_usd=None if state['reserved_exposure_nano_usd'] else poc.dollars(state['known_cost_nano_usd']),
                reserved_exposure_usd=poc.dollars(state['reserved_exposure_nano_usd']),
                unknown_usage_attempts=state['unknown_usage_attempts'],
                blocking_unknown_usage_attempts=state['blocking_unknown_usage_attempts'],
                explicitly_abandoned_attempts=[a for a, value in state['attempts'].items() if value['status'] == 'abandoned'],
                bound_violations=state['bound_violations'],
                model_errors=state['model_errors'],
                stopped_slots={slot: state['attempts'][attempt]['status'] for slot, attempt in state['latest'].items()
                               if slot not in state['responses']},
                setup=dict(embedding_artifact_sha256=plan.get('files', {}).get('embeddings.json'),
                           shared_embedding_compute_seconds=embeddings.get('setup_compute_seconds'),
                           api_calls=embeddings.get('setup_api_calls', 0), local_compute_cost_usd=None,
                           note='Shared setup artifact; not charged again per benchmark/run. Dependency setup unmetered.'),
                training_api_cost='see separate training study ledgers' if plan['phase'] != 'training' else 'this ledger',
                checkpoint_training_accounting=plan.get('training_accounting', {}),
                known_checkpoint_training_cost_usd=poc.dollars(sum(
                    x['known_cost_nano_usd'] for x in plan.get('training_accounting', {}).values()))
                    if plan['phase'] != 'training' else None,
                caveats=['Controlled release adaptation, not paper-score reproduction.',
                         'No pooled accuracy; full frozen per-benchmark denominators.',
                         'Single run; stochastic replication and live parity remain separate experiments.'])
