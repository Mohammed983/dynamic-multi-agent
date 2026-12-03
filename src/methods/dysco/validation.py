"""Bounded development validation with independent question workers.

The original sequential profile and all historical plans remain unchanged.
Only request scheduling differs: each question still uses runner.execute's
synchronous stages. One coordinator owns reservations and the durable journal;
each question owns its provider client. Failures stop dispatch, never retry.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import threading
import time
import uuid

from ...arithmetic_data import ROOT, digest, object_hash
from ...method_execution import Ledger
from ...method_protocol import MethodCompletion, TaskView, validate_completion, validate_usage
from ...paired_execution import publish, read_json, writer
from . import VARIANT, plan as planning, study
from .execution import artifact, ledger_config
from .parsing import ProtocolError
from .policy import Policy
from .runner import SUPPORTED, execute

PROFILE = read_json(ROOT/'configs/dysco_validation_profile.json')['scheduling']


def prepare(output, historical_roots, *, per_benchmark=8, budget_usd='1'):
    """Freeze an outcome-independent, balanced prefix of unattempted questions."""
    if type(per_benchmark) is not int or not 1 <= per_benchmark <= 48:
        raise ValueError('Invalid development coverage target.')
    histories, excluded, prior_exposure = [], set(), 0
    for root in historical_roots:
        root = Path(root).resolve()
        old, _, _ = planning.check(root/'plan', current=False)
        report = study.report(root)
        ledger = Ledger(root, old['plan_id'], ledger_config(old))
        for attempt in ledger.inspect()['attempts'].values():
            excluded.add(attempt['start']['slot'].split('/round/')[0])
        prior_exposure += report['known_cost_nano_usd'] + report['held_reservation_nano_usd']
        histories.append(dict(root=str(root), plan_id=old['plan_id'],
                              simulated=report['simulated'],
                              journal_sha256=digest(root/'calls.jsonl'),
                              known_cost_nano_usd=report['known_cost_nano_usd'],
                              held_reservation_nano_usd=report['held_reservation_nano_usd']))
    from ...single_agent_poc import money
    cap = money(budget_usd)
    if not histories or prior_exposure + cap > 4_000_000_000:
        raise ValueError('Historical exposure plus supplemental cap exceeds $4.')
    output = Path(output).resolve()
    planning.prepare(ROOT/'configs/dysco.yaml', output/'plan', budget_usd=budget_usd)
    plan, items, _ = planning.check(output/'plan')
    groups = {name: [i['key'] for i in items if i['benchmark'] == name and i['key'] not in excluded]
              for name in SUPPORTED}
    if any(len(keys) < per_benchmark for keys in groups.values()):
        raise ValueError('Insufficient unattempted development questions.')
    keys = [groups[name][index] for index in range(per_benchmark) for name in SUPPORTED]
    scope = dict(schema=1, plan_id=plan['plan_id'], profile=PROFILE, selected_keys=keys,
                 per_benchmark=per_benchmark, maximum_calls=len(keys)*Policy(**plan['policy']).maximum_calls,
                 budget_nano_usd=cap, historical_exposure_nano_usd=prior_exposure,
                 aggregate_ceiling_nano_usd=4_000_000_000, histories=histories,
                 selection='round_robin_original_order_excluding_all_historical_attempts',
                 purpose='operational_development_validation_not_final_test',
                 stop_on_invalid=True, automatic_retries=0)
    scope['scope_id'] = object_hash(scope)
    publish(output/'scope.json', scope)
    return scope


def check(output, *, current=True):
    output = Path(output)
    plan, items, _ = planning.check(output/'plan', current=current)
    scope = read_json(output/'scope.json')
    if (scope.get('scope_id') != object_hash({k:v for k,v in scope.items() if k != 'scope_id'}) or
            scope.get('plan_id') != plan['plan_id'] or scope.get('profile') != PROFILE or
            scope.get('schema') != 1 or scope.get('stop_on_invalid') is not True or
            scope.get('automatic_retries') != 0 or scope['budget_nano_usd'] != plan['budget_nano_usd'] or
            scope['aggregate_ceiling_nano_usd'] != 4_000_000_000 or
            scope['historical_exposure_nano_usd'] + scope['budget_nano_usd'] > 4_000_000_000):
        raise ValueError('Invalid supplemental scope/profile binding.')
    excluded = set()
    exposure = 0
    for row in scope['histories']:
        root = Path(row['root'])
        old, _, _ = planning.check(root/'plan', current=False)
        ledger = Ledger(root, old['plan_id'], ledger_config(old))
        state = ledger.inspect()
        cost, held = state['known_cost_nano_usd'], state['reserved_exposure_nano_usd']
        if (digest(root/'calls.jsonl') != row['journal_sha256'] or old['plan_id'] != row['plan_id'] or
                cost != row['known_cost_nano_usd'] or held != row['held_reservation_nano_usd']):
            raise ValueError('Historical exposure changed; prepare a fresh supplemental scope.')
        exposure += cost + held
        excluded.update(a['start']['slot'].split('/round/')[0] for a in state['attempts'].values())
    groups = {n: [i['key'] for i in items if i['benchmark'] == n and i['key'] not in excluded] for n in SUPPORTED}
    expected = [groups[n][j] for j in range(scope['per_benchmark']) for n in SUPPORTED]
    if (scope['selected_keys'] != expected or exposure != scope['historical_exposure_nano_usd'] or
            scope['maximum_calls'] != len(expected)*Policy(**plan['policy']).maximum_calls):
        raise ValueError('Supplemental selection/exposure differs.')
    return scope, plan, items


def authorize(output, receipt, *, funding_confirmed=False):
    scope, plan, _ = check(output)
    if funding_confirmed is not True:
        raise ValueError('Explicit funding authorization required.')
    now = datetime.now(timezone.utc)
    row = dict(scope_id=scope['scope_id'], plan_id=plan['plan_id'], funding_confirmed=True,
               created_at=now.isoformat(), expires_at=(now+timedelta(hours=1)).isoformat())
    publish(receipt, row)
    return row


def _authorization(output, receipt):
    if receipt is None:
        raise ValueError('A fresh supplemental funding authorization is required.')
    scope = read_json(Path(output)/'scope.json')
    row = read_json(receipt)
    now = datetime.now(timezone.utc)
    created, expires = datetime.fromisoformat(row['created_at']), datetime.fromisoformat(row['expires_at'])
    if (row.get('scope_id') != scope['scope_id'] or row.get('plan_id') != scope['plan_id'] or
            row.get('funding_confirmed') is not True or not created <= now < expires or
            expires-created > timedelta(hours=1)):
        raise ValueError('Expired or incompatible supplemental authorization.')


class Coordinator:
    """Serialize durable accounting, release the lock during network I/O."""
    def __init__(self, root, plan, scope, *, simulated=False):
        self.root, self.plan, self.scope = Path(root), plan, scope
        self.simulated = simulated
        self.lock = threading.RLock()
        self.halted = None
        self.ledger = Ledger(root, plan['plan_id'], ledger_config(plan, simulated=simulated))
        state = self.ledger.inspect()
        if (state['model_errors'] or state['bound_violations'] or
                any(a['status'] != 'response' for a in state['attempts'].values()) or
                state['unknown_usage_attempts']):
            raise RuntimeError('Incomplete/failed/ambiguous evidence blocks resume; no automatic recovery.')
        prefixes = [k+'/round/' for k in scope['selected_keys']]
        if any(not any(s.startswith(p) for p in prefixes) for s in state['latest']):
            raise ValueError('Foreign supplemental call slot.')

    def stop(self, reason):
        with self.lock:
            self.halted = self.halted or reason

    def call(self, slot, request, backend_factory, backend_holder):
        request_hash = object_hash(asdict(request))
        while True:
            with self.lock:
                state = self.ledger.inspect()
                if self.halted:
                    raise RuntimeError('Supplemental dispatch halted; evidence retained.')
                if slot in state['responses']:
                    response = state['responses'][slot]
                    if state['attempts'][response['attempt']]['start']['request_sha256'] != request_hash:
                        raise ValueError('Replay prompt differs from committed call.')
                    return MethodCompletion(**response['completion'])
                if slot in state['latest']:
                    raise RuntimeError('Duplicate/failed slot; no automatic retries.')
                if not any(slot.startswith(k+'/round/') for k in self.scope['selected_keys']):
                    raise ValueError('Unselected supplemental question.')
                bound = sum(len(m['content'].encode())+len(m['role'].encode()) for m in request.messages)+1024
                cfg = self.ledger.config
                tokens = bound + cfg['max_output_tokens']
                if tokens > cfg['context_token_limit']:
                    raise RuntimeError('Context bound exceeded before dispatch.')
                pricing = cfg['pricing']
                reservation = bound*pricing['input_nano_usd_per_token'] + cfg['max_output_tokens']*pricing['output_nano_usd_per_token']
                if (len(state['attempts']) >= self.scope['maximum_calls'] or
                        state['known_cost_nano_usd']+state['reserved_exposure_nano_usd']+reservation > self.scope['budget_nano_usd']):
                    self.halted = 'budget_or_call_ceiling'
                    raise RuntimeError('Supplemental budget/call ceiling reached before dispatch.')
                now = time.time()
                recent = [e for e in self.ledger.events if e['event'] == 'dispatched' and e['time'] > now-60]
                used = sum(state['attempts'][e['attempt']]['start']['input_bound']+cfg['max_output_tokens'] for e in recent)
                profile = self.scope['profile']
                wait = 0 if self.simulated or not recent else max(0, profile['minimum_start_gap_seconds']-(now-recent[-1]['time']))
                if not self.simulated and (len(recent) >= profile['requests_per_minute'] or used+tokens > profile['reserved_tokens_per_minute']):
                    wait = max(wait, recent[0]['time']+60-now if recent else 60)
                if wait <= 0:
                    if not backend_holder:
                        backend_holder.append(backend_factory())
                    attempt = uuid.uuid4().hex
                    self.ledger.append('reserved', slot=slot, attempt=attempt, parent=None,
                                       request_sha256=request_hash, input_bound=bound,
                                       reservation=reservation, request=asdict(request))
                    self.ledger.append('dispatched', slot=slot, attempt=attempt, time=time.time())
                    break
            time.sleep(min(wait, 0.2))
        backend = backend_holder[0]
        try:
            if hasattr(backend, 'last_response'):
                backend.last_response = None
            result = validate_completion(backend.generate_request(request))
        except Exception:
            with self.lock:
                last = getattr(backend, 'last_response', None) or {}
                usage = last.get('usage') if validate_usage(last.get('usage')) else None
                self.ledger.append('failed', slot=slot, attempt=attempt, usage=usage, category='provider_or_protocol_error')
                self.halted = 'provider_or_protocol_error'
            raise RuntimeError('Supplemental request failed; no automatic retry.') from None
        with self.lock:
            self.ledger.append('response', slot=slot, attempt=attempt, completion=asdict(result))
            if (not validate_usage(result.usage) or result.model != cfg['model'] or
                    (result.usage and (result.usage['input_tokens'] > bound or result.usage['output_tokens'] > cfg['max_output_tokens']))):
                self.halted = 'usage_model_or_bound_violation'
                raise RuntimeError('Incompatible provider response preserved; dispatch halted.')
        return result


def run(output, *, authorization=None, limit=None, fixture_factory=None, resume=False):
    """Execute a sealed prefix; completed resume is credential-free and read-only."""
    output = Path(output).resolve()
    scope, plan, items = check(output)
    count = len(scope['selected_keys']) if limit is None else limit
    if type(count) is not int or not 1 <= count <= len(scope['selected_keys']):
        raise ValueError('Invalid bounded prefix.')
    selected = scope['selected_keys'][:count]
    simulated = fixture_factory is not None
    root = output/('fixture' if simulated else 'live')
    if not simulated and any(h['simulated'] for h in scope['histories']):
        raise ValueError('Live supplemental validation requires real historical evidence.')
    if root.exists() and not resume:
        raise ValueError('Existing validation requires explicit resume.')
    if (root/'execution.json').exists():
        study._binding(root, plan, simulated=simulated)
        if (planning.check(root/'plan')[0] != plan or
                read_json(root/'scheduling.json') != dict(scope_id=scope['scope_id'], profile=scope['profile'])):
            raise ValueError('Saved plan/scheduling binding differs.')
    pending = [k for k in selected if artifact(root, 'results', k, plan['plan_id']) is None]
    if pending and not simulated:
        _authorization(output, authorization)
    if not pending:
        study._binding(root, plan, simulated=simulated)
        Coordinator(root, plan, scope, simulated=simulated)
        return report(output, simulated=simulated)
    with writer(root):
        if not (root/'execution.json').exists():
            shutil.copytree(output/'plan', root/'plan')
            publish(root/'execution.json', dict(schema=1, variant=VARIANT, plan_id=plan['plan_id'], simulated=simulated))
            publish(root/'scheduling.json', dict(scope_id=scope['scope_id'], profile=scope['profile']))
        study._binding(root, plan, simulated=simulated)
        if read_json(root/'scheduling.json') != dict(scope_id=scope['scope_id'], profile=scope['profile']):
            raise ValueError('Scheduling identity changed.')
        coordinator = Coordinator(root, plan, scope, simulated=simulated)
        policy = Policy(**plan['policy'])
        session_id, started = uuid.uuid4().hex, time.time()
        artifact(root, 'sessions', session_id, plan['plan_id'], dict(stage='supplemental_validation', started_at=started, simulated=simulated))

        def worker(task):
            holder = []
            def factory():
                if simulated:
                    backend = fixture_factory()
                    if getattr(backend, 'simulated', None) is not True:
                        raise ValueError('Fixture backend must be explicitly simulated.')
                    return backend
                _authorization(output, authorization)
                from datetime import date
                if datetime.now(timezone.utc).date() >= date(2027, 1, 14):
                    raise ValueError('Exact model shutdown guard reached; no fallback.')
                cfg = plan['generation']
                return study.Backend(api_key=study._key(), **{k: cfg[k] for k in ('model','max_output_tokens','temperature','timeout')})
            try:
                try:
                    result = execute(task, policy,
                        lambda slot, request: coordinator.call(slot, request, factory, holder),
                        checkpoint=lambda key, number, value: artifact(root, 'rounds', [key,number], plan['plan_id'], value))
                except ProtocolError as exc:
                    result = dict(variant=VARIANT, key=task.key, status='invalid', prediction=None,
                                  reason=str(exc), completed_rounds=None, trace=[])
                    coordinator.stop('terminal_invalid_response')
                with coordinator.lock:
                    result['call_slots'] = sorted(s for s in coordinator.ledger.inspect()['responses'] if s.startswith(task.key+'/round/'))
                    artifact(root, 'results', task.key, plan['plan_id'], result)
                return dict(key=task.key, status=result['status'])
            except Exception:
                coordinator.stop('worker_error')
                raise
            finally:
                if holder and hasattr(holder[0], 'close'):
                    holder[0].close()

        errors = []
        try:
            for item in items:
                if item['benchmark'] not in SUPPORTED:
                    task = TaskView.from_item(item)
                    artifact(root, 'results', task.key, plan['plan_id'], execute(task, policy, None))
            tasks = {i['key']: TaskView.from_item(i) for i in items if i['key'] in pending}
            with ThreadPoolExecutor(max_workers=scope['profile']['workers']) as pool:
                futures = {pool.submit(worker, tasks[k]): k for k in pending}
                for future in as_completed(futures):
                    try:
                        outcome = future.result()
                        print(outcome['status']+' '+outcome['key'], flush=True)
                    except Exception as exc:
                        errors.append(dict(key=futures[future], category=type(exc).__name__, reason=str(exc)))
        finally:
            artifact(root, 'session_ends', session_id, plan['plan_id'], dict(ended_at=time.time(), elapsed_seconds=time.time()-started))
        study._score_locked(root, plan, items)
        artifact(root, 'validation_sessions', session_id, plan['plan_id'], dict(selected_keys=selected, errors=errors, halted=coordinator.halted))
    return report(output, simulated=simulated)


def report(output, *, simulated=False):
    scope, plan, _ = check(output, current=False)
    root = Path(output)/('fixture' if simulated else 'live')
    value = study.report(root)
    value['timing']['execution'] = 'four_independent_questions_synchronous_within_question'
    value['timing']['scheduling_profile'] = scope['profile']
    value['timing']['interpretation'] = 'Measured session elapsed; question workers overlap. Original five-second profile is not used.'
    value['scope_id'] = scope['scope_id']
    value['selected_count'] = len(scope['selected_keys'])
    value['selected_outcomes'] = {k: artifact(root, 'results', k, plan['plan_id']) for k in scope['selected_keys']}
    value['aggregate_known_plus_held_nano_usd'] = (scope['historical_exposure_nano_usd']+
        value['known_cost_nano_usd']+value['held_reservation_nano_usd'])
    return value
