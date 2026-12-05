"""Fresh scheduling epochs for the existing funded all-six training study.

Scientific bindings and the original journal remain unchanged. Scheduling-only
handoff authorizes no replacement. Explicit reviewed failures can separately be
named, retaining all unknown charges and adding only their physical allowances.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import os
from pathlib import Path
import threading

from ...method_execution import Ledger, writer
from ...code_evaluator import preflight, ContainerEvaluator
from . import all_six, continuation, live, pools_v2
from .encoder import verify_artifacts, check_regression, MiniLMEncoder
from .pacing import load_policy
from .plan import ROOT, digest
from .recovery import Caller, publish
from .schemas import Settings, fingerprint
from .training import train
from .code_scoring import score_episode
from .parallel_execution import ConcurrentLedger, LockedEncoder, WorkerBackends


CONCURRENCY = dict(schema_version=1, kind='independent_episode_workers_v1', workers=3,
    ordered_batch_barrier=True, sequential_within_question_dag=True,
    isolated_worker_sdk_state=True, serialized_encoder=True, serialized_code_scoring=True,
    total_instance_rpm=500, total_instance_reserved_tpm=200000)


def configuration():
    value=json.loads((ROOT/'configs/todycomm/parallel_execution_v1.json').read_text())
    if value!=CONCURRENCY:
        raise ValueError('The reviewed three-worker scheduling lock changed.')
    return value


def prepare(path, run_root, *, origin_source_root, origin_authorization, replace_attempts=()):
    configuration()
    root, path, source = Path(run_root).resolve(), Path(path), Path(origin_source_root).resolve()
    if path.exists() or (root/'writer.lock').exists():
        raise ValueError('A fresh stopped execution boundary is required; preserve every old plan.')
    origin, execution = continuation._origin(root)
    for name, expected in origin['source_files'].items():
        if digest(source/name) != expected:
            raise ValueError('Original source capsule changed.')
    receipt_path = Path(origin_authorization).resolve()
    all_six.validate_receipt(origin, json.loads(receipt_path.read_text()), root)
    pools = pools_v2.check(origin['pools_path'], allow_relocated_profile=True)
    if pools['sha256'] != origin['pools_sha256']:
        raise ValueError('Training membership changed.')
    state = Ledger(root, origin['plan_id'], execution['config']).inspect()
    failures = continuation._failures(state)
    history = continuation._registry(root)
    if not history:
        raise ValueError('This handoff continues a verified existing execution epoch.')
    inherited = continuation.dispositions(continuation._read(history[-1]['plan_path']))
    named = tuple(replace_attempts)
    if len(set(named)) != len(named) or len(named) > CONCURRENCY['workers']:
        raise ValueError('Name at most three distinct failed attempts for explicit review.')
    new = failures[len(inherited):]
    if failures[:len(inherited)] != inherited or [f['attempt'] for f in new] != list(named):
        raise ValueError('New unknown failures must exactly equal the reviewed named replacements.')
    outstanding = {f['slot'] for f in failures if f['slot'] not in state['responses']}
    if outstanding != {f['slot'] for f in new} or any(state['latest'][f['slot']] != f['attempt'] for f in new):
        raise ValueError('A replacement is not the exact unresolved latest request.')
    preflight(origin['evaluator'])
    if verify_artifacts(origin['encoder_root']) != origin['encoder_identity']:
        raise ValueError('Original encoder changed.')
    scheduling = load_policy()
    if (scheduling['requests_per_minute'] != 500 or scheduling['reserved_tokens_per_minute'] != 200000):
        raise ValueError('All workers must share the reviewed single-instance allocation.')
    inventory = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*'))
                 if p.is_file() and p.name != 'writer.lock'}
    journal = root/'calls.jsonl'
    value = dict(schema_version=2, kind='todycomm_training_execution_continuation_v2',
        origin_root=str(root), origin_plan_id=origin['plan_id'], origin_source_root=str(source),
        origin_authorization=str(receipt_path), origin_authorization_sha256=digest(receipt_path),
        source_files=continuation.sources(), versions=live.versions(), scheduling=scheduling,
        preserved_files=inventory, original_journal_bytes=journal.stat().st_size,
        original_journal_sha256=digest(journal), failure=failures[-1], failure_dispositions=failures,
        epoch_index=len(history)+1, prior_epoch=history[-1],
        stop_file=str((path.resolve().parent/'stop_after_call').resolve()),
        accounting_implementation='incremental_verified_shared_ledger_v1',
        budget_nano_usd=origin['budget_nano_usd'], max_calls=origin['max_calls']+len(failures),
        original_accounting=all_six._accounting(state),
        state_migration='none_original_execution_and_recurrent_bindings_retained',
        retry_scope='none_scheduling_only' if not new else 'explicit_named_failed_requests_only',
        execution_concurrency=dict(CONCURRENCY), replacement_failures=new,
        simulated=False, official_parity=False)
    value['plan_id'] = fingerprint(value)
    publish(path/'manifest.json', value)
    return value


def check(path, *, assets=True):
    configuration()
    value = continuation.check(path, assets=assets)
    failures = continuation.dispositions(value)
    previous = continuation._read(value['prior_epoch']['plan_path'])
    inherited = continuation.dispositions(previous)
    replacements = value.get('replacement_failures')
    if (value.get('execution_concurrency') != CONCURRENCY or not isinstance(replacements, list)
            or failures[:len(inherited)] != inherited or failures[len(inherited):] != replacements
            or len(replacements) > CONCURRENCY['workers']
            or value['retry_scope'] != ('none_scheduling_only' if not replacements else 'explicit_named_failed_requests_only')):
        raise ValueError('Parallel scheduling or named-replacement scope changed.')
    return value


def authorize(path, output, *, expires_at, funding_confirmed=False, reviewed_attempts=()):
    value = check(path)
    expiry = live.timestamp(expires_at)
    named = [f['attempt'] for f in value['replacement_failures']]
    if not funding_confirmed or named != list(reviewed_attempts):
        raise ValueError('Existing funding and the exact new replacement scope must be confirmed.')
    if not live.now() < expiry <= live.now()+timedelta(hours=168):
        raise ValueError('Authorization expiry must be within seven days.')
    original_receipt = json.loads(Path(value['origin_authorization']).read_text())
    if expiry > live.timestamp(original_receipt['expires_at']):
        raise ValueError('Scheduling authorization cannot extend the original funded receipt.')
    # Legacy fields retain the already reviewed historical dispositions. The
    # additional scope below grants no new retry during scheduling-only handoff.
    receipt = dict(schema_version=2, plan_id=value['plan_id'], origin_root=value['origin_root'],
        budget_nano_usd=value['budget_nano_usd'], max_calls=value['max_calls'],
        failure=value['failure'], failure_dispositions=continuation.dispositions(value),
        retain_unknown_reservation=True, replace_exact_failed_slot=True, funding_confirmed=True,
        issued_at=live.now().isoformat(), expires_at=expires_at,
        execution_concurrency=dict(CONCURRENCY), new_replacement_attempts=named)
    receipt['sha256'] = fingerprint(receipt)
    publish(output, receipt)
    return receipt


def validate_receipt(value, receipt, *, dispatch=True):
    continuation.validate_receipt(value, receipt, dispatch=dispatch)
    if (receipt.get('execution_concurrency') != CONCURRENCY or value.get('execution_concurrency') != CONCURRENCY
            or receipt.get('new_replacement_attempts') != [f['attempt'] for f in value['replacement_failures']]):
        raise ValueError('Receipt does not bind the concurrency and exact replacement scope.')


def run(plan_path, authorization):
    value = check(plan_path)
    receipt = json.loads(Path(authorization).read_text())
    validate_receipt(value, receipt)
    continuation.check_stop(value)
    root = Path(value['origin_root'])
    origin, execution = continuation._origin(root)
    original_receipt = json.loads(Path(value['origin_authorization']).read_text())
    all_six.validate_receipt(origin, original_receipt, root)
    check_regression(origin['encoder_root'])
    with continuation._stop_signals(value), writer(root):
        continuation.register(root, plan_path, authorization, value)
        caller = Caller(root, origin['plan_id'], execution['config'], max_calls=origin['max_calls'], simulated=False)
        def guard():
            validate_receipt(value, receipt)
            all_six.validate_receipt(origin, original_receipt, root)
            continuation.check_stop(value)
        caller.ledger = ConcurrentLedger(root, origin['plan_id'], execution['config'],
            max_calls=value['max_calls'], workers=CONCURRENCY['workers'], scheduling=value['scheduling'],
            epoch_identity=value['plan_id'], acknowledged_failures=continuation.dispositions(value),
            replacements=value['replacement_failures'], guard=guard)
        caller.max_calls = value['max_calls']
        caller.authorized_plan, caller.receipt = origin, original_receipt
        caller.authorization_check = guard
        caller.concurrent_rollouts_authorized = True
        continuation.safe(caller.ledger.inspect(), value)
        encoder = LockedEncoder(MiniLMEncoder(origin['encoder_root']))
        evaluator = ContainerEvaluator(origin['evaluator'])
        scoring_lock = threading.Lock()
        def scorer(path, key, ref, cfg):
            with scoring_lock:
                return score_episode(path, key, ref, cfg, evaluator=evaluator, ledger=caller.ledger)
        # All source/state/image/encoder/membership/funding gates precede SDK construction.
        from .backend import OpenAIBackend
        backend = WorkerBackends(lambda: OpenAIBackend(api_key=os.environ.get('OPENAI_API_KEY')), simulated=False)
        executor = ThreadPoolExecutor(max_workers=CONCURRENCY['workers'], thread_name_prefix='todycomm-episode')
        caller.episode_executor = executor
        try:
            for job in origin['jobs']:
                train(root/'training'/job['head'], origin['pools_path'], encoder=encoder, backend=backend,
                      caller=caller, settings=Settings(**origin['profile']['settings']),
                      evaluator_config=origin['evaluator'], code_scorer=scorer,
                      rollout_workers=CONCURRENCY['workers'], **job)
            result = all_six.audit_training(root)
            publish(root/'training_audit.json', result)
            publish(Path(plan_path).parent/'completed_parallel_execution.json',
                dict(plan_id=value['plan_id'], concurrency=CONCURRENCY, sdk_clients=len(backend.instances),
                     known_cost_nano_usd=caller.ledger.inspect()['known_cost_nano_usd']))
            return result
        finally:
            caller.ledger.stop_new_calls()
            executor.shutdown(wait=True, cancel_futures=True)
            backend.close()
