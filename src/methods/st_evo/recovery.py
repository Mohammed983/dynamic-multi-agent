"""Explicit offline recovery staging; never fetches or fabricates lost responses."""
import json
import os
import shutil
from pathlib import Path

from ...arithmetic_data import digest, object_hash
from ...method_execution import Ledger, writer
from ...pilot import append_jsonl
from ... import single_agent_poc as poc
from .planning import check


def _stopped(pid):
    if type(pid) is not int or pid <= 0:
        raise ValueError('Recovery requires the original writer PID.')
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    except PermissionError:
        raise ValueError('Cannot verify original process exit.') from None
    raise ValueError('Original process is still alive; do not start a second writer.')


def stage(old_plan_path, old_run, new_plan_path, new_run, evidence_path):
    """Rebind verified historical events to a fresh plan without resetting charges.

    The original plan, ledger, outcomes, scores and stale lock remain untouched.
    Staging authorizes no generation and leaves unresolved dispatches blocked.
    """
    old_run, new_run, evidence_path = Path(old_run), Path(new_run), Path(evidence_path)
    evidence = json.loads(evidence_path.read_text())
    _stopped(evidence['lost_process_pid'])
    old, old_items, old_refs, _ = check(old_plan_path, current=False)
    new, new_items, new_refs, _ = check(new_plan_path)
    bound = ('phase', 'profile', 'upstream_commit', 'benchmark', 'seed', 'selection', 'audit',
             'smoke_keys', 'encoder_identity', 'checkpoint_hashes', 'training_accounting')
    if (any(old.get(k) != new.get(k) for k in bound) or old_items != new_items or old_refs != new_refs
            or old['config'] != new['config']
            or old['files']['embeddings.json'] != new['files']['embeddings.json']
            or new['recovery_call_allowance'] != old['recovery_call_allowance'] + 1):
        raise ValueError('Recovery must preserve the exact study and add exactly one recovery attempt.')
    original = Ledger(old_run, old['plan_id'], old['config'],
                      allow_abandoned=bool(old.get('recovery_call_allowance')))
    state = original.inspect()
    lost = evidence['ambiguous_attempt']
    if lost is None:
        if (old['phase'] != 'evaluation' or evidence['ambiguous_slot'] is not None
                or any(a['status'] != 'response' for a in state['attempts'].values())):
            raise ValueError('Only fully resolved evaluation siblings can be migrated without a lost attempt.')
    else:
        attempt = state['attempts'].get(lost)
        if (attempt is None or attempt['status'] not in {'dispatched', 'failed'}
                or attempt['start']['slot'] != evidence['ambiguous_slot']
                or (attempt['status'] == 'failed' and
                    (attempt['outcome'].get('usage') is not None or
                     evidence.get('failed_event_sha256') != attempt['outcome']['sha256']))):
            raise ValueError('Recovery must identify exactly its unresolved or unknown-usage failed attempt.')
    files = {name: digest(old_run/name) for name in ('calls.jsonl', 'outcomes.jsonl', 'scores.jsonl')
             if (old_run/name).exists()}
    if (original.events[-1]['sha256'] != evidence['ledger_chain_head']
            or state['unknown_usage_attempts'] != int(lost is not None)
            or state['bound_violations'] or state['model_errors']
            or evidence['preserved_files'] != files or (old_run/'checkpoint.pt').exists()):
        raise ValueError('Recovery evidence differs or needs checkpoint-aware migration.')
    if new_run.exists():
        raise ValueError('Recovery output exists; never replace a historical run.')
    from .study import _records, _bind_run, _scope
    old_outcomes, old_scores = _records(old_run, old, original)
    migration = dict(schema_version=1, old_plan_id=old['plan_id'], new_plan_id=new['plan_id'],
                     old_plan_path=str(Path(old_plan_path).resolve()), old_run_path=str(old_run.resolve()),
                     source_ledger_sha256=digest(old_run/'calls.jsonl'),
                     source_ledger_chain_head=original.events[-1]['sha256'],
                     evidence_sha256=digest(evidence_path), evidence_path=str(evidence_path.resolve()), original_attempt_ids=list(state['attempts']),
                     ambiguous_attempt=lost, ambiguous_slot=evidence['ambiguous_slot'],
                     original_physical_calls=state['physical_calls'],
                     known_cost_nano_usd=state['known_cost_nano_usd'],
                     reserved_exposure_nano_usd=state['reserved_exposure_nano_usd'])
    with writer(new_run):
        _bind_run(new_plan_path, new_run, new)
        scope_path = old_run/'benchmark_scope.json'
        if scope_path.exists():
            scope = json.loads(scope_path.read_text())
            expected = dict(plan_id=old['plan_id'], benchmark=scope['benchmark'],
                            keys=[item['key'] for item in old_items if item['benchmark'] == scope['benchmark']])
            if scope != expected:
                raise ValueError('Original benchmark scope differs from its frozen items.')
            _scope(new_run, dict(scope, plan_id=new['plan_id']))
        ledger = Ledger(new_run, new['plan_id'], new['config'], allow_abandoned=True)
        for event in original.events:
            fields = {k:v for k,v in event.items() if k not in {'identity', 'event', 'previous', 'sha256'}}
            fields['migration'] = dict(source_event_sha256=event['sha256'],
                                       source_ledger_sha256=migration['source_ledger_sha256'])
            ledger.append(event['event'], **fields)
        responses = ledger.inspect()['responses']
        outcomes = {}
        for key, row in old_outcomes.items():
            copied = {k:v for k,v in row.items() if k != 'sha256'}
            copied.update(plan_id=new['plan_id'], migration_source_sha256=row['sha256'],
                          final_response_sha256=responses[f"{new['phase']}/{key}/final"]['sha256'])
            copied['sha256'] = object_hash(copied)
            append_jsonl(new_run/'outcomes.jsonl', copied)
            outcomes[key] = copied
        for key, row in old_scores.items():
            copied = {k:v for k,v in row.items() if k != 'sha256'}
            copied.update(plan_id=new['plan_id'], migration_source_sha256=row['sha256'],
                          outcome_sha256=outcomes[key]['sha256'])
            copied['sha256'] = object_hash(copied)
            append_jsonl(new_run/'scores.jsonl', copied)
        after = ledger.inspect()
        if any(after[k] != state[k] for k in ('physical_calls', 'known_cost_nano_usd',
                                              'reserved_exposure_nano_usd', 'known_tokens', 'unknown_usage_attempts')):
            raise RuntimeError('Recovery staging changed prior accounting.')
        _records(new_run, new, ledger)
        shutil.copyfile(evidence_path, new_run/'interruption_evidence.json')
        poc.write_json(new_run/'migration.json', migration)
    return migration


def abandon(plan_path, run, evidence_path, authorization_file, *, stage='training'):
    """Explicitly retain the unknown charge; a later exact-slot restart remains required."""
    from .study import _authorization
    plan = check(plan_path)[0]
    _authorization(authorization_file, plan, stage)
    run, evidence_path = Path(run), Path(evidence_path)
    evidence = json.loads(evidence_path.read_text())
    migration = json.loads((run/'migration.json').read_text())
    _stopped(evidence['lost_process_pid'])
    if (evidence['ambiguous_attempt'] is None or plan['recovery_call_allowance'] < 1 or digest(evidence_path) != migration['evidence_sha256']
            or migration['new_plan_id'] != plan['plan_id']
            or migration['ambiguous_attempt'] != evidence['ambiguous_attempt']):
        raise ValueError('Abandonment lacks its exact plan/evidence binding.')
    with writer(run):
        ledger = Ledger(run, plan['plan_id'], plan['config'], allow_abandoned=True)
        return ledger.abandon(evidence['ambiguous_attempt'], evidence_sha256=digest(evidence_path),
                              authorization_sha256=digest(Path(authorization_file)),
                              reason='Verified interrupted writer exit; response unavailable. Retain full reservation; explicit replacement allowed by fresh recovery plan.')
