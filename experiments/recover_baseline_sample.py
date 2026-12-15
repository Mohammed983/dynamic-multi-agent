"""Offline preparation and explicitly authorized recovery of one failed baseline call.

Never changes old journal rows, retries a second failure, or resets the budget.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

from src import baselines_final as b
from src.method_execution import Ledger
from experiments.baselines_sample_progress import _print_progress

BASE = b.ROOT / 'results/baselines_sample_580'
METHODS = ('empty', 'fully_connected', 'static_sparse')


def source_files():
    return sorted(p for folder in ('src', 'experiments', 'configs')
                  for p in (b.ROOT / folder).rglob('*')
                  if p.is_file() and p.suffix in {'.py', '.yaml', '.json'}
                  and '__pycache__' not in p.parts)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(method, output, prior_recoveries=()):
    manifest, public = b.check(BASE / 'plan')
    root = BASE / method
    if (root / 'writer.lock').exists():
        raise ValueError('Run has a writer lock; stop the active writer before preparing recovery.')
    state = Ledger(root, manifest['plan_id'], b._ledger_config(manifest, method),
                   allow_abandoned=bool(prior_recoveries)).inspect()
    prior_dispositions = {}
    for folder in prior_recoveries:
        prior = load_plan(Path(folder), current=False)
        auth = Path(folder) / 'recovery_approval.json'
        if (prior['method'] != method or prior['plan_id'] != manifest['plan_id']
                or b.poc.read_json(auth) != dict(recovery_id=prior['recovery_id'], exact_replacement_confirmed=True)):
            raise ValueError('Prior recovery identity/authorization mismatch.')
        prior_dispositions.update(prior.get('prior_dispositions', {}))
        prior_dispositions[prior['attempt']] = dict(evidence_sha256=prior['parent_head'],
                                                   authorization_sha256=digest(auth))
    abandoned = {attempt: a for attempt, a in state['attempts'].items() if a['status'] == 'abandoned'}
    if set(abandoned) != set(prior_dispositions) or any(
            any(a['outcome'].get(k) != v for k, v in prior_dispositions[attempt].items())
            for attempt, a in abandoned.items()):
        raise ValueError('Every historical disposition requires its original recovery plan and authorization.')
    failed = [a for a in state['attempts'].values() if a['status'] not in {'response', 'abandoned'}]
    if (len(failed) != 1 or failed[0]['status'] != 'failed'
            or failed[0]['outcome'].get('usage') is not None
            or state['bound_violations'] or state['model_errors']):
        raise ValueError('Recovery requires exactly one known failed attempt with unknown usage and no violations.')
    failure = failed[0]
    selected = b.selection(manifest, public, 'sample')
    pending = [key for key in selected if not b._outcome_path(root, key).exists()]
    if not pending or failure['start']['slot'] not in b.slots(
            method, next(row for row in public if row['key'] == pending[0]), manifest['settings']):
        raise ValueError('Failure is not in the first unfinished question.')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for path in source_files():
        relative = path.relative_to(b.ROOT)
        target = output / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[str(relative)] = digest(target)
    plan = dict(schema_version=1, method=method, plan_id=manifest['plan_id'], root=str(root.resolve()),
                parent_head=failure['outcome']['sha256'], attempt=failure['start']['attempt'],
                slot=failure['start']['slot'], request_sha256=failure['start']['request_sha256'],
                held_reservation=failure['start']['reservation'], source_hashes=hashes,
                prior_dispositions=prior_dispositions,
                policy='one_exact_replacement_replay_committed_responses_retain_unknown_charge_stop_on_new_failure')
    plan['recovery_id'] = b.poc.object_hash(plan)
    b.poc.write_json(output / 'recovery.json', plan)
    return dict(method=method, recovery=str(output), unfinished_questions=len(pending),
                failed_slot=plan['slot'], provider_calls_made=0)


def load_plan(folder, *, current=True):
    plan = b.poc.read_json(folder / 'recovery.json')
    if b.poc.object_hash({k: v for k, v in plan.items() if k != 'recovery_id'}) != plan['recovery_id']:
        raise ValueError('Recovery plan hash mismatch.')
    if plan['method'] not in METHODS or Path(plan['root']) != (BASE / plan['method']).resolve():
        raise ValueError('Recovery method/output mismatch.')
    for name, expected in plan['source_hashes'].items():
        if (current and digest(b.ROOT / name) != expected) or digest(folder / 'source' / name) != expected:
            raise ValueError(f'Source changed since recovery preparation: {name}. Prepare a fresh plan.')
    return plan


def recovery_factory(plan, authorization_sha256):
    class RecoveryLedger(Ledger):
        def __init__(self, root, identity, config):
            super().__init__(root, identity, config, allow_abandoned=True)
            if str(Path(root).resolve()) != plan['root'] or identity != plan['plan_id']:
                raise ValueError('Recovery ledger identity mismatch.')
            events = self.events
            heads = [i for i, e in enumerate(events) if e['sha256'] == plan['parent_head']]
            if len(heads) != 1:
                raise ValueError('Original failure evidence missing.')
            state = self.inspect()
            historical = {attempt: a for attempt, a in state['attempts'].items()
                          if a['status'] == 'abandoned' and attempt != plan['attempt']}
            approved = plan.get('prior_dispositions', {})
            if set(historical) != set(approved) or any(
                    any(a['outcome'].get(k) != v for k, v in approved[attempt].items())
                    for attempt, a in historical.items()):
                raise ValueError('Unbound historical recovery disposition.')
            failed = state['attempts'].get(plan['attempt'])
            if (failed is None or failed['start']['slot'] != plan['slot']
                    or failed['start']['request_sha256'] != plan['request_sha256']
                    or failed['start']['reservation'] != plan['held_reservation']):
                raise ValueError('Recovery attempt binding mismatch.')
            if failed['status'] == 'failed':
                if heads[0] != len(events) - 1:
                    raise ValueError('Journal changed after recovery preparation.')
                self.abandon(plan['attempt'], evidence_sha256=plan['parent_head'],
                             authorization_sha256=authorization_sha256,
                             reason=f"Explicit single-call recovery {plan['recovery_id']}; retain original reservation")
            elif failed['status'] != 'abandoned':
                raise ValueError('Unexpected original failure disposition.')
            disposition = self.inspect()['attempts'][plan['attempt']]['outcome']
            if disposition['authorization_sha256'] != authorization_sha256:
                raise ValueError('Original recovery authorization mismatch.')
            # One replacement total. A second failed or ambiguous attempt stays blocked.
            replacements = [a for a in self.inspect()['attempts'].values()
                            if a['start'].get('parent') == plan['attempt']]
            if len(replacements) > 1 or any(a['status'] != 'response' for a in replacements):
                raise ValueError('Replacement failed or is unresolved. No further replacement authorized.')

        def call(self, slot, request, backend, **kwargs):
            if slot == plan['slot']:
                if b.poc.object_hash(asdict(request)) != plan['request_sha256']:
                    raise ValueError('Recovery prompt changed.')
                kwargs['restart'] = True
            return super().call(slot, request, backend, **kwargs)
    return RecoveryLedger


def run(folder, confirmed):
    plan = load_plan(folder)
    method = plan['method']
    if not confirmed:
        raise ValueError('Use --confirm-exact-failed-request-replacement to authorize paid continuation and one replacement.')
    # Keep the first recovery authorization immutable across later clean resumes.
    original = folder / 'recovery_approval.json'
    if not original.exists():
        b.poc.write_json(original, dict(recovery_id=plan['recovery_id'], exact_replacement_confirmed=True))
        original.chmod(0o600)
    if b.poc.read_json(original) != dict(recovery_id=plan['recovery_id'], exact_replacement_confirmed=True):
        raise ValueError('Recovery authorization mismatch.')
    # A fresh six-hour funding receipt per launch; never overwrite a receipt.
    from datetime import datetime, timezone
    receipt_path = folder / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '_approval.json')
    b.authorize(BASE / 'plan', receipt_path, method=method, stage='sample', funding_confirmed=True)
    result = b.run(BASE / 'plan', plan['root'], receipt_path, method, stage='sample', resume=True,
                   ledger_factory=recovery_factory(plan, digest(original)), progress=_print_progress)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prior-recovery', type=Path, action='append', default=[])
    p = sub.add_parser('run')
    p.add_argument('--recovery', type=Path, required=True)
    p.add_argument('--confirm-exact-failed-request-replacement', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            print(json.dumps(prepare(args.method, args.output, args.prior_recovery), indent=2))
        else:
            run(args.recovery.resolve(), args.confirm_exact_failed_request_replacement)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f'Recovery stopped: {exc}\n')


if __name__ == '__main__':
    main()
