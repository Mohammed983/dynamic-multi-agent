"""Explicit one-slot recovery for an MLP poster journal with unknown-usage failure.

Retains the original reservation charge. Does not invent usage. One replacement only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from src import mlp_final as mlp
from src import single_agent_poc as poc
from src.method_execution import Ledger


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(plan, root, output, prior_recoveries=()):
    manifest, _ = mlp.check(plan)
    root = Path(root).resolve()
    state = Ledger(root, manifest['plan_id'], mlp._ledger_config(manifest),
                   allow_abandoned=bool(prior_recoveries)).inspect()
    prior_dispositions = {}
    for folder in prior_recoveries:
        prior = poc.read_json(Path(folder) / 'recovery.json')
        auth = Path(folder).parent / f'{Path(folder).name}_approval.json'
        if not auth.is_file():
            auth = Path(str(folder) + '_approval.json')
        if (prior['method'] != 'mlp' or prior['plan_id'] != manifest['plan_id']
                or poc.read_json(auth) != dict(recovery_id=prior['recovery_id'],
                                              exact_replacement_confirmed=True)):
            raise ValueError('Prior recovery identity/authorization mismatch.')
        prior_dispositions.update(prior.get('prior_dispositions', {}))
        prior_dispositions[prior['attempt']] = dict(
            evidence_sha256=prior['parent_head'], authorization_sha256=digest(auth))
    abandoned = {attempt: a for attempt, a in state['attempts'].items() if a['status'] == 'abandoned'}
    if set(abandoned) != set(prior_dispositions) or any(
            any(a['outcome'].get(k) != v for k, v in prior_dispositions[attempt].items())
            for attempt, a in abandoned.items()):
        raise ValueError('Every historical disposition requires its original recovery plan and authorization.')
    blocked = [a for a in state['attempts'].values() if a['status'] not in {'response', 'abandoned'}]
    if len(blocked) != 1 or state['bound_violations'] or state['model_errors']:
        raise ValueError('Recovery requires exactly one blocked attempt and no bound/model errors.')
    failure = blocked[0]
    if failure['status'] == 'failed' and failure['outcome'].get('usage') is not None:
        raise ValueError('Failed attempt has known usage; do not abandon it as unknown.')
    if failure['status'] not in {'failed', 'dispatched'}:
        raise ValueError(f'Unsupported blocked status for recovery: {failure["status"]}.')
    evidence_sha = (failure['outcome']['sha256'] if failure['status'] == 'failed'
                    else failure['start']['sha256'])
    # For dispatched (no failure event yet), parent_head is the reserved/start event sha.
    if failure['status'] == 'dispatched':
        # Prefer the dispatched event hash when present in the journal tail.
        events = Ledger(root, manifest['plan_id'], mlp._ledger_config(manifest),
                        allow_abandoned=True).events
        matches = [e for e in events
                   if e.get('event') == 'dispatched' and e.get('attempt') == failure['start']['attempt']]
        if len(matches) != 1:
            raise ValueError('Could not bind dispatched attempt evidence.')
        evidence_sha = matches[0]['sha256']
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    recovery = dict(
        schema_version=1, method='mlp', plan_id=manifest['plan_id'], root=str(root),
        parent_head=evidence_sha, attempt=failure['start']['attempt'],
        slot=failure['start']['slot'], request_sha256=failure['start']['request_sha256'],
        held_reservation=failure['start']['reservation'],
        blocked_status=failure['status'],
        prior_dispositions=prior_dispositions,
        policy='one_exact_replacement_replay_committed_responses_retain_unknown_charge')
    recovery['recovery_id'] = poc.object_hash(recovery)
    poc.write_json(output / 'recovery.json', recovery)
    return dict(recovery_id=recovery['recovery_id'], slot=recovery['slot'],
                attempt=recovery['attempt'], blocked_status=failure['status'],
                provider_calls_made=0)


def authorize(recovery_dir, output):
    recovery = poc.read_json(Path(recovery_dir) / 'recovery.json')
    if poc.object_hash({k: v for k, v in recovery.items() if k != 'recovery_id'}) != recovery['recovery_id']:
        raise ValueError('Recovery plan hash mismatch.')
    output = Path(output)
    if not output.name.endswith('_approval.json') or output.exists():
        raise ValueError('Use a fresh ignored filename ending in _approval.json.')
    receipt = dict(recovery_id=recovery['recovery_id'], exact_replacement_confirmed=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    poc.write_json(output, receipt)
    output.chmod(0o600)
    return dict(authorization_file=str(output), recovery_id=recovery['recovery_id'],
                provider_calls_made=0)


def recovery_ledger(plan, authorization_sha256):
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
            if failed['status'] in {'failed', 'dispatched'}:
                if heads[0] != len(events) - 1 and failed['status'] == 'failed':
                    raise ValueError('Journal changed after recovery preparation.')
                if failed['status'] == 'dispatched' and events[-1]['sha256'] != plan['parent_head']:
                    # Allow intervening abandoned/response events only when recovering a hang
                    # after kill; require the dispatch evidence itself still present.
                    if events[heads[0]].get('event') != 'dispatched':
                        raise ValueError('Dispatched evidence mismatch.')
                self.abandon(plan['attempt'], evidence_sha256=plan['parent_head'],
                             authorization_sha256=authorization_sha256,
                             reason=f"Explicit single-call recovery {plan['recovery_id']}; retain original reservation")
            elif failed['status'] != 'abandoned':
                raise ValueError('Unexpected original failure disposition.')
            replacements = [a for a in self.inspect()['attempts'].values()
                            if a['start'].get('parent') == plan['attempt']]
            if len(replacements) > 1:
                raise ValueError('Replacement failed or is unresolved. No further replacement authorized.')
            if len(replacements) == 1 and replacements[0]['status'] != 'response':
                raise ValueError('Replacement failed or is unresolved. No further replacement authorized.')

        def call(self, slot, request, backend, **kwargs):
            if slot == plan['slot']:
                if poc.object_hash(asdict(request)) != plan['request_sha256']:
                    raise ValueError('Recovery prompt changed.')
                kwargs['restart'] = True
            return super().call(slot, request, backend, **kwargs)

    return RecoveryLedger


def run(plan_path, run_root, recovery_dir, authorization, poster_authorization):
    recovery = poc.read_json(Path(recovery_dir) / 'recovery.json')
    if poc.object_hash({k: v for k, v in recovery.items() if k != 'recovery_id'}) != recovery['recovery_id']:
        raise ValueError('Recovery plan hash mismatch.')
    auth = poc.read_json(authorization)
    if auth != dict(recovery_id=recovery['recovery_id'], exact_replacement_confirmed=True):
        raise ValueError('Recovery authorization mismatch.')
    factory = recovery_ledger(recovery, digest(authorization))
    return mlp.run(plan_path, run_root, poster_authorization, stage='poster', resume=True,
                   ledger_factory=factory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--plan', type=Path, required=True)
    prep.add_argument('--run', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--prior-recovery', type=Path, action='append', default=[])
    auth = commands.add_parser('authorize')
    auth.add_argument('--recovery', type=Path, required=True)
    auth.add_argument('--output', type=Path, required=True)
    go = commands.add_parser('run')
    go.add_argument('--plan', type=Path, required=True)
    go.add_argument('--run', type=Path, required=True)
    go.add_argument('--recovery', type=Path, required=True)
    go.add_argument('--authorization', type=Path, required=True)
    go.add_argument('--poster-authorization', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'prepare':
            result = prepare(args.plan, args.run, args.output, prior_recoveries=args.prior_recovery)
        elif args.command == 'authorize':
            result = authorize(args.recovery, args.output)
        else:
            result = run(args.plan, args.run, args.recovery, args.authorization,
                         args.poster_authorization)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f'MLP poster slot recovery stopped: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
