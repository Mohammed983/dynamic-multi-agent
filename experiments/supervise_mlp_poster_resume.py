"""Supervisor: resume an MLP poster journal, issuing explicit one-slot recoveries on hangs.

Each blocked attempt gets its own recovery plan + approval receipt. Historical
unknown-usage reservations are retained. Stops after max_recoveries or completion.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from src import baselines_final as base
from src import mlp_final as mlp
from src.method_execution import Ledger


def outcome_count(run):
    return len(list((Path(run) / 'outcomes').glob('*.json')))


def blocked(run, plan_id, config):
    state = Ledger(run, plan_id, config, allow_abandoned=True).inspect()
    return [a for a in state['attempts'].values() if a['status'] not in {'response', 'abandoned'}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--max-recoveries', type=int, default=30)
    parser.add_argument('--stall-seconds', type=int, default=180)
    args = parser.parse_args()
    root = args.output_root.resolve()
    plan = args.plan.resolve()
    run = args.run.resolve()
    manifest, public = mlp.check(plan)
    config = mlp._ledger_config(manifest)
    selected = manifest['poster_keys']
    py = sys.executable
    def all_recovery_dirs():
        return sorted(p for p in root.glob('recovery_slot*')
                      if p.is_dir() and (p / 'recovery.json').is_file())

    def applied_recoveries():
        state = Ledger(run, manifest['plan_id'], config, allow_abandoned=True).inspect()
        abandoned = {a for a, row in state['attempts'].items() if row['status'] == 'abandoned'}
        applied = []
        for folder in all_recovery_dirs():
            plan_row = json.loads((folder / 'recovery.json').read_text())
            if plan_row['attempt'] in abandoned:
                applied.append(folder)
        return applied

    def pending_recovery_for(attempt):
        abandoned = {a for a, row in Ledger(run, manifest['plan_id'], config,
                                            allow_abandoned=True).inspect()['attempts'].items()
                     if row['status'] == 'abandoned'}
        for folder in all_recovery_dirs():
            plan_row = json.loads((folder / 'recovery.json').read_text())
            if plan_row['attempt'] == attempt and attempt not in abandoned:
                return folder
        return None

    round_no = 0
    while True:
        round_no += 1
        pending = [k for k in selected if not base._outcome_path(run, k).is_file()]
        scores_missing = [k for k in selected if not base._score_path(run, k).is_file()]
        applied = applied_recoveries()
        print(json.dumps(dict(event='loop', round=round_no, outcomes=outcome_count(run),
                              pending=len(pending), scores_missing=len(scores_missing),
                              applied_recoveries=len(applied))), flush=True)
        if not pending and not scores_missing:
            report = mlp.report(run)
            print(json.dumps(report, indent=2, allow_nan=False), flush=True)
            return 0
        stuck = blocked(run, manifest['plan_id'], config)
        if stuck:
            attempt = stuck[0]['start']['attempt']
            out = pending_recovery_for(attempt)
            if out is None:
                if len(applied) >= args.max_recoveries:
                    print('Supervisor stopped: max recoveries reached.', file=sys.stderr)
                    return 1
                n = len(all_recovery_dirs()) + 1
                out = root / f'recovery_slot{n}'
                if out.exists():
                    print(f'Supervisor stopped: recovery path exists {out}', file=sys.stderr)
                    return 1
                cmd = [py, 'experiments/recover_mlp_poster_slot.py', 'prepare',
                       '--plan', str(plan), '--run', str(run), '--output', str(out)]
                for prior in applied:
                    cmd.extend(['--prior-recovery', str(prior)])
                subprocess.check_call(cmd)
                auth = root / f'recovery_slot{n}_approval.json'
                subprocess.check_call([py, 'experiments/recover_mlp_poster_slot.py', 'authorize',
                                       '--recovery', str(out), '--output', str(auth)])
                print(json.dumps(dict(event='recovery_prepared', path=str(out),
                                      slot=stuck[0]['start']['slot'])), flush=True)
            else:
                auth = root / f'{out.name}_approval.json'
                if not auth.is_file():
                    subprocess.check_call([py, 'experiments/recover_mlp_poster_slot.py', 'authorize',
                                           '--recovery', str(out), '--output', str(auth)])
                print(json.dumps(dict(event='recovery_reuse', path=str(out),
                                      slot=stuck[0]['start']['slot'])), flush=True)
            poster_auth = root / f'poster_resume_{out.name}_approval.json'
            if poster_auth.exists():
                poster_auth = root / f'poster_resume_{out.name}_{round_no}_approval.json'
            subprocess.check_call([py, 'experiments/mlp_final.py', 'authorize',
                                   '--plan', str(plan), '--output', str(poster_auth),
                                   '--stage', 'poster', '--funding-confirmed'])
            before = outcome_count(run)
            started = time.time()
            proc = subprocess.Popen([py, '-u', 'experiments/recover_mlp_poster_slot.py', 'run',
                                     '--plan', str(plan), '--run', str(run),
                                     '--recovery', str(out), '--authorization', str(auth),
                                     '--poster-authorization', str(poster_auth)])
            while proc.poll() is None:
                time.sleep(15)
                now = outcome_count(run)
                if now > before:
                    before = now
                    started = time.time()
                elif time.time() - started > args.stall_seconds and blocked(run, manifest['plan_id'], config):
                    print(json.dumps(dict(event='stall_kill', outcomes=now)), flush=True)
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
            print(json.dumps(dict(event='recovery_run_exit', path=str(out), returncode=proc.returncode,
                                  outcomes=outcome_count(run))), flush=True)
            continue
        # No blocked attempt but work remains: resume with latest applied recovery ledger.
        poster_auth = root / f'poster_supervisor_{round_no}_approval.json'
        subprocess.check_call([py, 'experiments/mlp_final.py', 'authorize',
                               '--plan', str(plan), '--output', str(poster_auth),
                               '--stage', 'poster', '--funding-confirmed'])
        before = outcome_count(run)
        started = time.time()
        if applied:
            latest = applied[-1]
            auth = root / f'{latest.name}_approval.json'
            proc = subprocess.Popen([py, '-u', 'experiments/recover_mlp_poster_slot.py', 'run',
                                     '--plan', str(plan), '--run', str(run),
                                     '--recovery', str(latest), '--authorization', str(auth),
                                     '--poster-authorization', str(poster_auth)])
        else:
            proc = subprocess.Popen([py, '-u', 'experiments/mlp_final.py', 'run',
                                     '--plan', str(plan), '--output', str(run),
                                     '--authorization', str(poster_auth),
                                     '--stage', 'poster', '--resume'])
        while proc.poll() is None:
            time.sleep(15)
            now = outcome_count(run)
            if now > before:
                before = now
                started = time.time()
            elif time.time() - started > args.stall_seconds and blocked(run, manifest['plan_id'], config):
                print(json.dumps(dict(event='stall_kill', outcomes=now)), flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
        print(json.dumps(dict(event='run_exit', returncode=proc.returncode,
                              outcomes=outcome_count(run))), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
