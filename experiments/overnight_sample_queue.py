"""Prepare offline, then explicitly launch the locked test queue from a terminal.

All eight methods run sequentially. Never expands the sample or retries a new
failure. Keep the Mac awake with caffeinate around the run command.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

from src import baselines_final as b
from src.method_execution import writer
from experiments import recover_baseline_sample as recovery

ROOT = b.ROOT
DEFAULT = ROOT / 'results/evaluation_queue_20261210_18h_v1'
ORDER = ('empty', 'fully_connected', 'dytopo', 'st_evo', 'agentprune', 'g_designer', 'dysco', 'todycomm')


def read(path):
    return json.loads(Path(path).read_text())


def prepare(folder):
    if folder.exists():
        raise ValueError('Use a fresh queue directory; existing plans are preserved.')
    folder.mkdir(parents=True)
    rows = []
    for method in ('empty', 'fully_connected'):
        target = folder / method / 'recovery'
        prior = ([recovery.BASE / 'recovery_20261210_empty_v1'] if method == 'empty' else [])
        result = recovery.prepare(method, target, prior)
        rows.append(dict(method=method, recovery=str(target), root=str(recovery.BASE / method),
                         remaining=result['unfinished_questions'], budget_nano_usd=40_000_000_000))

    from src.methods.dytopo import final as dt
    from src.methods.st_evo import final_plan as se
    from src.methods.agentprune import final_plan as ap
    from src.methods.g_designer import final as gd
    from src.methods.g_designer.policy import Policy
    from src.methods.dysco import final as ds
    from src.methods.todycomm import final as tc

    plan = ROOT / 'results/dytopo_sample_580/plan'
    dt.check(plan)
    rows.append(dict(method='dytopo', plan=str(plan), root=str(folder / 'dytopo/run'), budget_nano_usd=10_000_000_000))

    old = ROOT / 'results/st_evo_sample_580/plan'
    plan = folder / 'st_evo/plan'
    se.prepare(se.CONFIG, old / 'embeddings.json',
               {name: old / 'checkpoints' / f'{name}.pt' for name in b.poc.NAMES}, plan,
               rate_state_path=folder / 'st_evo/instance_rate_gate.json', sample=True)
    se.check(plan)
    rows.append(dict(method='st_evo', plan=str(plan), root=str(folder / 'st_evo/run'), budget_nano_usd=30_000_000_000))

    old = read(ROOT / 'results/agentprune_sample_580/plan/plan.json')
    plan = folder / 'agentprune/plan'
    ap.prepare(plan, bank_root=old['origin']['path'], budget_nano_usd=old['limits']['budget_nano_usd'], sample=True)
    ap.check(plan)
    rows.append(dict(method='agentprune', plan=str(plan), root=str(folder / 'agentprune/run'),
                     budget_nano_usd=old['limits']['budget_nano_usd']))

    old = read(ROOT / 'results/g_designer_sample_580/plan/manifest.json')
    plan = folder / 'g_designer/plan'
    gd.prepare(plan, checkpoints={name: value['path'] for name, value in old['checkpoints'].items()},
               policy=Policy(**old['policy']), budget_usd=b.poc.dollars(old['budget_nano_usd']), sample=True,
               **{k: old[k] for k in ('upstream_path', 'embedding_path', 'tool_context', 'tool_image', 'evaluator', 'generation')})
    gd.check(plan)
    rows.append(dict(method='g_designer', plan=str(plan), root=str(folder / 'g_designer/run'), budget_nano_usd=old['budget_nano_usd']))

    old = read(ROOT / 'results/dysco_humaneval_sample_v6/plan/manifest.json')
    plan = folder / 'dysco/plan'
    ds.prepare(old['config_path'], plan, sample=True, humaneval=True)
    ds.check(plan)
    rows.append(dict(method='dysco', plan=str(plan), root=str(folder / 'dysco/run'), budget_nano_usd=old['budget_nano_usd']))

    plan = ROOT / 'results/todycomm_sample_580/plan'
    value, _, _ = tc.check(plan)
    rows.append(dict(method='todycomm', plan=str(plan), root=str(folder / 'todycomm/run'),
                     budget_nano_usd=value['sample_budget_nano_usd']))
    # Freeze the orchestration as well as each native method's own plan contract.
    source = {}
    import shutil
    for path in recovery.source_files():
        relative = path.relative_to(ROOT)
        target = folder / 'source' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        source[str(relative)] = recovery.digest(target)
    packet = dict(schema=1, cohort='final_test_sample_580_v1', methods=rows, source=source,
                  policy='sequential_continue_to_next_independent_method_on_failure_no_automatic_retry',
                  budget_ceiling_nano_usd=sum(r['budget_nano_usd'] for r in rows),
                  provider_calls_made=0)
    packet['queue_id'] = b.poc.object_hash(packet)
    b.poc.write_json(folder / 'queue.json', packet)
    return packet


def load(folder):
    packet = read(folder / 'queue.json')
    if b.poc.object_hash({k: v for k, v in packet.items() if k != 'queue_id'}) != packet['queue_id']:
        raise ValueError('Queue hash mismatch.')
    if tuple(r['method'] for r in packet['methods']) != ORDER:
        raise ValueError('Queue method order mismatch.')
    for name, expected in packet['source'].items():
        if recovery.digest(ROOT / name) != expected or recovery.digest(folder / 'source' / name) != expected:
            raise ValueError(f'Source changed after preparation: {name}. Preserve this queue and prepare a fresh one.')
    return packet


def commands(row, receipt):
    """Build commands only; never constructs a backend or writes authorization."""
    method = row['method']
    def cmd(module, *parts):
        return [sys.executable, '-u', '-m', f'experiments.{module}', *map(str, parts)]
    if method in ('empty', 'fully_connected'):
        return [cmd('recover_baseline_sample', 'run', '--recovery', row['recovery'],
                    '--confirm-exact-failed-request-replacement')]
    plan, root = Path(row['plan']), Path(row['root'])
    if method == 'agentprune':
        result = []
        if not (root / 'run.json').exists():
            result.append(cmd('agentprune_final', 'initialize', '--plan', plan, '--run', root, '--backend', 'openai'))
        result += [cmd('agentprune_final', 'authorize', '--run', root, '--output', receipt,
                       '--funding-confirmed', '--rates-confirmed'),
                   cmd('agentprune_final', 'evaluate', '--run', root, '--backend', 'openai', '--authorization-file', receipt),
                   cmd('agentprune_final', 'score', '--run', root)]
        return result
    if method == 'todycomm':
        expiry = (datetime.now(timezone.utc) + timedelta(hours=23)).isoformat()
        return [cmd('todycomm', 'authorize-final-sample', '--plan', plan, '--run-root', root,
                    '--expires-at', expiry, '--confirm-funding', '--output', receipt),
                cmd('todycomm', 'run-final-sample', '--plan', plan, '--authorization', receipt, '--output', root)]
    module = method + '_final'
    stage = ['--stage', 'sample'] if method == 'st_evo' else []
    result = [cmd(module, 'authorize', '--plan', plan, '--output', receipt, '--funding-confirmed', *stage)]
    resume = ['--resume'] if method != 'st_evo' and (root / 'execution.json').exists() else []
    result.append(cmd(module, 'run', '--plan', plan, '--output', root, '--authorization-file', receipt, *stage, *resume))
    if method == 'dytopo':
        result.append(cmd(module, 'score', '--plan', plan, '--output', root))
    return result


def run(folder, *, funding, replacements):
    packet = load(folder)
    if not funding or not replacements:
        raise ValueError('Launching requires --funding-confirmed and --confirm-exact-failed-request-replacement.')
    status_path = folder / 'status.json'
    prior = read(status_path) if status_path.exists() else {}
    with writer(folder):
        for row in packet['methods']:
            method = row['method']
            if prior.get(method, {}).get('status') == 'complete':
                print(f'{method}: already complete; skipping.', flush=True)
                continue
            # A previously failed method needs a separately reviewed recovery, not a queue retry.
            if prior.get(method, {}).get('status') in {'failed', 'running'}:
                print(f'{method}: prior failed/interrupted launch requires review; moving to next method.', flush=True)
                continue
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
            receipt = folder / method / f'{stamp}_approval.json'
            log = folder / method / 'run.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            prior[method] = dict(status='running', log=str(log), started_at=stamp)
            b._write(status_path, prior)
            print(f'Starting {method}. Log: {log}', flush=True)
            code = 0
            with log.open('a') as handle:
                for command in commands(row, receipt):
                    handle.write('\n' + ' '.join(command) + '\n')
                    handle.flush()
                    code = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT).returncode
                    if code:
                        break
            prior[method].update(status='complete' if code == 0 else 'failed', exit_code=code)
            b._write(status_path, prior)
            print(f'{method}: {prior[method]["status"]} (exit {code}).', flush=True)
    return 1 if any(v['status'] != 'complete' for v in prior.values()) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'show', 'run'))
    parser.add_argument('--queue', type=Path, default=DEFAULT)
    parser.add_argument('--funding-confirmed', action='store_true')
    parser.add_argument('--confirm-exact-failed-request-replacement', action='store_true')
    args = parser.parse_args()
    folder = args.queue.resolve()
    try:
        if args.command == 'run':
            return run(folder, funding=args.funding_confirmed,
                       replacements=args.confirm_exact_failed_request_replacement)
        packet = prepare(folder) if args.command == 'prepare' else load(folder)
        print(json.dumps(dict(queue=str(folder), methods=[r['method'] for r in packet['methods']],
                              budget_ceiling_usd=b.poc.dollars(packet['budget_ceiling_nano_usd']),
                              provider_calls_made=0), indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        parser.exit(1, f'Queue stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
