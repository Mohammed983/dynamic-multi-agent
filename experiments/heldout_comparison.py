"""Run the 13 held-out comparison methods from a normal terminal.

One file, one command. Each method keeps its own output directory and the
journal its existing runner already writes. Run the same command again after a
crash: completed questions stay, and a provider call that failed with unknown
usage is not retried by this driver.

Passing no funding flag sends nothing. ``--funding-confirmed`` is the spend
switch. The seven baselines share ``experiments/baselines_final.py``. The
December 1 "Random Sparse Graph" slot is the fixed ``static_sparse`` edges;
this file does not sample a graph.

Examples, from the repository root, using the project virtualenv:

    .venv/bin/python experiments/heldout_comparison.py status
    .venv/bin/python experiments/heldout_comparison.py run --method dytopo --funding-confirmed
    .venv/bin/python experiments/heldout_comparison.py run --method st_evo --stage remaining --funding-confirmed
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DRIVER = ROOT / 'results' / 'heldout_comparison'

# Prepared plans named by the experiment protocol. Do not point these at an
# older directory with the same method name.
PLANS = {
    'dysco': ROOT / 'results/dysco_final_test_v1/plan',
    'dytopo': ROOT / 'results/dytopo_final_test_v1/plan',
    'g_designer': ROOT / 'results/g_designer_final_parallel_v2/plan',
    'agentprune': ROOT / 'results/agentprune/final_test_v2',
    'st_evo': ROOT / 'results/st_evo_final_test_v1/plan',
    'todycomm': ROOT / 'results/todycomm/final_test_2286_v1/plan',
}
ST_EVO_SMOKE = ROOT / 'results/st_evo_final_test_v1/smoke_run'
ST_EVO_SMOKE_RECEIPT = ROOT / 'results/st_evo_final_test_v1/final_smoke_approval.json'
TODYCOMM_SMOKE = ROOT / 'results/todycomm/final_test_2286_v1/smoke_run'
TODYCOMM_SMOKE_RECEIPT = ROOT / 'results/todycomm/final_test_2286_v1/smoke_approval.json'
G_DESIGNER_RUN = ROOT / 'results/g_designer_final_parallel_v2/run'


class Stop(Exception):
    """A local refusal. No provider client has been constructed by this driver."""


BASELINES = {'vanilla', 'cot', 'self_consistency', 'fully_connected', 'empty', 'ring', 'static_sparse'}


def methods():
    """The December 1 comparison list, in that order. Thirteen slots."""
    return (
        ('vanilla', 'Vanilla', None),
        ('cot', 'Chain-of-Thought', None),
        ('self_consistency', 'Self-Consistency', None),
        ('fully_connected', 'Fully Connected', None),
        ('empty', 'Empty Graph', None),
        ('ring', 'Ring', None),
        ('static_sparse', 'Random Sparse Graph', None),
        ('dysco', 'DySCo', None),
        ('dytopo', 'DyTopo', None),
        ('todycomm', 'TodyComm', None),
        ('st_evo', 'ST-EVO', None),
        ('g_designer', 'G-Designer', None),
        ('agentprune', 'AgentPrune', None),
    )


def _run_dir(name):
    if name == 'st_evo':
        return ST_EVO_SMOKE
    if name == 'todycomm':
        return TODYCOMM_SMOKE
    if name == 'g_designer':
        return G_DESIGNER_RUN
    return DRIVER / name / 'run'


def _receipt(name, stage):
    if name == 'st_evo' and stage == 'smoke':
        return ST_EVO_SMOKE_RECEIPT
    if name == 'todycomm':
        return TODYCOMM_SMOKE_RECEIPT
    leaf = 'remaining_approval.json' if stage == 'remaining' else 'final_approval.json'
    return DRIVER / name / leaf


def _argv(*parts):
    return [PY, *[str(part) for part in parts]]


def _todycomm_smoke_available():
    probe = subprocess.run(
        [PY, str(ROOT / 'experiments/todycomm.py'), 'run-final-smoke', '--help'],
        cwd=ROOT, capture_output=True, text=True)
    return probe.returncode == 0 and 'unrecognized arguments' not in (probe.stderr or '').lower()


def steps(name, *, funding_confirmed, stage):
    """Provider commands for one method. Raises Stop before any command is launched."""
    known = {row[0]: row for row in methods()}
    if name not in known:
        raise Stop(f'Unknown method {name!r}. Use status to see the 13 names.')
    _, title, reason = known[name]
    if reason is not None:
        raise Stop(f'{title}: {reason}')
    if name in BASELINES:
        if stage not in {'smoke', 'poster', 'remaining'}:
            raise Stop(f'{title} needs --stage smoke, --stage poster, or --stage remaining. No request was sent.')
        if not funding_confirmed:
            raise Stop(f'{title} sends provider calls. Pass --funding-confirmed. No request was sent.')
        from datetime import datetime, timezone
        plan = DRIVER / 'plan'
        receipt_name = {'remaining': 'remaining_approval.json', 'poster': 'poster_approval.json'}.get(
            stage, 'smoke_approval.json')
        receipt = DRIVER / name / receipt_name
        run_dir = _run_dir(name)
        commands = []
        if not (plan / 'manifest.json').is_file():
            commands.append(_argv('experiments/baselines_final.py', 'prepare', '--output', plan,
                                  '--checked-at', datetime.now(timezone.utc).isoformat()))
        if not receipt.exists():
            commands.append(_argv('experiments/baselines_final.py', 'authorize', '--plan', plan,
                                  '--output', receipt, '--method', name, '--stage', stage,
                                  '--funding-confirmed'))
        command = _argv('experiments/baselines_final.py', 'run', '--plan', plan, '--output', run_dir,
                        '--authorization', receipt, '--method', name, '--stage', stage)
        if (run_dir / 'execution.json').is_file():
            command.append('--resume')
        commands.append(command)
        return commands
    if name == 'todycomm':
        if stage == 'remaining':
            raise Stop('TodyComm remaining 2,274 questions are not authorized. Smoke is the only runnable stage.')
        if not _todycomm_smoke_available():
            raise Stop('TodyComm final-smoke command is on branch initial-implementation. '
                       'This checkout cannot launch it.')
        if (TODYCOMM_SMOKE / 'smoke_review.json').is_file() and stage != 'smoke':
            return [_argv('experiments/todycomm.py', 'report-final-smoke', '--run-root', TODYCOMM_SMOKE)]
        if not funding_confirmed and not (TODYCOMM_SMOKE / 'execution.json').is_file():
            raise Stop('TodyComm smoke has no journal here. Pass --funding-confirmed to authorize the $5 smoke.')
        return [_argv('experiments/todycomm.py', 'run-final-smoke', '--plan', PLANS['todycomm'],
                      '--authorization', TODYCOMM_SMOKE_RECEIPT, '--output', TODYCOMM_SMOKE)]
    if name == 'st_evo':
        if stage not in {'smoke', 'remaining'}:
            raise Stop('ST-EVO smoke already has a journal. Pass --stage smoke to resume it, '
                       'or --stage remaining --funding-confirmed for the other 2,274.')
        if stage == 'smoke':
            if not ST_EVO_SMOKE_RECEIPT.is_file():
                raise Stop('ST-EVO smoke receipt is missing. Refusing to write a replacement over the historical smoke.')
            return [_argv('experiments/st_evo_final.py', 'run', '--plan', PLANS['st_evo'],
                          '--output', ST_EVO_SMOKE, '--stage', 'smoke',
                          '--authorization-file', ST_EVO_SMOKE_RECEIPT)]
        if not funding_confirmed:
            raise Stop('ST-EVO remaining is a separate spend. Pass --funding-confirmed. No request was sent.')
        receipt = _receipt('st_evo', 'remaining')
        commands = []
        if not receipt.exists():
            commands.append(_argv('experiments/st_evo_final.py', 'authorize', '--plan', PLANS['st_evo'],
                                  '--output', receipt, '--stage', 'remaining',
                                  '--funding-confirmed', '--smoke-reviewed'))
        commands.append(_argv('experiments/st_evo_final.py', 'run', '--plan', PLANS['st_evo'],
                              '--output', ST_EVO_SMOKE, '--stage', 'remaining',
                              '--authorization-file', receipt))
        return commands
    if not funding_confirmed:
        raise Stop(f'{title} sends provider calls. Pass --funding-confirmed. No request was sent.')
    run = _run_dir(name)
    receipt = _receipt(name, 'final')
    if name == 'dysco':
        commands = []
        if not receipt.exists():
            commands.append(_argv('experiments/dysco_final.py', 'authorize', '--plan', PLANS['dysco'],
                                  '--output', receipt, '--funding-confirmed'))
        command = _argv('experiments/dysco_final.py', 'run', '--plan', PLANS['dysco'],
                        '--output', run, '--authorization-file', receipt)
        if (run / 'execution.json').is_file():
            command.append('--resume')
        commands.append(command)
        return commands
    if name == 'dytopo':
        commands = []
        if not receipt.exists():
            commands.append(_argv('experiments/dytopo_final.py', 'authorize', '--plan', PLANS['dytopo'],
                                  '--output', receipt, '--funding-confirmed'))
        command = _argv('experiments/dytopo_final.py', 'run', '--plan', PLANS['dytopo'],
                        '--output', run, '--authorization-file', receipt)
        if (run / 'execution.json').is_file():
            command.append('--resume')
        commands.append(command)
        return commands
    if name == 'g_designer':
        commands = []
        if not receipt.exists():
            commands.append(_argv('experiments/g_designer_final.py', 'authorize', '--plan', PLANS['g_designer'],
                                  '--output', receipt, '--funding-confirmed'))
        command = _argv('experiments/g_designer_final.py', 'run', '--plan', PLANS['g_designer'],
                        '--output', G_DESIGNER_RUN, '--authorization-file', receipt)
        if (G_DESIGNER_RUN / 'execution.json').is_file():
            command.append('--resume')
        commands.append(command)
        return commands
    if name == 'agentprune':
        commands = []
        if not (run / 'run.json').is_file():
            if run.exists():
                raise Stop(f'AgentPrune run directory exists without run.json: {run}. Leaving it untouched.')
            commands.append(_argv('experiments/agentprune_final.py', 'initialize',
                                  '--plan', PLANS['agentprune'], '--run', run, '--backend', 'openai'))
        if not receipt.exists():
            commands.append(_argv('experiments/agentprune_final.py', 'authorize', '--run', run,
                                  '--output', receipt, '--funding-confirmed', '--rates-confirmed'))
        commands.append(_argv('experiments/agentprune_final.py', 'evaluate', '--run', run,
                              '--backend', 'openai', '--authorization-file', receipt))
        return commands
    raise Stop(f'{title} has no launch sequence.')


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def release_dead_writer_lock(run_dir):
    """Remove writer.lock only when its recorded pid is gone. A live pid is left alone."""
    lock = Path(run_dir) / 'writer.lock'
    if not lock.is_file():
        return None
    text = lock.read_text(encoding='utf-8').strip()
    if not text.isdigit():
        raise Stop(f'{lock} has no pid. Not deleting it.')
    pid = int(text)
    if _pid_alive(pid):
        raise Stop(f'{lock} is held by live pid {pid}. Not starting a second writer.')
    lock.unlink()
    return pid


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def _load_state():
    path = DRIVER / 'state.json'
    if not path.is_file():
        return {'schema': 1, 'methods': {}}
    return json.loads(path.read_text(encoding='utf-8'))


def _save_state(state):
    _atomic_json(DRIVER / 'state.json', state)


def _claim(name):
    DRIVER.mkdir(parents=True, exist_ok=True)
    claim = DRIVER / f'{name}.driver.json'
    if claim.is_file():
        row = json.loads(claim.read_text(encoding='utf-8'))
        if _pid_alive(int(row['pid'])):
            raise Stop(f'{name} driver pid {row["pid"]} is still running.')
    _atomic_json(claim, {'pid': os.getpid(), 'started': time.time()})
    return claim


def execute(name, commands):
    """Run commands in order. A non-zero exit is recorded and nothing after it starts."""
    log = DRIVER / name / 'driver.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    claim = _claim(name)
    state = _load_state()
    row = state['methods'].setdefault(name, {})
    row.update(status='running', pid=os.getpid(), started=time.time(), commands=commands)
    _save_state(state)
    code = 0
    try:
        for command in commands:
            with log.open('a', encoding='utf-8') as handle:
                handle.write(f'\n# {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {" ".join(command)}\n')
                handle.flush()
                env = os.environ.copy()
                root = str(ROOT)
                env['PYTHONPATH'] = root if not env.get('PYTHONPATH') else root + os.pathsep + env['PYTHONPATH']
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            code = completed.returncode
            if code != 0:
                break
        row.update(status='complete' if code == 0 else 'stopped', exit_code=code, finished=time.time())
        _save_state(state)
        return code
    except KeyboardInterrupt:
        row.update(status='interrupted', exit_code=130, finished=time.time())
        _save_state(state)
        raise
    finally:
        claim.unlink(missing_ok=True)


def status_rows():
    rows = []
    for name, title, reason in methods():
        run = _run_dir(name)
        lock = run / 'writer.lock'
        lock_state = 'absent'
        if lock.is_file():
            text = lock.read_text(encoding='utf-8').strip()
            lock_state = f'live:{text}' if text.isdigit() and _pid_alive(int(text)) else f'dead:{text or "unreadable"}'
        rows.append({
            'method': name,
            'title': title,
            'launch': 'blocked' if reason else 'ready',
            'reason': reason,
            'run': str(run),
            'journal': (run / 'execution.json').is_file() or (run / 'run.json').is_file() or (run / 'calls.jsonl').is_file(),
            'writer_lock': lock_state,
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status', help='Show the 13 methods. Sends nothing.')
    run = commands.add_parser('run', help='Resume one method. Sends nothing unless --funding-confirmed is set.')
    run.add_argument('--method', required=True, choices=[row[0] for row in methods()])
    run.add_argument('--stage', choices=('smoke', 'poster', 'remaining'))
    run.add_argument('--funding-confirmed', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'status':
        print(json.dumps(status_rows(), indent=2))
        return 0
    try:
        if args.method in {'dytopo', 'dysco', 'g_designer', 'agentprune', *BASELINES}:
            release_dead_writer_lock(_run_dir(args.method))
        command_list = steps(args.method, funding_confirmed=args.funding_confirmed, stage=args.stage)
    except Stop as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f'Starting {args.method}. Log: {DRIVER / args.method / "driver.log"}', flush=True)
    return execute(args.method, command_list)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Interrupted. Re-run the same command to resume the journal.', file=sys.stderr)
        raise SystemExit(130) from None
