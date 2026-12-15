"""No providers: queue admission, stage selection, and interruption behavior."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from experiments import overnight_sample_queue as q


def row(name, tmp_path):
    return dict(method=name, plan=str(tmp_path / name / 'plan'), root=str(tmp_path / name / 'run'),
                recovery=str(tmp_path / name / 'recovery'))


def test_commands_use_sample_plans_without_larger_stages(tmp_path):
    for method in q.ORDER:
        commands = q.commands(row(method, tmp_path), tmp_path / 'launch_approval.json')
        text = ' '.join(' '.join(c) for c in commands)
        assert '--stage remaining' not in text and '--stage poster' not in text
        if method == 'st_evo':
            assert '--stage sample' in text
        if method == 'todycomm':
            assert 'run-final-sample' in text and 'authorize-final-sample' in text
        if method in ('empty', 'fully_connected'):
            assert '--confirm-exact-failed-request-replacement' in text


def test_unfunded_queue_runs_no_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'load', lambda _: dict(methods=[]))
    def forbidden(*args, **kwargs):
        raise AssertionError('unfunded subprocess')
    monkeypatch.setattr(q.subprocess, 'run', forbidden)
    with pytest.raises(ValueError, match='requires'):
        q.run(tmp_path, funding=False, replacements=True)


def test_failed_method_moves_to_independent_work_without_retry(tmp_path, monkeypatch):
    methods = [row(name, tmp_path) for name in ('empty', 'dytopo')]
    monkeypatch.setattr(q, 'load', lambda _: dict(methods=methods))
    monkeypatch.setattr(q, 'commands', lambda r, receipt: [[r['method']]])
    calls = []
    def fake(command, **kwargs):
        calls.append(command[0])
        return SimpleNamespace(returncode=1 if command[0] == 'empty' else 0)
    monkeypatch.setattr(q.subprocess, 'run', fake)
    assert q.run(tmp_path, funding=True, replacements=True) == 1
    assert calls == ['empty', 'dytopo']
    assert q.read(tmp_path / 'status.json')['empty']['status'] == 'failed'
    q.run(tmp_path, funding=True, replacements=True)
    assert calls == ['empty', 'dytopo']


def test_interrupted_method_preserves_review_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'load', lambda _: dict(methods=[row('empty', tmp_path)]))
    monkeypatch.setattr(q, 'commands', lambda *args: [['synthetic']])
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(q.subprocess, 'run', interrupt)
    with pytest.raises(KeyboardInterrupt):
        q.run(tmp_path, funding=True, replacements=True)
    assert q.read(tmp_path / 'status.json')['empty']['status'] == 'running'
    assert not (tmp_path / 'writer.lock').exists()


def test_st_evo_sample_receipt_covers_overnight_run(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from src.methods.st_evo import final
    plan = dict(plan_id='plan', membership='final_test_sample_580_v1', config=dict(budget_nano_usd=30_000_000_000))
    monkeypatch.setattr(final.final_plan, 'check', lambda _: (plan, None, None, None))
    output = tmp_path / 'sample_approval.json'
    final.authorize('plan', output, funding_confirmed=True, stage='sample')
    expires = datetime.fromisoformat(q.read(output)['expires_at'])
    assert 23 * 3600 < (expires - datetime.now(timezone.utc)).total_seconds() <= 24 * 3600
