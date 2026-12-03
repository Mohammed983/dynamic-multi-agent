"""Final freezing is offline and cannot spend development authorizations."""
import shutil
from pathlib import Path

import pytest

from src.methods.agentprune import final_plan, study
from src.methods.agentprune.artifacts import read, seal, write, verified


@pytest.fixture(scope='module')
def plan(tmp_path_factory):
    root = tmp_path_factory.mktemp('agentprune-final')/'plan'
    final_plan.prepare(root)
    return root


def test_shared_membership_real_banks_and_no_generation(plan, monkeypatch):
    import socket
    monkeypatch.setattr(socket, 'create_connection', lambda *a, **k: pytest.fail('Network is forbidden'))
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    result = final_plan.check(plan)
    assert result['selected_count'] == 2286
    assert result['logical_generation_calls'] == 25946
    assert result['real_banks_verified'] == 6
    assert result['provider_calls_made'] == 0
    assert not result['launch_ready'] and not result['funding_authorized']
    frozen = verified(read(plan/'plan.json'))
    assert frozen['new_setup_calls'] == 0
    assert frozen['evaluator']['scoring_split'] == 'test'
    assert frozen['settings']['answer_contract'] == 'explicit_choice_v2'
    assert frozen['settings']['inference_policy'] == 'sampled'
    with pytest.raises(FileNotFoundError):
        study.load(plan)  # Not a development study/receipt target.
    with pytest.raises(FileExistsError):
        final_plan.prepare(plan)


@pytest.mark.parametrize('artifact', ['origin/learned_gsm8k.json', 'cohort/questions.jsonl',
                                    'cohort/references.jsonl', 'origin/calls.jsonl',
                                    'source_snapshot/src/methods/agentprune/executor.py'])
def test_tampering_rejected(plan, tmp_path, artifact):
    copy = tmp_path/'copy'
    shutil.copytree(plan, copy)
    with (copy/artifact).open('a') as stream:
        stream.write(' ')
    with pytest.raises(ValueError, match='changed'):
        final_plan.check(copy)


def test_fixture_bank_rejected(plan, tmp_path):
    origin = tmp_path/'origin'
    shutil.copytree(plan/'origin', origin)
    bank = verified(read(origin/'learned_gsm8k.json'))
    bank['simulated'] = True
    write(origin/'learned_gsm8k.json', seal(bank))
    with pytest.raises(ValueError, match='identity mismatch'):
        final_plan._banks(origin)


def test_source_drift_rejected(plan, monkeypatch, tmp_path):
    monkeypatch.setattr(final_plan, 'ROOT', tmp_path)
    with pytest.raises(FileNotFoundError):
        final_plan.check(plan)
    # Historical snapshot remains inspectable when unrelated working sources move.
    assert final_plan.check(plan, current=False)['selected_count'] == 2286
