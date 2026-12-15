"""Final-test membership boundaries. No provider calls."""
import json
from pathlib import Path

import pytest

from src.final_cohort import COUNTS
from src.methods.todycomm import final
from src.methods.todycomm.code_scoring import evaluator_task
from src.methods.todycomm.schemas import FORMATS, Task


def _items():
    rows = []
    for name, count in COUNTS.items():
        labels = 'ABCD' if name == 'mmlu' else 'ABCDE'
        for index in range(count):
            question = (f'def f_{index}(x):\n    """{name}."""\n' if name == 'humaneval' else f'{name} question {index}?')
            rows.append(dict(key=f'{name}/{index}', benchmark=name, question=question, answer_format=FORMATS[name],
                             option_labels=labels, split='test', provenance={}))
    return rows


def test_configuration_lock():
    cfg = final.configuration()
    assert cfg['remaining_authorized'] is False and cfg['remaining_questions'] == 2274
    assert cfg['smoke_budget_nano_usd'] == 5_000_000_000 and cfg['max_smoke_calls'] == 288


def test_smoke_is_first_two_and_remaining_cannot_rerun_them():
    public = _items()
    keys = final.smoke_keys(public)
    assert keys == [f'{name}/{i}' for name in COUNTS for i in range(2)]
    smoke = final.stage_tasks(public, keys, 'smoke')
    remaining = final.stage_tasks(public, keys, 'remaining')
    assert [row['key'] for row in smoke] == keys
    assert len(remaining) == 2274
    assert not ({row['key'] for row in remaining} & set(keys))


def test_public_projection_drops_private_fields():
    row = _items()[0] | {'reference': 'secret'}
    assert set(final.public_task(row)) == {'key','benchmark','question','answer_format','option_labels'}
    with pytest.raises(ValueError):
        Task.from_dict(row)


def test_sample_budget_scales_the_locked_smoke_ceiling():
    assert final.sample_budget_nano_usd(5_000_000_000) == 241_666_666_666


def test_sample_plan_refuses_smoke_poster_and_remaining(monkeypatch, tmp_path):
    plan = dict(study='final_test_sample_580_v1', selected_keys=[], sample_budget_nano_usd=241_666_666_666, nominal_calls=13920)
    monkeypatch.setattr(final, 'check', lambda *args, **kwargs: (plan, [], {}))
    for stage in ('smoke', 'poster', 'remaining'):
        with pytest.raises(ValueError, match='stage sample'):
            final.run(tmp_path, tmp_path/'receipt.json', tmp_path/'run', stage=stage)


def test_remaining_stage_does_not_dispatch(monkeypatch, tmp_path):
    public = _items()
    keys = final.smoke_keys(public)
    monkeypatch.setattr(final, 'check', lambda *args, **kwargs: ({'smoke_keys': keys}, public, {}))
    with pytest.raises(ValueError, match='not authorized'):
        final.run(tmp_path, tmp_path/'receipt.json', tmp_path/'run', stage='remaining')


def test_final_code_scoring_uses_the_test_partition_only():
    prepared = Path('data/prepared/humaneval_v2')
    test_row = json.loads((prepared/'humaneval_test_evaluator.jsonl').read_text().splitlines()[0])
    train_row = json.loads((prepared/'humaneval_train_evaluator.jsonl').read_text().splitlines()[0])
    public = Task(f"humaneval/{test_row['task_id']}", 'humaneval', test_row['prompt'], 'code', 'ABCDE')
    isolated, _source = evaluator_task(prepared, test_row['task_id'], public, splits=('test',))
    assert isolated['task_id'] == test_row['task_id'] and 'canonical_solution' not in isolated
    train_public = Task(f"humaneval/{train_row['task_id']}", 'humaneval', train_row['prompt'], 'code', 'ABCDE')
    with pytest.raises(ValueError, match='scaffold'):
        evaluator_task(prepared, train_row['task_id'], train_public, splits=('test',))
