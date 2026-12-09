"""The current 580-question test: 100 from five benchmarks, all 80 HumanEval test tasks."""
import json
from pathlib import Path

import pytest

from src.final_test_sample import BENCHMARKS, SAMPLED, humaneval_test_keys, membership, draw
from src.poster_subset import membership as poster_membership
from src.single_agent_poc import ROOT


def test_locked_sample_is_one_hundred_plus_the_humaneval_test_split():
    keys = membership()
    assert len(keys) == 580 and len(set(keys)) == 580
    counts = {name: sum(key.startswith(name + '/') for key in keys) for name in BENCHMARKS}
    assert counts == dict.fromkeys(SAMPLED, 100) | dict(humaneval=80)
    sampled = [key for key in keys if not key.startswith('humaneval/')]
    assert not (set(sampled) & set(poster_membership()))
    assert tuple(key for key in keys if key.startswith('humaneval/')) == humaneval_test_keys()


def test_draw_replays_from_the_parent_cohort_when_present():
    path = ROOT / 'results/heldout_comparison/plan/cohort/questions.jsonl'
    if not path.is_file():
        pytest.skip('Parent 2,286 cohort questions are local and not in a fresh clone.')
    parent = [json.loads(line)['key'] for line in path.open(encoding='utf-8')]
    assert draw(parent) == membership()
