"""Monday poster membership: 20 frozen final-test questions per benchmark.

The 120 keys stay test questions. This file does not create a training,
development, or replacement final-test split.
"""
from pathlib import Path

import yaml

from . import single_agent_poc as poc


LOCK = poc.ROOT / 'configs/poster_subset_120.yaml'
COHORT_ID = '9935967ce9db90b676e941b09d4e404d0b33bc355bde57e5215b4995625fd352'
KEYS_SHA256 = 'ded6f447a0fb133a620f272f49b1d0bab3849c07a4d6bebdb90797a82181c5da'


def membership():
    """Ordered 120 keys. Raises if the lock is edited out from under the review."""
    cfg = yaml.safe_load(Path(LOCK).read_text(encoding='utf-8'))
    flat = [key for name in poc.NAMES for key in cfg.get('keys', {}).get(name, ())]
    if (cfg.get('schema_version') != 1 or cfg.get('scope') != 'poster_subset_120_v1'
            or cfg.get('parent_cohort') != 'configs/final_test_cohort.yaml'
            or cfg.get('parent_scope') != 'final_test_2286_v1'
            or cfg.get('parent_cohort_id') != COHORT_ID
            or cfg.get('selection') != 'first_20_per_benchmark_in_frozen_final_test_order'
            or cfg.get('per_benchmark') != 20 or cfg.get('total') != 120
            or cfg.get('includes_smoke_prefix') is not True
            or cfg.get('replaces_final_test') is not False
            or cfg.get('scores_used_for_tuning') is not False
            or cfg.get('counts') != dict.fromkeys(poc.NAMES, 20)
            or [len(cfg.get('keys', {}).get(name, ())) for name in poc.NAMES] != [20] * 6
            or len(flat) != len(set(flat)) or len(flat) != 120
            or poc.object_hash(flat) != cfg.get('keys_sha256') or cfg.get('keys_sha256') != KEYS_SHA256):
        raise ValueError('Poster subset lock does not match the reviewed 120 final-test keys.')
    return tuple(flat)


def restrict(items, key=lambda item: item['key']):
    """Keep only the locked 120 poster questions. Never returns a larger set."""
    allowed = set(membership())
    chosen = [item for item in items if key(item) in allowed]
    found = [key(item) for item in chosen]
    if len(found) != len(set(found)) or not set(found) <= allowed or len(found) > 120:
        raise ValueError('Poster selection escaped the locked 120 questions.')
    return chosen


def matches_frozen_prefix(public):
    """The lock must be the first 20 items of each benchmark in frozen order."""
    derived = tuple(item['key'] for name in poc.NAMES
                    for item in [row for row in public if row['benchmark'] == name][:20])
    if derived != membership():
        raise ValueError('Poster subset is not the first 20 frozen final-test items of each benchmark.')
    return derived
