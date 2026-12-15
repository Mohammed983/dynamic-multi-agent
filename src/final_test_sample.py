"""Current final test: 100 questions from five benchmarks, plus all 80 HumanEval test tasks.

The 2,286-question cohort stays the parent pool. Poster-subset keys are excluded
from the five sampled benchmarks. HumanEval uses every ID in the v2 test split.
"""
from pathlib import Path

import numpy as np
import yaml

from . import poster_subset, single_agent_poc as poc


LOCK = poc.ROOT / 'configs/final_test_sample_580.yaml'
HUMANEVAL_LOCK = poc.ROOT / 'configs/humaneval_sources_v2.yaml'
SAMPLED = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu')
BENCHMARKS = SAMPLED + ('humaneval',)
SEED = 20261208
STUDY = 'final_test_sample_580_v1'
COUNTS = dict(gsm8k=100, aqua_rat=100, multi_arith=100, svamp=100, mmlu=100, humaneval=80)
KEYS_SHA256 = '02df02e0e55a74ec495bc2c592cac349bcfdb0ed3de5cfb889d6bf9736a5c848'
ELIGIBLE_SHA256 = dict(
    gsm8k='4c609398b265cd752091b7a02661333c433af180075590d74939143895b93007',
    aqua_rat='8c015b1f2403c0a87c92b0c8ac1f1ac1459e1a8fe37764c6fc3260901519dafe',
    multi_arith='a183a11a8af71fc88d8537f45f32577df350df0d8fd2f3acabcd76beb51b6688',
    svamp='65171d8553f8369b4bd25f2ea120866c06088bf95434d213b89cf51fe637ebf6',
    mmlu='0efe8a5cee2b53123186634ab2ca9e9e6f17b9e4673e6b8145de8c43305f79eb')
ELIGIBLE_COUNTS = dict(gsm8k=1299, aqua_rat=234, multi_arith=160, svamp=280, mmlu=133)


def humaneval_test_keys():
    """The 80 v2 test IDs, in lock order, with the cohort key prefix."""
    cfg = yaml.safe_load(Path(HUMANEVAL_LOCK).read_text(encoding='utf-8'))
    keys = tuple(f'humaneval/{item}' for item in cfg.get('split_membership', {}).get('test', ()))
    if (cfg.get('split_counts') != dict(train=60, validation=24, test=80)
            or len(keys) != len(set(keys)) or len(keys) != 80):
        raise ValueError('HumanEval v2 test membership is not the locked 80 tasks.')
    return keys


def _load():
    cfg = yaml.safe_load(Path(LOCK).read_text(encoding='utf-8'))
    flat = [key for name in BENCHMARKS for key in cfg.get('keys', {}).get(name, ())]
    counts = dict.fromkeys(SAMPLED, 100) | dict(humaneval=80)
    if (cfg.get('schema_version') != 1 or cfg.get('scope') != 'final_test_sample_580_v1'
            or cfg.get('replaces_final_test') is not True
            or cfg.get('parent_cohort') != 'configs/final_test_cohort.yaml'
            or cfg.get('parent_scope') != 'final_test_2286_v1'
            or cfg.get('parent_cohort_id') != poster_subset.COHORT_ID
            or cfg.get('poster_lock') != 'configs/poster_subset_120.yaml'
            or cfg.get('poster_keys_excluded_from_sampled_benchmarks') is not True
            or cfg.get('humaneval_lock') != 'configs/humaneval_sources_v2.yaml'
            or cfg.get('humaneval_policy') != 'all_v2_test_ids_in_lock_order'
            or cfg.get('selection_seed') != SEED
            or cfg.get('selection_algorithm') != 'per_benchmark_numpy_default_rng_permutation_prefix'
            or cfg.get('sampled_per_benchmark') != 100 or cfg.get('total') != 580
            or cfg.get('benchmarks') != list(BENCHMARKS)
            or cfg.get('counts') != counts
            or cfg.get('eligible_counts') != ELIGIBLE_COUNTS
            or cfg.get('eligible_sha256') != ELIGIBLE_SHA256
            or [len(cfg.get('keys', {}).get(name, ())) for name in BENCHMARKS] != [100, 100, 100, 100, 100, 80]
            or tuple(cfg['keys']['humaneval']) != humaneval_test_keys()
            or len(flat) != len(set(flat)) or len(flat) != 580
            or any(key.split('/')[0] != name for name in BENCHMARKS for key in cfg['keys'][name])
            or set(key for key in flat if not key.startswith('humaneval/')) & set(poster_subset.membership())
            or poc.object_hash(flat) != cfg.get('keys_sha256') or cfg.get('keys_sha256') != KEYS_SHA256):
        raise ValueError('Final-test sample lock does not match the reviewed 580 test keys.')
    return cfg, tuple(flat)


def membership():
    """Ordered 580 keys: five sampled benchmarks, then the 80 HumanEval test tasks."""
    _, flat = _load()
    return flat


def select(items):
    """Parent-cohort rows in the locked 580 order."""
    chosen = draw([item['key'] for item in items])
    if chosen != membership():
        raise ValueError('Parent cohort did not reproduce the locked 580-question test.')
    by_key = {item['key']: item for item in items}
    return [by_key[key] for key in chosen]


def draw(parent_keys):
    """Replay the pinned five-benchmark draw. HumanEval stays the full v2 test list."""
    poster = set(poster_subset.membership())
    grouped = {name: [] for name in BENCHMARKS}
    for key in parent_keys:
        name = key.split('/')[0]
        if name in grouped:
            grouped[name].append(key)
    chosen = []
    for name in SAMPLED:
        pool = [key for key in grouped[name] if key not in poster]
        if (len(pool) != ELIGIBLE_COUNTS[name] or poc.object_hash(pool) != ELIGIBLE_SHA256[name]
                or len(pool) != len(set(pool))):
            raise ValueError('Parent test pool does not match the locked eligible order.')
        order = np.random.default_rng(SEED).permutation(len(pool))
        chosen.extend(pool[int(index)] for index in order[:100])
    if tuple(grouped['humaneval']) != humaneval_test_keys():
        raise ValueError('Parent HumanEval order differs from the v2 test lock.')
    chosen.extend(grouped['humaneval'])
    if tuple(chosen) != membership():
        raise ValueError('Pinned draw does not reproduce the locked 580 keys.')
    return tuple(chosen)
