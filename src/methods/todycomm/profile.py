"""Frozen clean controlled adaptation. A profile is not dispatch authorization."""
from dataclasses import asdict
from pathlib import Path

import yaml

from ...single_agent_poc import MODEL
from .features import FEATURE_SCHEMA, FeatureSpec
from .prompts import PROMPT_VERSION
from .schemas import Settings, fingerprint

ROOT = Path(__file__).resolve().parents[3]
PROFILE_PATH = ROOT / 'configs/todycomm/controlled_live_v1.yaml'
PROFILE = 'todycomm_clean_controlled_live_v1'
ALL_SIX_PATH = ROOT / 'configs/todycomm/controlled_all_six_v2.yaml'


def contract():
    """Separate policy heads avoid padding or silently changing v1 features."""
    support = {}
    for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval'):
        fmt = 'option' if name in {'mmlu', 'aqua_rat'} else 'numeric'
        labels = 'ABCD' if name == 'mmlu' else 'ABCDE'
        head = 'option_abcd' if name == 'mmlu' else 'option_abcde' if name == 'aqua_rat' else 'numeric'
        support[name] = (dict(status='unsupported', reason='No code feature, aggregation or evaluator adaptation')
                         if name == 'humaneval' else dict(
                             status='implemented_task_family_gated_on_trained_policy', policy_head=head,
                             answer_format=fmt, option_labels=labels,
                             input_dim=FeatureSpec(fmt, labels, 384).dimension))
    return dict(schema_version=1, profile=PROFILE, implementation='paper_reimplementation',
                official_parity=False, adversarial=False, model=MODEL, temperature=1.0,
                timeout=60, minimum_request_interval_seconds=5.0,
                settings=asdict(Settings()), feature_schema=FEATURE_SCHEMA,
                prompt_version=PROMPT_VERSION, embedding_dim=384, hidden_dim=128,
                encoder_preprocessing='minilm_prefix_256_l2_cpu_float32_v1',
                state_semantics='zero_per_question_update_all_nodes_once_per_policy_step_extra_final_update',
                normalization='l2_encoder_vectors_zero_preserving_no_feature_standardization',
                policy_selection='best_mean_per_benchmark_development_accuracy_then_earliest_step',
                policy_heads=['numeric', 'option_abcd', 'option_abcde'], support=support,
                final_evaluation='protocol_locked_test_membership_only',
                live_enabled=False)


def all_six_contract():
    from . import code
    cfg = contract()
    cfg.update(schema_version=2, profile='todycomm_clean_all_six_v2',
               policy_heads=cfg['policy_heads']+['python'], code_adaptation=code.identity(),
               training_selection='clean_source_train_with_reserved_internal_development_exclude_historical_282_v2')
    cfg['support']['humaneval'] = dict(status='implemented_task_family_gated_on_trained_policy',
        policy_head='python', answer_format='code', option_labels='ABCDE',input_dim=1545,
        feature_schema=code.FEATURE_SCHEMA)
    return cfg


def load_profile(path=PROFILE_PATH):
    value = yaml.safe_load(Path(path).read_text())
    expected = all_six_contract() if value.get('profile')=='todycomm_clean_all_six_v2' else contract()
    if fingerprint(value) != fingerprint(expected):
        raise ValueError('Live controlled profile differs from its versioned contract; create a new version.')
    return value


def identity(path=PROFILE_PATH):
    return fingerprint(load_profile(path))
