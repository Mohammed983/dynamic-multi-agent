"""Public-only HumanEval adaptation; parsing and selection never execute code."""
from pathlib import Path

import yaml

from ...code_support import parse_continuation
from .graph import potentials, screen
from .schemas import fingerprint

ADAPTATION = 'todycomm_humaneval_public_continuation_v1'
FEATURE_SCHEMA = 'todycomm_code_self_neighbor_difference_v1'
PROMPT_VERSION = 'todycomm_python_body_same_round_v1'
ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / 'configs/todycomm/humaneval_controlled_v1.yaml'


def contract():
    return dict(schema_version=1, adaptation=ADAPTATION, implementation='controlled_code_adaptation',
                official_parity=False, feature_schema=FEATURE_SCHEMA, prompt_version=PROMPT_VERSION,
                policy_head='python', embedding_dim=384, input_dim=1545, hidden_dim=128,
                solution_representation='l2_minilm_of_python_continuation_prefix',
                analysis_representation='l2_minilm_of_complete_public_response_prefix',
                feature_layout='own_solution_own_analysis_neighbor_solution_neighbor_analysis_nine_v1_scalars',
                invalid_solution='zero_vector', inactive_policy='retain_last_output',
                selection='screen_then_highest_potential_syntax_valid_candidate_lowest_agent_id_tie',
                output='indented_function_body_continuation_single_optional_python_fence',
                synthesis_calls=0, execution_during_routing=False,
                scoring='single_committed_candidate_existing_isolated_docker_evaluator',
                evaluator_membership_lock='configs/humaneval_sources_v2.yaml',
                training_excludes='all_historical_evaluation_and_active_validation_test_questions',
                live_enabled=False)


def load_adaptation():
    value = yaml.safe_load(CONFIG_PATH.read_text())
    if fingerprint(value) != fingerprint(contract()):
        raise ValueError('HumanEval adaptation differs from its versioned contract.')
    return value


def identity():
    return fingerprint(load_adaptation())


def extract(task, text):
    """Only syntax and extraction status; no tests, imports, exec or evaluator."""
    parsed = parse_continuation(task.question, text)
    return parsed.continuation if parsed.extraction_status == 'extracted' and parsed.syntax_status == 'valid' else None


def select(task, answers, values, *, tau, selected=None):
    values, answers = potentials(values), tuple(answers)
    if len(answers) != len(values) or task.answer_format != 'code':
        raise ValueError('Code candidates and potential counts differ.')
    selected = screen(values, tau) if selected is None else tuple(selected)
    if len(set(selected)) != len(selected) or any(type(i) is not int or not 0 <= i < len(values) for i in selected):
        raise ValueError('Invalid selected code candidate IDs.')
    # Selection does not group structurally/semantically different programs and
    # cannot run hidden tests to choose among them. Invalid candidates abstain.
    valid = [i for i in selected if answers[i] is not None and extract(task, answers[i]) == answers[i]]
    winner = min(valid, key=lambda i: (-values[i], i)) if valid else None
    return dict(prediction=answers[winner] if winner is not None else None,
                status='answered' if winner is not None else 'no_valid_answers' if selected else 'no_participants',
                selected=list(selected), candidate_agent=winner, selection=contract()['selection'])
