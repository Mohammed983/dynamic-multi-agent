"""AgentPrune-only format contract; fixtures contain no benchmark gold labels."""
import json
from pathlib import Path
import pytest
from src.methods.agentprune.answers import extract_choice, COSMETIC, LEGACY
from src.methods.agentprune.config import Config
from src.methods.agentprune import study
from src.methods.agentprune.prompts import render
from src.methods.agentprune.graph import Graph
from src.methods.agentprune.executor import execute
from src.evaluation import extract_option_answer

CASES = json.loads((Path(__file__).parent/'fixtures/agentprune/choice_format_v2.json').read_text())['cases']


@pytest.mark.parametrize('case', CASES, ids=lambda c: c['key'])
def test_original_invalids_have_explicit_cosmetic_choices(case):
    labels = 'ABCD' if case['benchmark'] == 'mmlu' else 'ABCDE'
    assert extract_choice(case['text'], option_labels=labels, contract=LEGACY) is None
    assert extract_choice(case['text'], option_labels=labels, contract=COSMETIC) == case['explicit_choice']
    # Shared extraction remains strict; historical callers are unchanged.
    assert extract_option_answer(case['text'], option_labels=labels) is None


@pytest.mark.parametrize('label', list('ABCDE'))
@pytest.mark.parametrize('template', ['ANSWER: {}', '**ANSWER: {}**', 'ANSWER: {} (12)', 'ANSWER: {} (25*pi).', '**ANSWER: {} (12)**.', 'Reasoning with #### 42\nANSWER: {}.', '#### Eventually reach a conclusion\nANSWER: {}'])
def test_cosmetic_grammar_is_label_independent(label, template):
    assert extract_choice(template.format(label), contract=COSMETIC) == label
    expected = label if label in 'ABCD' else None
    assert extract_choice(template.format(label), contract=COSMETIC, option_labels='ABCD') == expected


@pytest.mark.parametrize('text', [
    '', 'A', '42', '#### A', 'ANSWER: F', 'ANSWER: X', 'ANSWER: a',
    'ANSWER: A or B', 'ANSWER: A\nActually B', 'ANSWER: A\nANSWER: B',
    'ANSWER: A\nANSWER: A', 'Answer is B\nANSWER: A', '#### B\nANSWER: A',
    '"Peer said ANSWER: B"\nANSWER: A', '**ANSWER: A', 'ANSWER: A**',
    '***ANSWER: A***', 'ANSWER: A ((12))', 'ANSWER: A (or B)', 'ANSWER: A (B)',
    'ANSWER: A (answer unavailable)', 'ANSWER: A ('+'x'*161+')',
    'ANSWER: A (12) extra', 'ANSWER: A (12)\nDo something else',
    'ANSWER: A (12)\n```', 'ANSWER: A (12\n)', '**ANSWER: A** (12)',
])
def test_ambiguous_or_unsupported_forms_fail_closed(text):
    assert extract_choice(text, contract=COSMETIC) is None


def test_contract_validation_and_non_option_prompt_identity():
    with pytest.raises(ValueError):
        Config(answer_contract='unknown')
    with pytest.raises(ValueError):
        extract_choice('ANSWER: A', contract='unknown')
    with pytest.raises(ValueError):
        extract_choice('ANSWER: A', contract=COSMETIC, option_labels='ABC')
    for benchmark in ('gsm8k', 'svamp', 'multi_arith', 'humaneval'):
        assert render(benchmark, 'Public question', 'Critic', [], [], answer_contract=LEGACY) == render(
            benchmark, 'Public question', 'Critic', [], [], answer_contract=COSMETIC)


def test_v2_prompt_and_scoring_apply_to_workers_and_final_without_gold():
    prompts = []
    item = dict(benchmark='aqua_rat', question='Public choices', reference='GOLD_SENTINEL', test='HIDDEN_SENTINEL')
    cfg = Config(agents=4, reasoning_rounds=2, answer_contract=COSMETIC)
    execute(Graph(cfg), item, lambda key, p: prompts.append(p) or '**ANSWER: E (12)**', identity='format-test')
    assert len(prompts) == 9
    assert all('controlled_no_tools_flattened_choice_v2' in p and 'no Markdown, parentheses' in p for p in prompts)
    assert all('GOLD_SENTINEL' not in p and 'HIDDEN_SENTINEL' not in p for p in prompts)
    left = study.score_answer(item, '**ANSWER: E (12)**', 'E', answer_contract=COSMETIC)
    right = study.score_answer(item, '**ANSWER: E (12)**', 'A', answer_contract=COSMETIC)
    assert left['prediction'] == right['prediction'] == 'E'
    assert left['correct'] and not right['correct']
    assert study.score_answer(item, '**ANSWER: E (12)**', 'E')['invalid']
    assert study.score_answer(item, '**ANSWER: E (12)**', 'E', answer_contract=COSMETIC, invalid=True)['invalid']


def test_numeric_scoring_is_unchanged():
    item = dict(benchmark='gsm8k', question='Question')
    for text in ('Reasoning. #### 12', 'No answer', '#### 3/2'):
        assert study.score_answer(item, text, '12', answer_contract=LEGACY) == study.score_answer(
            item, text, '12', answer_contract=COSMETIC)
