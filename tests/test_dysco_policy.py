from dataclasses import replace
import math

import pytest

from src.method_protocol import TaskView
from src.methods.dysco import parsing
from src.methods.dysco.policy import Policy, State, aggregate, agreement, select, stopped, update_trust


@pytest.fixture
def policy():
    return Policy(6, 3, 2, .3, .2, .25, .15, .1, .5, .5, .3, 2048)


def states(answers=('1', '1', '1', '2', '2', '3')):
    return tuple(State(i, a, 'Reason', .8, 1/6) for i, a in enumerate(answers))


def test_receiver_topk_equation_and_direction(policy):
    old = states()
    edges, candidates = select(old, policy)
    assert len(edges) == 12
    assert all(s != r for s, r in edges)
    assert all(sum(r == i for s, r in edges) == 2 for i in range(6))
    assert (3, 0) in edges and (4, 0) in edges
    assert (0, 3) in edges and (1, 3) in edges
    assert len(candidates) == 30
    row = next(r for r in candidates if r['sender'] == 3 and r['receiver'] == 0)
    expected = .3/6 + .2*.8 + .25 - .1*(len('2\nReason'.encode())/4/2048)
    assert row['score'] == pytest.approx(expected)
    assert row['relevance'] == 0 and row['selected']


def test_deterministic_ties_zero_and_full_budgets(policy):
    old = states(('1',)*6)
    assert select(old, policy)[0][:2] == [(0, 1), (0, 2)]
    assert select(old, replace(policy, neighbors=0))[0] == []
    assert len(select(old, replace(policy, neighbors=5))[0]) == 30
    changed = list(old)
    changed[5] = replace(changed[5], answer='7')
    assert (5, 0) not in select(old, policy)[0]
    assert (5, 0) in select(tuple(changed), policy)[0]


def test_simultaneous_trust_update_hand_calculation(policy):
    old = states()
    revised = states(('2', '2', '2', '2', '1', '3'))
    updated, scores = update_trust(old, revised, [1, .5, 0, 1, 1, 0], policy)
    assert scores == [1, 1, 1, 1, 0, 0]
    assert updated[0].trust == pytest.approx(.5/6 + .5*(.5*1+.5*1))
    assert updated[4].trust == pytest.approx(.5/6 + .5*(.5*1+.5*0))
    assert old[0].trust == 1/6
    assert agreement(states(('1','1','1','2','2','2'))) == [0]*6


def test_confidence_weighting_not_plurality_and_entropy(policy):
    old = (State(0, '1', 'Reason', .1, .1), State(1, '1', 'Reason', .1, .1),
           State(2, '2', 'Reason', 1, 1))
    vote = aggregate(old)
    assert vote['prediction'] == '2'
    assert vote['mass'] == pytest.approx({'1': .02, '2': 1})
    p = .02/1.02
    assert vote['entropy'] == pytest.approx(-p*math.log(p)-(1-p)*math.log(1-p))
    assert stopped(vote, policy)
    assert not stopped(vote, replace(policy, entropy_threshold=vote['entropy']))


def test_zero_mass_and_tie_do_not_stop(policy):
    zero = aggregate(tuple(replace(s, confidence=0) for s in states()))
    assert zero['entropy'] is None and zero['prediction'] is None
    assert not stopped(zero, policy)
    tie = aggregate(states(('1','1','1','2','2','2')))
    assert tie['prediction'] is None and tie['status'] == 'tie'
    assert not stopped(tie, policy)


@pytest.mark.parametrize('update', [dict(neighbors=6), dict(neighbors=-1), dict(rounds=0),
    dict(agents=True), dict(smoothing=float('nan')), dict(verifier_mix=2), dict(alpha=-1), dict(cost_scale=0)])
def test_invalid_policy_fails(policy, update):
    with pytest.raises(ValueError):
        replace(policy, **update)


def test_parser_never_extracts_confidence_or_reasoning():
    task = TaskView('q', 'gsm8k', 'task', 'numeric', 'ABCDE')
    text = 'Final Answer: 1,000\nKey Reasoning: 999 calculations.\nConfidence: 0.8'
    assert parsing.solve(text, task) == ('1000', '999 calculations.', .8)
    for bad in [text.replace('1,000', 'uncertain'), text+'\nConfidence: 0.9',
                text.replace('0.8', 'nan'), text.replace('0.8', '1.2'), text.replace('0.8', '-0.1'),
                text.replace('1,000', '#### 6'), 'Commentary\n'+text]:
        with pytest.raises(parsing.ProtocolError):
            parsing.solve(bad, task)


def test_options_and_feedback_validation():
    task = TaskView('q', 'mmlu', 'task', 'option', 'ABCD')
    with pytest.raises(parsing.ProtocolError):
        parsing.solve('Final Answer: E\nKey Reasoning: Why.\nConfidence: 1', task)
    old = State(0, 'A', 'Why', 1, .5)
    text = 'Decision: revise\nNew Final Answer: B\nRevision Reason: Better.\nAdopted Feedback: 1\nNew Confidence: 0.9'
    assert parsing.revise(text, task, old, [1])[3] == [1]
    # Current answer-authoritative parser retains the emitted answer on a label mismatch.
    assert parsing.revise(text.replace('revise','keep'), task, old, [1])[0] == 'B'
    for bad in [text.replace('Feedback: 1','Feedback: 2'),
                text.replace('Feedback: 1','Feedback: 1,1')]:
        with pytest.raises(parsing.ProtocolError):
            parsing.revise(bad, task, old, [1])
    with pytest.raises(parsing.ProtocolError, match='120_words'):
        parsing.critique('Agreement: agree\nKey Reason: '+('word '*121)+'\nPossible Issue: None\nSuggested Revision: None')

