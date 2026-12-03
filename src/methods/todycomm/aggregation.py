"""Screened softmax voting from P1; selected-only normalization is a convention."""
import math

from ...evaluation import normalize_number, validate_option_labels
from .graph import potentials, screen


def aggregate(answers, values, *, tau, answer_format, option_labels='ABCDE'):
    values = potentials(values)
    answers = tuple(answers)
    if len(answers) != len(values):
        raise ValueError('Answer/potential counts differ.')
    if answer_format not in {'numeric', 'option'}:
        raise ValueError('Only numeric/option voting is supported.')
    validate_option_labels(option_labels)
    selected = screen(values, tau)
    maximum = max(values[i] for i in selected)
    exp = {i: math.exp(values[i] - maximum) for i in selected}
    denominator = math.fsum(exp.values())
    weights = {i: exp[i] / denominator for i in selected}
    votes = {}
    for i in selected:
        answer = answers[i]
        if answer is None:
            continue
        if not isinstance(answer, str):
            raise ValueError('Answers must be strings or None.')
        if answer_format == 'option':
            valid = answer in tuple(option_labels)
        else:
            valid = normalize_number(answer) == answer
        if not valid:
            continue
        votes.setdefault(answer, []).append(weights[i])
    totals = {a: math.fsum(v) for a, v in sorted(votes.items())}
    winners = [a for a, v in totals.items() if v == max(totals.values())] if totals else []
    # Unlike legacy plurality, ties explicitly abstain. Exact comparison, no
    # epsilon changing the threshold/ranking behavior.
    status = 'answered' if len(winners) == 1 else 'tie' if winners else 'no_valid_answers'
    return dict(prediction=winners[0] if status == 'answered' else None, status=status,
                selected=list(selected), weights={str(i): w for i, w in weights.items()}, votes=totals)
