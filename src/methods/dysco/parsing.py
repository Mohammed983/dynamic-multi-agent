"""Strict field parsing: confidence/reasoning numbers never become answers."""
import re
from ...evaluation import NUMBER, normalize_number

HISTORICAL_VERSIONS = ('exact_fields_casefold_agreement_decision_v2',)
VERSION = 'reasoning_first_fields_legacy_order_compatible_v3'


class ProtocolError(ValueError):
    pass


def fields(text, names):
    if not isinstance(text, str):
        raise ProtocolError('nontext_response')
    pattern = re.compile(r'^(' + '|'.join(re.escape(n) for n in names) + r'):[ \t]*', re.M)
    matches = list(pattern.finditer(text))
    if ([m.group(1) for m in matches] != list(names) or
            not matches or text[:matches[0].start()].strip()):
        raise ProtocolError('missing_duplicate_or_reordered_fields')
    values = {m.group(1): text[m.end():matches[i+1].start() if i+1 < len(matches) else len(text)].strip()
              for i, m in enumerate(matches)}
    if any(not v for v in values.values()):
        raise ProtocolError('empty_field')
    return values


def score(value):
    if not re.fullmatch(r'(?:0(?:\.\d+)?|1(?:\.0+)?)', value):
        raise ProtocolError('invalid_bounded_score')
    return float(value)


def answer(value, task):
    if task.answer_format == 'numeric' and re.fullmatch(NUMBER, value):
        canonical = normalize_number(value)
        if canonical is not None:
            return canonical
    if task.answer_format == 'option' and value in tuple(task.option_labels):
        return value
    raise ProtocolError('invalid_explicit_answer')


def solve(text, task):
    names = ('Key Reasoning', 'Final Answer', 'Confidence') if text.startswith('Key Reasoning:') else ('Final Answer', 'Key Reasoning', 'Confidence')
    row = fields(text, names)
    return answer(row['Final Answer'], task), row['Key Reasoning'], score(row['Confidence'])


def critique(text):
    row = fields(text, ('Agreement', 'Key Reason', 'Possible Issue', 'Suggested Revision'))
    # Enum capitalization carries no method semantics. Field labels, values,
    # answer formats and the total word ceiling remain otherwise exact.
    row['Agreement'] = row['Agreement'].casefold()
    if row['Agreement'] == 'partly agree':
        row['Agreement'] = 'partially agree'
    if row['Agreement'] not in {'agree', 'partially agree', 'disagree'}:
        raise ProtocolError('invalid_agreement')
    if len(text.split()) > 120:
        raise ProtocolError('critique_exceeds_120_words')
    return row


def revise(text, task, previous, neighbors):
    names = (('Revision Reason', 'Decision', 'New Final Answer', 'Adopted Feedback', 'New Confidence')
             if text.startswith('Revision Reason:') else
             ('Decision', 'New Final Answer', 'Revision Reason', 'Adopted Feedback', 'New Confidence'))
    row = fields(text, names)
    prediction = answer(row['New Final Answer'], task)
    decision = row['Decision'].casefold()
    # A keep label that names a different answer is resolved by the answer field.
    if decision not in {'keep', 'revise'}:
        raise ProtocolError('inconsistent_revision_decision')
    adopted = row['Adopted Feedback']
    if adopted == 'None':
        ids = []
    elif re.fullmatch(r'\d+(?:\s*,\s*\d+)*', adopted):
        ids = [int(i.strip()) for i in adopted.split(',')]
        if len(ids) != len(set(ids)) or not set(ids) <= set(neighbors):
            raise ProtocolError('invalid_adopted_feedback_ids')
    else:
        raise ProtocolError('invalid_adopted_feedback_ids')
    return prediction, row['Revision Reason'], score(row['New Confidence']), ids


def verifier(text):
    row = fields(text, ('Score', 'Rationale'))
    return score(row['Score'])

