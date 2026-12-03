"""Versioned AgentPrune choice extraction; never infer a label from reasoning."""
import re
from ...evaluation import extract_option_answer, validate_option_labels

LEGACY = 'explicit_choice_v1'
COSMETIC = 'explicit_choice_v2'
CONTRACTS = (LEGACY, COSMETIC)
# Count explicit declarations throughout the answer, even if duplicated/quoted.
# Numeric #### calculations are not option declarations.
DECLARATION = re.compile(r'(?:\banswer\s*(?::|is\b)|####)\s*(?:option\s+)?\(?([A-E])\b', re.I)
TERMINAL = re.compile(r'ANSWER: ([A-E])(?: \(([^()\r\n]{1,160})\))?\.?')


def extract_choice(text, *, option_labels='ABCDE', contract=LEGACY):
    validate_option_labels(option_labels)
    if contract == LEGACY:
        return extract_option_answer(text, option_labels=option_labels)
    if contract != COSMETIC:
        raise ValueError('Unsupported AgentPrune answer contract.')
    if not isinstance(text, str) or not text.strip():
        return None
    line = text.strip().splitlines()[-1].strip()
    if line.startswith('**'):
        # One balanced wrapper, optionally followed by a period.
        wrapped = line[:-1] if line.endswith('.') else line
        if not wrapped.endswith('**') or wrapped.count('**') != 2:
            return None
        line = wrapped[2:-2]
    match = TERMINAL.fullmatch(line)
    if not match or match[1] not in option_labels:
        return None
    annotation = match[2]
    if annotation and (re.search(r'\b[A-E]\b', annotation, re.I)
                       or re.search(r'answer|####|\*\*|`', annotation, re.I)):
        return None
    declarations = DECLARATION.findall(text)
    if len(declarations) != 1 or declarations[0].upper() != match[1]:
        return None
    return match[1]
