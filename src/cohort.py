"""Read-only historical cohort contract, shared through method_cohort's pinned wrapper."""
from collections import Counter
from pathlib import Path

from . import single_agent_poc as poc

COUNTS = dict.fromkeys(poc.NAMES, 50) | {'humaneval': 32}
COHORT_FILES = ('manifest.json', *poc.PLAN_FILES)


def load_cohort(path):
    manifest, items, refs, _ = poc.check_plan(Path(path), current=False)
    if (manifest['mode'] != poc.GENERATION_POLICY or manifest['config']['model'] != poc.MODEL or
            Counter(i['benchmark'] for i in items) != COUNTS or
            manifest['selected_count'] != 282 or manifest['nominal_calls'] != 282):
        raise ValueError('Expected the frozen 282-question single-answer validation cohort.')
    for item in items:
        if (item['split'] != 'validation' or item['answer_format'] != poc.FORMATS[item['benchmark']] or
                item['option_labels'] != ('ABCD' if item['benchmark'] == 'mmlu' else 'ABCDE')):
            raise ValueError('Invalid frozen cohort format or split.')
    smoke = manifest['smoke_keys']
    if (len(smoke) != len(set(smoke)) or not set(smoke) <= {i['key'] for i in items} or
            Counter(i['benchmark'] for i in items if i['key'] in smoke) != dict.fromkeys(poc.NAMES, 2)):
        raise ValueError('Expected exactly two historical smoke keys per benchmark.')
    return manifest, items, refs
