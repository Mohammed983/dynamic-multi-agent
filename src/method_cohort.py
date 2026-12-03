"""Public, read-only frozen cohort contract for workflow methods."""
from collections import Counter
from pathlib import Path

from . import single_agent_poc as poc
from .arithmetic_data import digest

EXPECTED_MANIFEST = 'd7b8e6525051043781e596760dc91537771f76dc90bb4af5137c6dd0a6d4b989'
COUNTS = dict.fromkeys(poc.NAMES, 50) | {'humaneval': 32}


def load_frozen_cohort(path, *, verify_sources=True):
    path = Path(path).resolve()
    if digest(path / 'manifest.json') != EXPECTED_MANIFEST:
        raise ValueError('Use the original frozen 282-question validation cohort.')
    manifest, items, refs, _ = poc.check_plan(path, current=False)
    if Counter(i['benchmark'] for i in items) != COUNTS or len(items) != 282:
        raise ValueError('Frozen cohort counts differ.')
    for item in items:
        labels = 'ABCD' if item['benchmark'] == 'mmlu' else 'ABCDE'
        if (item['split'] != 'validation' or item['answer_format'] != poc.FORMATS[item['benchmark']]
                or item['option_labels'] != labels):
            raise ValueError('Frozen cohort split or formatting differs.')
    smoke = manifest['smoke_keys']
    if (len(smoke) != len(set(smoke)) or not set(smoke) <= {i['key'] for i in items} or
            Counter(i['benchmark'] for i in items if i['key'] in smoke) != dict.fromkeys(poc.NAMES, 2)):
        raise ValueError('Expected two frozen smoke items per benchmark.')
    if verify_sources:
        for filename, checksum in manifest['sources'].items():
            if digest(Path(filename)) != checksum:
                raise ValueError('Frozen cohort source/preparation has changed.')
    return manifest, items, refs
