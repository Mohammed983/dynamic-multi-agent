"""Read-only benchmark membership reconstruction; no downloads or new splits."""
from dataclasses import asdict

import yaml

from ... import arithmetic_data, mmlu_data, single_agent_poc as poc
from ...benchmarks import AQUARAT, partition_indices
from ...arithmetic_data import question_group
from .plan import DEFAULT_COHORT, cohort, digest, ROOT
from .schemas import Task
from .training import freeze_pools, check_pools


def source_records():
    """Bind to the existing pinned sources and preserve their question-level roles."""
    cfg = poc.configuration(ROOT/'configs/gpt4o_mini_single_agent_poc.yaml')
    records, identities = {}, {}
    for name in ('gsm8k', 'aqua_rat'):
        rows, files = poc.native_source(cfg, name, fetch=False)
        identities.update(files)
        revision = cfg['gsm8k_revision' if name == 'gsm8k' else 'aqua_revision']
        for split, items in rows.items():
            validation = set(partition_indices(len(items), 'validation', 42, .2)) if name == 'gsm8k' and split == 'train' else set()
            for i, row in enumerate(items):
                role = 'test' if split == 'test' else 'development' if split == 'validation' or i in validation else 'train'
                key = f'{name}:{revision}:{split}:{i}'
                question = row['question'] if name == 'gsm8k' else AQUARAT.format_question(row['question'], row['options'])
                task = Task(key, name, question, 'numeric' if name == 'gsm8k' else 'option')
                records[key] = dict(question_id=key, role=role, task=asdict(task),
                                    reference=row['answer'] if name == 'gsm8k' else row['correct'].strip().upper())
    for api, root, names in ((arithmetic_data, ROOT/cfg['arithmetic_prepared'], ('multi_arith','svamp')),
                              (mmlu_data, ROOT/cfg['mmlu_prepared'], ('mmlu',))):
        manifest = api.check_preparation(root)
        identities[str((root/'manifest.json').resolve())] = digest(root/'manifest.json')
        for name in names:
            for split in ('train','validation','test'):
                for item in api.prepared_items(root, name, split, checked=True):
                    task = Task(item.item_id, name, item.question, 'option' if name == 'mmlu' else 'numeric',
                                'ABCD' if name == 'mmlu' else 'ABCDE')
                    records[item.item_id] = dict(question_id=item.item_id,
                        role='development' if split == 'validation' else split,
                        task=asdict(task), reference=item.reference)
    # Preserve historical exposure as development, even if an alias/old split
    # would otherwise suggest training. Compare text as well as original IDs.
    _, exposed, refs = cohort(DEFAULT_COHORT)
    by_text = {question_group(t['question']) for t in exposed if t['benchmark'] != 'humaneval'}
    for record in records.values():
        if record['role'] == 'train' and question_group(record['task']['question']) in by_text:
            record['role'] = 'development'
    for p in ('configs/mmlu_test_153.yaml', 'configs/arithmetic_sources.yaml', 'configs/mmlu_sources.yaml',
              'configs/gpt4o_mini_single_agent_poc.yaml'):
        identities[p] = digest(ROOT/p)
    identities['historical_cohort_manifest'] = digest(DEFAULT_COHORT/'manifest.json')
    lock = yaml.safe_load((ROOT/'configs/mmlu_test_153.yaml').read_text())
    if len(lock['question_ids']) != 153 or any(records[k]['role'] != 'test' for k in lock['question_ids']):
        raise ValueError('Frozen MMLU final-test identities are missing from test sources.')
    return records, identities


def prepare_pools(path, memberships):
    if set(memberships) != {'train','development'} or any(not memberships[k] for k in memberships):
        raise ValueError('Provide explicit train and development question IDs; no budget is selected automatically.')
    source, identities = source_records()
    selected = []
    for role, ids in memberships.items():
        for key in ids:
            row = source[key]
            if row['role'] != role:
                raise ValueError('Requested training/development membership conflicts with frozen source/exposure role.')
            selected.append(row)
    # Exclude all test questions, a stronger boundary than just MMLU's 153.
    exclusions = [r for r in source.values() if r['role'] == 'test']
    forbidden = {question_group(r['task']['question']) for r in exclusions}
    if any(question_group(r['task']['question']) in forbidden for r in selected):
        raise ValueError('Selected question also occurs in a test source.')
    return freeze_pools(path, selected, exclusion_records=exclusions, source_identities=identities)


def audit_pools(path):
    pools = check_pools(path)
    source, identities = source_records()
    if pools['source_identities'] != identities:
        raise ValueError('Training source identities differ from pinned local sources.')
    for record in pools['records']:
        if source.get(record['question_id']) != record:
            raise ValueError('Training record/reference/role differs from the pinned source.')
    if pools['exclusion_records'] != [r for r in source.values() if r['role'] == 'test']:
        raise ValueError('Training exclusions do not contain the full frozen test-source pools.')
    forbidden = {question_group(r['task']['question']) for r in pools['exclusion_records']}
    by_text = {}
    for r in pools['records']:
        text = question_group(r['task']['question'])
        if text in forbidden or text in by_text and by_text[text] != r['role']:
            raise ValueError('Question-level training leakage detected.')
        by_text[text] = r['role']
    return pools


def final_tasks():
    """All five supported test pools; MMLU uses the exact ordered 153 lock."""
    records, identities = source_records()
    lock = yaml.safe_load((ROOT/'configs/mmlu_test_153.yaml').read_text())
    selected = []
    for name in ('gsm8k','aqua_rat','multi_arith','svamp'):
        selected.extend(r for r in records.values() if r['task']['benchmark']==name and r['role']=='test')
    selected.extend(records[k] for k in lock['question_ids'])
    from collections import Counter
    if Counter(r['task']['benchmark'] for r in selected) != Counter(dict(gsm8k=1319,aqua_rat=254,multi_arith=180,svamp=300,mmlu=153)):
        raise ValueError('Final-test pool differs from the protocol counts.')
    return [r['task'] for r in selected], {r['task']['key']:r['reference'] for r in selected}, identities
