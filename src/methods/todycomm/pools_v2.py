"""All-six training freeze: source-train only, with a reserved internal holdout."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import yaml

from ... import humaneval_data
from ...arithmetic_data import question_group
from . import pools as original
from .plan import ROOT, DEFAULT_COHORT, cohort, digest
from .profile import ALL_SIX_PATH, load_profile, identity
from .recovery import publish
from .schemas import Task, fingerprint, integer

BENCHMARKS=('gsm8k','aqua_rat','multi_arith','svamp','mmlu','humaneval')
HUMANEVAL_ROOT=ROOT/'data/prepared/humaneval_v2'
MEMBERSHIP_LOCK=ROOT/'configs/todycomm/training_membership_v2.yaml'


def membership_lock(value):
    return dict(schema_version=1,profile_identity=value['profile_identity'],selection=value['selection'],
                memberships={name:{role:[r['question_id'] for r in value['records'] if r['task']['benchmark']==name and r['role']==role]
                                    for role in ('train','development')} for name in BENCHMARKS},
                public_projection_sha256=fingerprint([r['task'] for r in value['records']]),
                historical_public_sha256=value['audit']['historical_public_sha256'],
                historical_question_ids=value['audit']['historical_question_ids'])


def sources():
    records, identities = original.source_records()
    manifest = humaneval_data.check_preparation(HUMANEVAL_ROOT)
    identities['humaneval_v2_manifest'] = digest(HUMANEVAL_ROOT/'manifest.json')
    identities['humaneval_v2_lock'] = digest(ROOT/'configs/humaneval_sources_v2.yaml')
    if manifest['source_lock_sha256'] != identities['humaneval_v2_lock']:
        raise ValueError('HumanEval source preparation must use the active v2 lock.')
    for split in ('train','validation','test'):
        for item in humaneval_data.prepared_items(HUMANEVAL_ROOT,split=split,checked=True):
            public=Task(item.item_id,'humaneval',item.question,'code')
            records[item.item_id]=dict(question_id=item.item_id,role='development' if split=='validation' else split,
                                       task=asdict(public),reference=item.item_id)
    # MMLU's reserved-dev source is exclusion-only too.
    reserved_path=ROOT/'data/prepared/mmlu_v1/mmlu_reserved_dev_questions.jsonl'
    reserved=[json.loads(s) for s in reserved_path.read_text().splitlines()]
    identities['mmlu_reserved_dev_questions']=digest(reserved_path)
    _, historical, _ = cohort(DEFAULT_COHORT)
    historical_rows=[json.loads(s) for s in (DEFAULT_COHORT/'questions.jsonl').read_text().splitlines()]
    historical_ids={r['item_id'] for r in historical_rows}
    forbidden={question_group(t['question']) for t in historical}
    forbidden.update(question_group(r['task']['question']) for r in records.values() if r['role']!='train')
    forbidden.update(question_group(r['question']) for r in reserved)
    historical_code={question_group(t['question']) for t in historical if t['benchmark']=='humaneval'}
    eligible_code=[r for r in records.values() if r['task']['benchmark']=='humaneval' and r['role']=='train'
                   and question_group(r['task']['question']) not in forbidden]
    if len(eligible_code)>52 or any(question_group(r['task']['question']) in historical_code for r in eligible_code):
        raise ValueError('HumanEval eligibility audit failed.')
    exclusion=dict(historical_cohort_plan_id=original.cohort(DEFAULT_COHORT)[0]['plan_id'],
                   historical_question_count=len(historical), historical_public_sha256=fingerprint(historical),
                   historical_question_ids=sorted(historical_ids),
                   excluded_group_sha256=fingerprint(sorted(forbidden)),
                   excluded_group_count=len(forbidden),eligible_humaneval_training_ids=sorted(r['question_id'] for r in eligible_code),
                   reserved_dev_public_sha256=fingerprint(reserved))
    return records,identities,forbidden,exclusion


def build(records,identities,forbidden,exclusion, *, train_per_benchmark=32,development_per_benchmark=8,seed=888):
    """Deterministic, label-independent selection; no data role is sampled twice."""
    for name,value in (('train_per_benchmark',train_per_benchmark),('development_per_benchmark',development_per_benchmark)):
        integer(value,name,1)
    integer(seed,'seed')
    chosen,source_roles,seen=[],{},set()
    historical_ids=set(exclusion.get('historical_question_ids',[]))
    counts={}
    for index,name in enumerate(BENCHMARKS):
        available=sorted((r for r in records.values() if r['role']=='train' and r['task']['benchmark']==name
                          and question_group(r['task']['question']) not in forbidden
                          and r['question_id'] not in historical_ids),key=lambda r:r['question_id'])
        ordered=np.random.default_rng(seed+index).permutation(len(available))
        selected=[]
        for position in ordered:
            row=available[int(position)]
            group=question_group(row['task']['question'])
            if group in seen: continue
            seen.add(group)
            selected.append(row)
            if len(selected)==train_per_benchmark+development_per_benchmark: break
        if len(selected)!=train_per_benchmark+development_per_benchmark:
            raise ValueError('Not enough clean unique source-train questions for '+name)
        for j,row in enumerate(selected):
            role='train' if j<train_per_benchmark else 'development'
            chosen.append(dict(row,role=role))
            source_roles[row['question_id']]=dict(source_role='train',controller_role=role)
        counts[name]=dict(train=train_per_benchmark,development=development_per_benchmark)
    value=dict(schema_version=2,profile_identity=identity(ALL_SIX_PATH),profile_path=str(ALL_SIX_PATH),
               selection=dict(train_per_benchmark=train_per_benchmark,development_per_benchmark=development_per_benchmark,
                              seed=seed,algorithm='sorted_id_numpy_permutation_by_benchmark_then_question_group_dedup_v2'),
               records=chosen,source_identities=identities,source_roles=source_roles,counts=counts,
               audit=dict(**exclusion,question_level_disjoint=True,all_282_excluded_from_train_and_development=True,
                          active_validation_test_and_reserved_dev_excluded=True,references_runtime_visible=False))
    value['sha256']=fingerprint(value)
    return value


def prepare(path, **selection):
    load_profile(ALL_SIX_PATH)
    if Path(path).exists(): raise ValueError('Training freeze exists; choose a fresh path.')
    value=build(*sources(),**selection)
    publish(path,value)
    return value


def check(path, *, audit_sources=True, allow_relocated_profile=False):
    if type(allow_relocated_profile) is not bool:
        raise ValueError('Profile relocation requires an explicit boolean policy.')
    value=json.loads(Path(path).read_text())
    if (value.get('schema_version')!=2 or value.get('profile_identity')!=identity(ALL_SIX_PATH) or
            value.get('sha256')!=fingerprint({k:v for k,v in value.items() if k!='sha256'})):
        raise ValueError('All-six training freeze identity mismatch.')
    if audit_sources:
        args={k:value['selection'][k] for k in ('train_per_benchmark','development_per_benchmark','seed')}
        rebuilt=build(*sources(),**args)
        if allow_relocated_profile and rebuilt['profile_path']!=value['profile_path']:
            # Execution capsules may retain an earlier absolute profile path.
            # Verify its exact versioned contents, then compare all scientific
            # records/roles/source audits without rewriting the historical file.
            if fingerprint(load_profile(value['profile_path']))!=value['profile_identity']:
                raise ValueError('Relocated profile identity changed.')
            rebuilt=dict(rebuilt,profile_path=value['profile_path'])
            rebuilt['sha256']=fingerprint({k:v for k,v in rebuilt.items() if k!='sha256'})
        if rebuilt!=value: raise ValueError('Frozen memberships or references differ from audited source selection.')
        if not MEMBERSHIP_LOCK.exists() or yaml.safe_load(MEMBERSHIP_LOCK.read_text())!=membership_lock(value):
            raise ValueError('Frozen pools differ from the versioned training membership lock.')
    ids=[r['question_id'] for r in value['records']]
    groups=[question_group(r['task']['question']) for r in value['records']]
    if len(ids)!=len(set(ids)) or len(groups)!=len(set(groups)):
        raise ValueError('Duplicate questions cross the controller data boundary.')
    return value
