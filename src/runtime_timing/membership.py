"""Public-only validation timing membership; never select using outcomes."""
import json
from pathlib import Path
import re
import numpy as np
import yaml

from ..arithmetic_data import ROOT, digest, object_hash, question_group
from ..method_cohort import load_frozen_cohort
from ..parallel_eval.broker import durable_file, dumps

BENCHMARKS = ('gsm8k','aqua_rat','multi_arith','svamp','mmlu','humaneval')
DEFAULT = ROOT/'configs/standalone_timing_validation_20261212_v1.json'
DESIGN = ROOT/'docs/standalone_timing_parallel_accuracy_implementation_plan_20261212.md'
PUBLIC = ('key','benchmark','item_id','split','question','answer_format','option_labels')


def selected(design=DESIGN):
    manifest, historical, _ = load_frozen_cohort(ROOT/'results/gpt4o_mini_poc_v1/plan')
    he=yaml.safe_load((ROOT/'configs/humaneval_sources_v2.yaml').read_text())
    active=set(he['split_membership']['validation'])
    blocks=[json.loads(x) for x in re.findall(r'```json\n(.*?)\n```',Path(design).read_text(),re.S)]
    identities=next(x for x in blocks if isinstance(x.get('gsm8k'),dict) and 'warmup' in x['gsm8k'])
    hashes=next(x for x in blocks if isinstance(x.get('gsm8k'),str))
    rows=[]; strata={}
    for benchmark in BENCHMARKS:
        pool=[r for r in historical if r['benchmark']==benchmark and (benchmark!='humaneval' or r['item_id'] in active)]
        ordered=sorted(pool,key=lambda r:(len(r['question'].encode()),r['key']))
        rng=np.random.default_rng(20261212); groups=np.array_split(np.arange(len(ordered)),4)
        picks=[[ordered[int(i)] for i in rng.permutation(g)[:6]] for g in groups]
        warm=[g[0] for g in picks]; measured=[picks[q][j] for j in range(1,6) for q in range(4)]
        spec=identities[benchmark]
        explicit=[benchmark+'/'+spec.get('prefix','')+suffix for suffix in spec['warmup']+spec['measured']]
        if [r['key'] for r in warm+measured]!=explicit or object_hash(explicit)!=hashes[benchmark]:
            raise ValueError('Proposed validation membership differs; no substitution.')
        for phase,items in [('warmup',warm),('measured',measured)]:
            for index,r in enumerate(items):
                h=next(q for q,g in enumerate(picks) if r in g)
                rows.append(dict(**{k:r[k] for k in PUBLIC},phase=phase,order=index,stratum=h,
                    stratum_weight=len(groups[h])/len(pool),question_sha256=object_hash(r['question'])))
        strata[benchmark]=dict(eligible=len(pool),sizes=[len(g) for g in groups],ordered_keys_sha256=object_hash(explicit))
    public_he={r['item_id']:r['question'] for r in map(json.loads,(ROOT/'data/prepared/humaneval_v2/humaneval_validation_questions.jsonl').read_text().splitlines())}
    if any(public_he[r['item_id']]!=r['question'] for r in rows if r['benchmark']=='humaneval'):
        raise ValueError('Active HumanEval validation text differs.')
    return manifest, rows, strata


def role_audit(rows, bindings):
    """Audit actual fitting/holdout provenance across benchmark boundaries."""
    keys={r['key'] for r in rows}; groups={question_group(r['question']) for r in rows}
    sources={}; reports={}
    def bind(path):
        p=Path(path); sources[str(p.resolve())]=digest(p); return p
    def check(name, records):
        overlap_keys=keys & {r['key'] for r in records}
        overlap_groups=groups & {question_group(r['question']) for r in records}
        if overlap_keys or overlap_groups: raise ValueError('Timing role leakage: '+name)
        reports[name]=dict(records=len(records),key_overlap=0,question_group_overlap=0)
    packet=json.loads(bind(bindings).read_text())
    method={r['method']:r for r in packet['methods']}
    # All final-parent public inputs, not just the sampled 580.
    final=Path(method['dytopo']['native_path'])/'cohort/questions.jsonl'
    check('parent_test_2286',[json.loads(s) for s in bind(final).read_text().splitlines()])
    a=ROOT/'results/agentprune/choice_v2_format_check_12_live_v1/private.json'
    check('agentprune_actual_setup',json.loads(bind(a).read_text())['training'])
    t=ROOT/'results/todycomm/all_six_goal_20261201_f2a88d86/training_pools.json'
    rec=json.loads(bind(t).read_text())['records']
    check('todycomm_actual_fitting_and_internal_development',[dict(key=r['task']['key'],question=r['task']['question']) for r in rec])
    records=[]
    for entry in method['g_designer']['native']['checkpoints'].values():
        base=Path(entry['path']); m=json.loads(bind(base/'training_manifest.json').read_text())
        rr=[json.loads(s) for s in bind(base/'training_rows.jsonl').read_text().splitlines()]
        if sorted(r['key'] for r in rr)!=m['training_keys'] or sorted(question_group(r['question']) for r in rr)!=m['training_question_hashes']:
            raise ValueError('G-Designer training provenance changed.')
        records.extend(rr)
    check('g_designer_actual_training',records)
    from ..methods.st_evo import planning
    manifest,_,_=load_frozen_cohort(ROOT/'results/gpt4o_mini_poc_v1/plan')
    partitions=planning._training_partitions(manifest,42)
    records=[]; exposure=json.loads(bind(planning.TRAINING_EXPOSURE_LOCK).read_text())
    for benchmark,audit in method['st_evo']['native']['checkpoint_audit'].items():
        train,_,_=planning._select_training(partitions,benchmark,40,42,8,False)
        hold,_,_=planning._select_training(partitions,benchmark,40,42,8,True)
        if [r['key'] for r in train]!=audit['training_keys'] or [r['key'] for r in hold]!=audit['internal_holdout_keys']:
            raise ValueError('ST-EVO actual checkpoint fitting identities changed.')
        records.extend(train+hold)
    check('st_evo_actual_training_and_internal_holdout',records)
    if keys & {k for values in exposure['retired_training_keys'].values() for k in values}:
        raise ValueError('Retired training exposure in timing membership.')
    for p in ['configs/humaneval_sources_v2.yaml','configs/final_test_sample_580.yaml','configs/final_test_cohort.yaml']:
        bind(ROOT/p)
    return dict(checks=reports,sources=sources,provider_calls_made=0)


def freeze(output=DEFAULT, design=DESIGN, *, bindings=None):
    output=Path(output)
    if output.exists(): raise ValueError('Membership exists; never rewrite a frozen selection.')
    _,rows,strata=selected(design)
    bindings=bindings or ROOT/'results/parallel_sample_580_4_workers_20261211_v1/plan.json'
    audit=role_audit(rows,bindings)
    value=dict(schema=1,purpose='validation_timing',selection_seed=20261212,numpy_version=np.__version__,
        target_counts=dict.fromkeys(BENCHMARKS,100)|{'humaneval':80},workers=4,
        warmup_per_benchmark=4,measured_per_benchmark=20,strata=strata,items=rows,
        design_sha256=digest(Path(design)),role_audit=audit,provider_calls_made=0)
    value['membership_id']=object_hash(value)
    durable_file(output,(dumps(value)+'\n').encode())
    return value


def load(path=DEFAULT):
    p=json.loads(Path(path).read_text())
    if object_hash({k:v for k,v in p.items() if k!='membership_id'})!=p['membership_id'] or p['purpose']!='validation_timing':
        raise ValueError('Timing membership corrupt.')
    _,expected,_=selected()
    if p['items']!=expected: raise ValueError('Timing membership/source changed.')
    for name,h in p['role_audit']['sources'].items():
        if digest(Path(name))!=h: raise ValueError('Timing role provenance changed: '+name)
    return p
