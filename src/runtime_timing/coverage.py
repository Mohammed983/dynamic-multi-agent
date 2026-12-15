"""Public input coverage diagnostics; never change membership or method settings."""
from collections import Counter
from pathlib import Path
import numpy as np

from ..arithmetic_data import ROOT,digest
from ..method_cohort import load_frozen_cohort
from .. import final_cohort,final_test_sample
from .membership import BENCHMARKS


def summarize(selected,parent,development):
    def lengths(rows):
        values=[len(r['question'].encode()) for r in rows]
        return dict(questions=len(values),utf8_bytes_quantiles=dict(zip(
            ('minimum','p25','median','p75','p95','maximum'),np.quantile(values,[0,.25,.5,.75,.95,1]).tolist())))
    def subjects(rows):
        counts=Counter(r.get('provenance',{}).get('subject') for r in rows)
        missing=counts.pop(None,0)
        return dict(questions=sum(counts.values())+missing,known_subjects=len(counts),missing_subject_metadata=missing,counts=dict(sorted(counts.items())))
    benchmarks={};target=final_test_sample.select(parent)
    for benchmark in BENCHMARKS:
        measured=[r for r in selected['items'] if r['benchmark']==benchmark and r['phase']=='measured']
        target_rows=[r for r in target if r['benchmark']==benchmark]
        lo=min(len(r['question'].encode()) for r in measured);hi=max(len(r['question'].encode()) for r in measured)
        benchmarks[benchmark]=dict(measured_validation=lengths(measured),fixed_test_target=lengths(target_rows),
            target_questions_outside_measured_length_range=sum(not lo<=len(r['question'].encode())<=hi for r in target_rows))
    by_key={r['key']:r for r in development}
    measured=[by_key[r['key']] for r in selected['items'] if r['benchmark']=='mmlu' and r['phase']=='measured']
    groups=dict(measured_validation=subjects(measured),historical_validation_pool=subjects([r for r in development if r['benchmark']=='mmlu']),
        fixed_test_target=subjects([r for r in target if r['benchmark']=='mmlu']),parent_test_153=subjects([r for r in parent if r['benchmark']=='mmlu']))
    absent=sorted(set(groups['fixed_test_target']['counts'])-set(groups['measured_validation']['counts']))
    return dict(schema=1,purpose='public_input_coverage_audit',membership_id=selected['membership_id'],benchmarks=benchmarks,
        mmlu_subjects=groups,target_subjects_absent_from_measured_sample=absent,
        reference_values_used=False,scores_used=False,membership_or_methods_changed=False,provider_calls_made=0,
        limitations=['Public length does not identify task difficulty, tools, stop rounds or API service time.',
            'Subject/length differences are disclosed; no test-derived correction is applied to the primary validation estimator.'])


def build(selected,bindings):
    cohort=Path(bindings['methods'][0]['native_path'])/'cohort'
    _,parent,_=final_cohort.check(cohort,current=False)
    _,development,_=load_frozen_cohort(ROOT/'results/gpt4o_mini_poc_v1/plan')
    report=summarize(selected,parent,development)
    report['final_test_lock_sha256']=digest(ROOT/'configs/final_test_sample_580.yaml')
    report['development_manifest_sha256']=digest(ROOT/'results/gpt4o_mini_poc_v1/plan/manifest.json')
    return report
