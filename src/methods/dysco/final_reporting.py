"""Offline budget projection from retained development usage, never test scores."""
from collections import defaultdict
from pathlib import Path

from ...arithmetic_data import ROOT, digest
from ...paired_execution import read_json, read_rows
from .final_plan import check


def forecast(path, evidence_index=None):
    m,_,_ = check(path)
    if m.get('code_contract'):
        return dict(plan_id=m['plan_id'],supported_test_questions=m['supported_count'],
            unsupported_humaneval_test_questions=0,maximum_calls=m['maximum_calls'],
            expected_token_cost_usd=None,expected_elapsed_hours=None,
            proposed_hard_cap_usd=m['budget_nano_usd']/1e9,
            context_envelope_usd=m['bounds']['context_envelope_nano_usd']/1e9,
            reason='No compatible HumanEval development cost/throughput evidence.',final_test_authorized=False)
    evidence_index = Path(evidence_index or ROOT/'results/dysco_validation_index.json')
    index = read_json(evidence_index)
    root = Path(index['root'])
    review,acceptance = read_json(index['review']),read_json(index['acceptance'])
    old = read_json(root/'plan/manifest.json')
    scope = read_json(root/'scope.json')
    if (old['policy'] != m['policy'] or old['choices'] != m['choices'] or
            any(old['generation'][k] != m['generation'][k] for k in ('model','temperature','max_output_tokens','timeout','pricing')) or
            digest(root/'live/calls.jsonl') != acceptance['no_new_generation_journal_sha256'] or
            not acceptance['accounting_reconciled'] or not acceptance['full_trace_replay'] or
            not acceptance['credential_free_completed_resume'] or not review['actual_live']):
        raise ValueError('Development forecast evidence differs from frozen method/settings.')
    price = m['generation']['pricing']
    costs = defaultdict(lambda:defaultdict(list))
    reserved = defaultdict(int)
    for event in read_rows(root/'live/calls.jsonl'):
        benchmark = event['slot'].split('/')[0]
        if event['event']=='reserved':
            reserved[benchmark] += event['input_bound']+m['generation']['max_output_tokens']
        if event['event']!='response':
            continue
        stage = event['slot'].split('/round/')[1].split('/')[1]
        usage = event['completion']['usage']
        cost = ((usage['input_tokens']-usage['cached_input_tokens'])*price['input_nano_usd_per_token']+
                usage['cached_input_tokens']*price['cached_input_nano_usd_per_token']+
                usage['output_tokens']*price['output_nano_usd_per_token'])
        costs[benchmark][stage].append(cost)
    rows = {}
    for benchmark in costs:
        sample = review['per_benchmark'][benchmark]
        count = m['counts'][benchmark]
        stages = costs[benchmark]
        mean = lambda stage:sum(stages[stage])/len(stages[stage])
        rows[benchmark] = dict(test_questions=count,development_questions=sample['questions'],
            estimated_calls=sample['calls']/sample['questions']*count,
            estimated_cost_nano_usd=sample['cost_nano_usd']/sample['questions']*count,
            estimated_reserved_rate_tokens=reserved[benchmark]/sample['questions']*count,
            all_three_rounds_stage_mean_cost_nano_usd=(6*mean('solve')+3*(12*mean('critique')+6*mean('revise')+6*mean('verify')))*count)
    calls = sum(r['estimated_calls'] for r in rows.values())
    cost = sum(r['estimated_cost_nano_usd'] for r in rows.values())/1e9
    high = sum(r['all_three_rounds_stage_mean_cost_nano_usd'] for r in rows.values())/1e9
    timing_profile_matches = scope['profile'] == m['scheduling']
    reference_elapsed = calls/review['calls']*review['elapsed_seconds']
    return dict(plan_id=m['plan_id'],development_evidence_index=str(evidence_index),
        development_journal_sha256=acceptance['no_new_generation_journal_sha256'],
        supported_test_questions=2206,unsupported_humaneval_test_questions=80,
        estimated_calls=calls,estimated_token_cost_usd=cost,
        all_three_rounds_at_observed_stage_mean_cost_usd=high,
        proposed_hard_cap_usd=m['budget_nano_usd']/1e9,context_envelope_usd=m['bounds']['context_envelope_nano_usd']/1e9,
        expected_elapsed_hours_at_observed_throughput=reference_elapsed/3600 if timing_profile_matches else None,
        runtime_measurement_required=not timing_profile_matches,
        historical_reference_scheduling=scope['profile'],
        historical_reference_elapsed_hours=reference_elapsed/3600,
        request_spacing_only_floor_hours=max(0,calls-1)*m['scheduling']['minimum_start_gap_seconds']/3600,
        reserved_tpm_only_floor_hours=sum(r['estimated_reserved_rate_tokens'] for r in rows.values())/m['scheduling']['reserved_tokens_per_minute']/60,
        per_benchmark=rows,rates=price,final_test_authorized=False,paid_final_test_calls=0,
        assumptions=['Benchmark-stratified projection from four development questions per supported benchmark.',
                     'Cost evidence uses the same model, decoding, prompt/parser and policy; no use of final-test outcomes.',
                     'Observed elapsed time is applicable only when the scheduling profiles match; a new profile has no measured runtime yet.',
                     'Observed throughput includes network latency and within-question barriers; this is not pacing-only time.',
                     'Final-test difficulty, output length, shared account limits and hardware may change cost/time.',
                     'All-three-round stage-mean scenario is not a worst-case cost bound; the hard cap can halt an unfinished run.',
                     'No HumanEval adaptation or paid final inference is included. Account headroom is not verified.'])
