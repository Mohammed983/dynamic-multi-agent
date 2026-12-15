"""Offline stratified trajectory bootstrap with explicit four-worker quota replay."""
import heapq
import json
import math
from pathlib import Path
import numpy as np

from ..arithmetic_data import object_hash
from ..parallel_eval.preparation import write
from .membership import BENCHMARKS


def simulate(questions,*,workers=4,rpm=500,tpm=200000,gap=.12,service_scale=1.,token_scale=1.,scoring_scale=1.,kind_scales=None,state=None):
    if workers!=4:raise ValueError('Standalone estimator contract uses four workers.')
    if not questions:return dict(seconds=0.,generation_seconds=0.,scoring_seconds=0.)
    state=state or {};start=float(state.get('now',0.))
    heap=[];next_question=0;running={};last_dispatch=state.get('last_dispatch',-math.inf);resources=dict(state.get('resources',{}));finish=[]
    dispatches=[(max(d[0]+60,d[2]),d[0],d[1],d[2]) for d in state.get('dispatches',[])]
    heapq.heapify(dispatches);reserved=sum(d[2] for d in dispatches)
    for w in range(min(workers,len(questions))):
        running[w]=(next_question,0);next_question+=1;heapq.heappush(heap,(start,w))
    while heap:
        now,w=heapq.heappop(heap);q,step=running[w];trace=questions[q]
        if step==len(trace['steps']):
            finish.append(now)
            if next_question==len(questions):continue
            running[w]=(next_question,0);next_question+=1;heapq.heappush(heap,(now,w));continue
        s=trace['steps'][step];duration=float(s['seconds'])*service_scale*(kind_scales or {}).get(s['kind'],1.)
        if duration<0 or not math.isfinite(duration):raise ValueError('Invalid measured duration.')
        if s['kind']=='api':
            tokens=math.ceil(s['tokens']*token_scale)
            if tokens>tpm:raise ValueError('Single request infeasible under the frozen TPM ceiling.')
            while dispatches and dispatches[0][0]<=now:
                reserved-=heapq.heappop(dispatches)[2]
            if now-last_dispatch+1e-9<gap:
                heapq.heappush(heap,(last_dispatch+gap,w));continue
            if len(dispatches)>=rpm or reserved+tokens>tpm:
                # A request remains active until BOTH response and window expire.
                wake=dispatches[0][0]
                heapq.heappush(heap,(max(now+1e-9,wake),w));continue
            heapq.heappush(dispatches,(max(now+60,now+duration),now,tokens,now+duration));reserved+=tokens;last_dispatch=now
        resource=s.get('resource')
        if resource:
            now=max(now,resources.get(resource,0.));resources[resource]=now+duration
        running[w]=(q,step+1);heapq.heappush(heap,(now+duration,w))
    generation=max(finish,default=start)
    scorer_setup=max((float(q.get('scorer_setup_seconds',0.)) for q in questions if q.get('needs_evaluator')),default=0.)
    scoring=(sum(float(q.get('scoring_seconds',0.)) for q in questions)+scorer_setup)*scoring_scale
    return dict(seconds=generation+scoring-start,generation_seconds=generation-start,scoring_seconds=scoring,
        scorer_setup_seconds=scorer_setup*scoring_scale,
        state=dict(now=generation+scoring,dispatches=[(d[1],d[2],d[3]) for d in dispatches],last_dispatch=last_dispatch,resources=resources))


def maximum_call_scenario(rows):
    """Repeat observed per-call work to the native ceiling; this is not a bound."""
    workload=[]
    for row in rows:
        maximum=row.get('maximum_calls');segments=[];pending=[]
        for step in row['steps']:
            pending.append(step)
            if step['kind']=='api':segments.append(pending);pending=[]
        if maximum is None or (maximum and not segments):return None
        if maximum<len(segments):raise ValueError('Observed calls exceed the native ceiling.')
        steps=[s for i in range(maximum) for s in segments[i%len(segments)]] if segments else []
        workload.append(dict(row,steps=steps+pending))
    return workload


def lower_bound(rows,*,workers=4,rpm=500,tpm=200000,gap=.12):
    """Ignore inherited quota: finite-window burst and service lower bounds."""
    service=[sum(s['seconds'] for s in r['steps']) for r in rows]
    api=[s for r in rows for s in r['steps'] if s['kind']=='api']
    resources={}
    for row in rows:
        for step in row['steps']:
            if step.get('resource'):resources[step['resource']]=resources.get(step['resource'],0.)+step['seconds']
    rate=max(0,math.ceil(len(api)/rpm)-1,math.ceil(sum(s['tokens'] for s in api)/tpm)-1)*60
    generation=max(sum(service)/workers,max(service,default=0.),max(resources.values(),default=0.),rate,max(0,len(api)-1)*gap)
    setup=max((r.get('scorer_setup_seconds',0.) for r in rows if r.get('needs_evaluator')),default=0.)
    return generation+sum(r.get('scoring_seconds',0.) for r in rows)+setup


def estimate(traces,*,counts=None,draws=10000,seed=20261213,startup=None):
    counts=counts or dict.fromkeys(BENCHMARKS,100)|{'humaneval':80};startup=startup or {}
    if type(draws) is not int or draws<2:raise ValueError('At least two bootstrap draws required.')
    methods=sorted({r['method'] for r in traces});report={}
    for method in methods:
        estimates={};totals=np.zeros(draws);predictive_totals=np.zeros(draws)
        states=[None]*draws;future_states=[None]*draws;central_state=None;warm_state=None;warm_total=0.
        for benchmark,n in counts.items():
            all_rows=[r for r in traces if r['method']==method and r['benchmark']==benchmark and r['phase']=='measured']
            if len(all_rows)!=20 or any(not r['complete'] or r.get('cached') for r in all_rows):
                raise ValueError('Complete uncached 20-question validation timing required: '+method+'/'+benchmark)
            strata={h:sorted([r for r in all_rows if r['stratum']==h],key=lambda r:(r.get('sample_order',0),r['key'])) for h in range(4)}
            if any(len(g)!=5 for g in strata.values()):raise ValueError('Missing declared timing stratum.')
            weights=np.array([strata[h][0]['stratum_weight'] for h in range(4)])
            if not np.isclose(weights.sum(),1):raise ValueError('Invalid stratum weights.')
            allocation=np.floor(weights*n).astype(int)
            for h in np.argsort(-(weights*n-allocation))[:n-int(allocation.sum())]:allocation[h]+=1
            mean_times=[];pred_times=[]
            warm=sorted([r for r in traces if r['method']==method and r['benchmark']==benchmark and r['phase']=='warmup'],key=lambda r:r['stratum'])
            if len(warm)!=4 or any(not r['complete'] or r.get('cached') for r in warm):raise ValueError('Four complete uncached warm-up traces required.')
            base=[strata[h][j%5] for j in range(max(allocation)) for h,k in enumerate(allocation) if j<k]
            def cold_prefix(qs):return warm+qs[4:] if n>=4 else qs
            warm_base=base;base=cold_prefix(base)
            # Preserve paired question resampling across methods through stable
            # per-benchmark streams rather than consuming a method-dependent RNG.
            local_rng=np.random.default_rng(seed+list(counts).index(benchmark))
            positions=[(h,j%5) for j in range(max(allocation)) for h,k in enumerate(allocation) if j<k]
            for draw in range(draws):
                indices=local_rng.integers(0,5,size=(4,5));future_indices=local_rng.integers(0,5,size=n)
                workload=[strata[h][indices[h,j]] for h,j in positions]
                future=[strata[h][indices[h,future_indices[p]]] for p,(h,j) in enumerate(positions)]
                a=simulate(cold_prefix(workload),state=states[draw]);b=simulate(cold_prefix(future),state=future_states[draw])
                mean_times.append(a['seconds']);pred_times.append(b['seconds']);states[draw]=a['state'];future_states[draw]=b['state']
            samples=np.array(mean_times);prediction=np.array(pred_times);totals+=samples;predictive_totals+=prediction
            before=central_state;central=simulate(base,state=before);central_state=central['state']
            warm_result=simulate(warm_base,state=warm_state);warm_state=warm_result['state'];warm_total+=warm_result['seconds']
            minimum=lower_bound(base)
            if central['seconds']+1e-6<minimum:raise ValueError('Simulated runtime violates a service/rate lower bound.')
            # One observed provider session cannot identify provider-time drift.
            sensitivity={};infeasible={}
            for label,parameters in {
                'api_and_local_service_plus_50_percent':dict(service_scale=1.5),
                'reserved_tokens_plus_25_percent':dict(token_scale=1.25),
                'scoring_twice_as_slow':dict(scoring_scale=2.),
                'tools_and_encoders_twice_as_slow':dict(kind_scales={'tool':2.,'encoder':2.}),
                'unrelated_account_activity_leaves_half_capacity':dict(rpm=250,tpm=100000),
                'host_local_work_twice_as_slow':dict(kind_scales={kind:2. for kind in {s['kind'] for r in base for s in r['steps']} if kind!='api'})}.items():
                try:sensitivity[label]=simulate(base,state=before,**parameters)['seconds']
                except ValueError as exc:sensitivity[label]=None;infeasible[label]=str(exc)
            maximum=maximum_call_scenario(base)
            sensitivity['native_maximum_calls_repeating_observed_work']=simulate(maximum,state=before)['seconds'] if maximum is not None else None
            if maximum is None:infeasible['native_maximum_calls_repeating_observed_work']='Missing native ceiling or no measured per-call trajectory.'
            # Block resampling keeps the four length strata from a queue wave
            # together. It is a sensitivity calculation, not an IID confidence claim.
            block=[]
            for _ in range(min(draws,200)):
                waves=local_rng.integers(0,5,size=5)
                workload=[strata[h][int(waves[j])] for h,j in positions]
                block.append(simulate(cold_prefix(workload),state=before)['seconds'])
            estimates[benchmark]=dict(target_questions=n,measured_questions=20,
                estimated_seconds=central['seconds'],conditional_mean_interval_95=np.quantile(samples,[.025,.975]).tolist(),
                predictive_interval_95=np.quantile(prediction,[.025,.975]).tolist(),
                session_wave_sensitivity_interval_95=np.quantile(block,[.025,.975]).tolist(),
                sensitivity_seconds=sensitivity,scenario_infeasibility_or_missing=infeasible,
                warm_cache_estimated_seconds=warm_result['seconds'],service_and_rate_lower_bound_seconds=minimum,
                scoring_seconds=central['scoring_seconds'],
                scorer_setup_once_seconds=central['scorer_setup_seconds'],
                cold_prefix_questions=4,quota_carried_between_benchmarks=True,
                observed_invalid=sum(r.get('invalid',False) for r in all_rows))
        cold=float(startup.get(method,0.));totals+=cold;predictive_totals+=cold
        report[method]=dict(benchmarks=estimates,cold_start_seconds=cold,
            full_580_estimated_seconds=sum(r['estimated_seconds'] for r in estimates.values())+cold,
            warm_cache_full_580_estimated_seconds=warm_total,
            conditional_mean_interval_95=np.quantile(totals,[.025,.975]).tolist(),
            predictive_interval_95=np.quantile(predictive_totals,[.025,.975]).tolist())
    return dict(schema=1,purpose='validation_derived_standalone_estimate',target_counts=counts,
        workers=4,rpm=500,reserved_tpm=200000,minimum_start_gap_seconds=.12,bootstrap_draws=draws,bootstrap_seed=seed,
        methods=report,provider_calls_made=0,trace_hash=object_hash(traces),
        limitations=['Conditional empirical uncertainty only; provider drift and validation-to-test shift are not identified.',
            'Length strata represent the locked historical development cohort, not full subject/difficulty coverage.',
            'Quota waits are recomputed; measured admission waits are not added again.',
            'One session and five queue waves provide weak evidence for tails or temporal dependence.',
            'Maximum-call scenarios repeat measured service/reservations, assume unchanged prompt sizes, and are not runtime upper bounds.',
            'Account/host/tool sensitivities are assumptions, not statistical uncertainty or measured parallel interference.',
            'Standalone estimates do not establish parallel speedup, fairness, or parallel completion ETA.'])
