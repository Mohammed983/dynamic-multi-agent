"""Read committed timing evidence without provider access or output mutation."""
import json
from pathlib import Path
from collections import defaultdict

from ..arithmetic_data import digest,object_hash
from ..parallel_eval.broker import Broker
from ..parallel_eval.preparation import write
from .plans import check
from .membership import load as load_membership
from .estimate import estimate


def uninterrupted_launch(output,packet):
    sessions=[json.loads(f.read_text()) for f in Path(output).glob('launch_*_timing.json')]
    expected=set(packet['active_methods'])
    if packet.get('timing_recovery'):
        from .recovery import check_lineage
        check_lineage(output,packet)
        expected=set(packet['timing_recovery']['new_trial_methods'])
    if (len(sessions)!=1 or sessions[0].get('interrupted') is not False or
        set(sessions[0].get('methods',{}))!=expected or
        any(type(v) is not int or v!=0 for v in sessions[0]['methods'].values())):
        raise ValueError('A single successful uninterrupted launch is required; scoring-only recovery does not turn an interrupted trial into a fresh one.')
    return sessions


def measured_components(traces):
    result={}
    for method in dict.fromkeys(r['method'] for r in traces):
        result[method]={}
        for benchmark in dict.fromkeys(r['benchmark'] for r in traces if r['method']==method):
            rows=[r for r in traces if r['method']==method and r['benchmark']==benchmark]
            phases={}
            for phase in ('warmup','measured'):
                group=[r for r in rows if r['phase']==phase]
                service=defaultdict(float);waits=defaultdict(float);calls=[];reservations=[];billed=[]
                for row in group:
                    api=[s for s in row['steps'] if s['kind']=='api']
                    calls.append(len(api));reservations.append(sum(s['tokens'] for s in api))
                    usage=[s.get('usage') for s in api]
                    billed.append({k:sum(u.get(k,0) for u in usage) for k in
                        ('input_tokens','output_tokens','cached_input_tokens')} if all(isinstance(u,dict) for u in usage) else None)
                    for step in row['steps']:service[step['kind']]+=step['seconds']
                    for wait in row['exclusive_observed_waits']:waits[wait['kind']]+=wait['seconds']
                phases[phase]=dict(questions=len(group),complete=sum(r['complete'] for r in group),
                    invalid=sum(r.get('invalid',False) for r in group),
                    observed_generation_calendar_seconds=max(r['finished_utc'] for r in group)-min(r['started_utc'] for r in group),
                    api_calls_by_question=calls,reserved_tokens_by_question=reservations,billed_tokens_by_question=billed,
                    exclusive_service_seconds=dict(service),exclusive_observed_wait_seconds=dict(waits),
                    scoring_seconds=sum(r.get('observed_scoring_seconds',r['scoring_seconds']) for r in group),
                    observed_scorer_setup_seconds=sum(r.get('observed_scorer_setup_seconds',0.) for r in group))
            result[method][benchmark]=phases
    return result


def collect(output):
    output=Path(output);p=check(output);membership=load_membership(output/'membership.json')
    uninterrupted_launch(output,p)
    allowed={r['key']:r for r in membership['items']};broker=Broker(output)
    broker.verify();traces=[];startup={};scoring={};db=[];files={}
    for file in (output/'telemetry').glob('*.jsonl'):
        files[str(file.relative_to(output))]=digest(file)
        for line in file.open():
            r=json.loads(line)
            if r['operation']=='scoring':scoring[(r['method'],r['question_hash'])]=r
            if r['operation']=='db_transaction':db.append(r)
    for method in p['active_methods']:
        sessions=[]
        for file in (output/method).glob('startup_*.json'):
            value=json.loads(file.read_text());sessions.append(value)
            files[str(file.relative_to(output))]=digest(file)
        startup[method]=sum(r['startup_seconds'] for r in sessions)
        seen=set()
        with broker.read() as connection:
            outcomes={r['key']:dict(r) for r in connection.execute('SELECT key,sha256,score FROM outcomes WHERE method=?',(method,))}
        for file in (output/method/'traces').glob('*.json'):
            value=json.loads(file.read_text());key=value['key']
            if key not in allowed or key in seen or file.stem!=object_hash(key):raise ValueError('Foreign/duplicate timing trajectory.')
            item=allowed[key]
            if any(value[k]!=item[k] for k in ('benchmark','phase','stratum','stratum_weight')):raise ValueError('Trajectory membership/stratum mismatch.')
            if value.get('complete') and (key not in outcomes or outcomes[key]['sha256']!=value['outcome_sha256']):raise ValueError('Trajectory/outcome binding mismatch.')
            score=scoring.get((method,object_hash(key)))
            value['scoring_seconds']=score['seconds'] if score else None
            if value['scoring_seconds'] is None:raise ValueError('Missing measured scoring span; never substitute zero.')
            if 'evaluator_setup_seconds' not in score:raise ValueError('Missing separate scorer startup span.')
            value['observed_scoring_seconds']=score['seconds']
            value['observed_scorer_setup_seconds']=score['evaluator_setup_seconds']
            value['scoring_seconds']-=score['evaluator_setup_seconds']
            value['needs_evaluator']=item['answer_format']=='code' and not value.get('invalid')
            files[str(file.relative_to(output))]=digest(file);traces.append(value);seen.add(key)
        if seen!=set(allowed):raise ValueError('Timing sample incomplete; do not replace missing/invalid questions.')
        method_sessions={r['session'] for r in traces if r['method']==method}
        if len(method_sessions)!=1 or len(sessions)!=1:raise ValueError('Interrupted/multiple timing sessions cannot establish an uninterrupted fresh trial.')
        for benchmark in p['benchmark_order']:
            group=[r for r in traces if r['method']==method and r['benchmark']==benchmark]
            setup=max(r['observed_scorer_setup_seconds'] for r in group)
            for r in group:r['scorer_setup_seconds']=setup
    traces.sort(key=lambda r:(p['active_methods'].index(r['method']),p['benchmark_order'].index(r['benchmark']),r['phase'],r['sample_order'],r['key']))
    return p,traces,startup,files,db


def report(output,destination,*,draws=10000,seed=20261213):
    p,traces,startup,files,transactions=collect(output)
    result=estimate(traces,draws=draws,seed=seed,startup=startup)
    result.update(plan_id=p['plan_id'],membership_id=p['membership_id'],evidence_sha256=files,public_coverage_audit=p.get('public_coverage_audit'))
    if p.get('timing_recovery'):
        recovery=p['timing_recovery']
        result['timing_recovery']=recovery
        result['limitations'].append('Complete method trials were collected in reviewed separate epochs. The aborted G-Designer trial remains censored evidence; these intervals do not quantify provider failure probability or cross-session drift.')
    write(destination,result)
    measured=dict(schema=1,purpose='measured_validation_timing',plan_id=p['plan_id'],membership_id=p['membership_id'],
        startup_seconds=startup,methods=Broker(output).status(),
        benchmarks=measured_components(traces),
        measurement_conditions={method:[json.loads(f.read_text()) for f in (Path(output)/method).glob('startup_*.json')]
            for method in p['active_methods']},
        api_service_seconds=sum(s['seconds'] for r in traces for s in r['steps'] if s['kind']=='api'),
        observed_admission_wait_seconds=sum(s['seconds'] for r in traces for s in r['observed_waits'] if s['kind']=='admission'),
        scoring_seconds=sum(r['observed_scoring_seconds'] for r in traces),
        db_lock_seconds=sum(r['lock_seconds'] for r in transactions),
        db_transaction_seconds=sum(r['seconds'] for r in transactions),
        per_method_quota_policy=dict(rpm=500,reserved_tpm=200000,workers=4,one_active_method=True),
        note='Component sums overlap across workers; transaction hold includes commit. These are not additive batch elapsed.',
        sessions=[json.loads(f.read_text()) for f in Path(output).glob('launch_*_timing.json')],
        invalids=sum(r.get('invalid',False) for r in traces),provider_calls_made_by_report=0)
    if p.get('timing_recovery'):
        measured['timing_recovery']=p['timing_recovery']
        measured['accounting_scope']='Cumulative known costs, held charges and physical calls include the separately retained aborted trial; primary service traces contain only complete fresh method trials.'
    write(Path(destination).with_name('validation_timing_report.json'),measured)
    return result
