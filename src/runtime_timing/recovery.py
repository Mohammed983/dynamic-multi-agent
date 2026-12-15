"""Reviewed fresh method trials, retaining complete measurements and all charges.

Does not retry a request, erase a halt, reset a budget, or relabel cached timing.
The aborted G-Designer trial stays in its original immutable evidence. Only a
new explicitly funded method trial may create more provider requests.
"""
import ast
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sqlite3

from ..arithmetic_data import ROOT,digest,object_hash
from ..parallel_eval.broker import Broker,METHODS
from ..parallel_eval.preparation import write
from ..parallel_eval.recovery import freeze_source,_import_calls,head,validate_repair_proof
from .membership import load as load_membership

MEASUREMENT_FILES=('src/runtime_timing/traces.py','src/parallel_eval/adapters.py',
    'src/parallel_eval/broker.py','src/parallel_eval/telemetry.py',
    'src/parallel_eval/runner.py','src/openai_client.py','src/method_backend.py','experiments/frozen_launch.py')


def function_hash(path,name):
    tree=ast.parse(Path(path).read_text())
    node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    return object_hash(ast.dump(node,include_attributes=False))


def quiet(parent):
    if list(Path(parent).glob('**/writer.lock')):
        raise ValueError('Timing writer remains; do not recover a live or stale-locked run.')


def method_files(parent,method):
    root=Path(parent)
    return {str(p.relative_to(root)):digest(p) for sub in ('traces','work')
        for p in (root/method/sub).rglob('*') if p.is_file()} | {
        str(p.relative_to(root)):digest(p) for p in (root/method).glob('startup_*.json')}


def audit(parent,output):
    """Read-only diagnosis and stable snapshot; never constructs a provider."""
    from .plans import check
    parent=Path(parent).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh recovery review directory.')
    quiet(parent);p=check(parent,current=False);broker=Broker(parent);before=head(parent)
    membership=load_membership(parent/'membership.json');keys={i['key'] for i in membership['items']}
    sessions=[dict(file=str(f),sha256=digest(f),value=json.loads(f.read_text())) for f in parent.glob('launch_*_timing.json')]
    if len(sessions)!=1:raise ValueError('Review requires one recorded original launch.')
    statuses=broker.status();completed=[];incomplete=[];trace_reviews={}
    for method in METHODS:
        traces=[json.loads(f.read_text()) for f in (parent/method/'traces').glob('*.json')]
        if statuses[method]['committed']==statuses[method]['scored']==144:
            if (statuses[method]['halt'] or sessions[0]['value']['methods'].get(method)!=0 or
                len(traces)!=144 or {t['key'] for t in traces}!=keys or
                any(not t['complete'] or t.get('cached') for t in traces) or len({t['session'] for t in traces})!=1):
                raise ValueError('Completed method lacks a clean fresh trial: '+method)
            broker.verify(method=method);completed.append(method)
        else:incomplete.append(method)
        trace_reviews[method]=dict(files=method_files(parent,method),complete=sum(t['complete'] for t in traces),
            censored=sum(not t['complete'] for t in traces),sessions=sorted({t['session'] for t in traces}))
    errors=[]
    telemetry={}
    for f in (parent/'telemetry').glob('*.jsonl'):
        telemetry[str(f.relative_to(parent))]=digest(f)
        for line in f.open():
            row=json.loads(line)
            if row.get('operation')=='call_error' and row.get('phase')=='provider':errors.append(row)
    with broker.read() as db:
        calls=[dict(r) for r in db.execute('SELECT method,slot,request_hash,state,lease,reservation,started FROM calls')]
        memo_pending=db.execute('SELECT count(*) FROM memos WHERE state!="done"').fetchone()[0]
        outcomes={m:object_hash([dict(r) for r in db.execute('SELECT key,value,sha256,score FROM outcomes WHERE method=? ORDER BY key',(m,))]) for m in METHODS}
    if memo_pending:raise ValueError('Unfinished tool intent requires separate review.')
    unresolved=[r for r in calls if r['state']!='response']
    if (len(unresolved)!=1 or unresolved[0]['method']!='g_designer' or
        not any(e.get('lease')==unresolved[0]['lease'] and e.get('http_status')==520 for e in errors)):
        raise ValueError('Recovery is restricted to the reviewed single G-Designer HTTP 520 failure.')
    if statuses['g_designer']['committed'] or any(statuses[m]['committed'] for m in ('dysco','todycomm')):
        raise ValueError('This recovery must not discard a completed question from an unfinished method.')
    output.mkdir(parents=True);snapshot=output/'snapshot';snapshot.mkdir()
    source=sqlite3.connect(broker.path.resolve().as_uri()+'?mode=ro',uri=True);target=sqlite3.connect(snapshot/'controller.sqlite3')
    try:source.backup(target)
    finally:source.close();target.close()
    shutil.copyfile(parent/'controller.identity.json',snapshot/'controller.identity.json')
    shutil.copytree(parent/'evidence',snapshot/'evidence')
    quiet(parent)
    if head(parent)!=before:raise ValueError('Original run changed during review.')
    review=dict(schema=1,purpose='reviewed_method_timing_recovery',parent=str(parent),parent_plan_id=p['plan_id'],
        parent_plan_sha256=digest(parent/'plan.json'),event_head=before,status=statuses,completed_methods=completed,
        remaining_methods=incomplete,trace_reviews=trace_reviews,telemetry=telemetry,
        outcome_score_hashes=outcomes,dispatch_counts={m:sum(r['method']==m and r['started'] is not None for r in calls) for m in METHODS},
        reviewed_unresolved_call=unresolved[0],provider_error=next(e for e in errors if e.get('lease')==unresolved[0]['lease']),
        receipts={str(f.relative_to(parent)):digest(f) for f in parent.glob('*_approval.json')},
        original_launch=sessions[0],snapshot=str(snapshot),snapshot_sha256=digest(snapshot/'controller.sqlite3'),
        interpretation='HTTP 520 is an API-side failure. Billing/response unknown; retain the full reservation. No completed G-Designer outcome exists.',
        provider_calls_made=0,funding_receipts_created=0)
    review['review_id']=object_hash(review);write(output/'review.json',review);return review


def load_review(path):
    path=Path(path);r=json.loads((path/'review.json').read_text());parent=Path(r['parent']);quiet(parent)
    if object_hash({k:v for k,v in r.items() if k!='review_id'})!=r['review_id']:raise ValueError('Recovery review changed.')
    if digest(parent/'plan.json')!=r['parent_plan_sha256'] or head(parent)!=r['event_head']:
        raise ValueError('Reviewed parent changed.')
    if digest(Path(r['snapshot'])/'controller.sqlite3')!=r['snapshot_sha256']:raise ValueError('Review snapshot changed.')
    for name,h in r['receipts'].items():
        if digest(parent/name)!=h:raise ValueError('Original funding receipt changed.')
    for name,h in r['telemetry'].items():
        if digest(parent/name)!=h:raise ValueError('Original operational evidence changed.')
    for m,row in r['trace_reviews'].items():
        if method_files(parent,m)!=row['files']:raise ValueError('Original method timing or checkpoint evidence changed.')
    if digest(Path(r['original_launch']['file']))!=r['original_launch']['sha256']:raise ValueError('Original launch evidence changed.')
    return r


def check_lineage(output,packet):
    output=Path(output);lineage=packet['timing_recovery']
    if digest(output/lineage['review_file'])!=lineage['review_sha256']:raise ValueError('Recovery review binding changed.')
    r=load_review(lineage['review_path'])
    if r['review_id']!=lineage['review_id']:raise ValueError('Recovery review ID differs.')
    if digest(output/lineage['policy_file'])!=lineage['policy_sha256']:raise ValueError('Recovery policy changed.')
    for name,h in lineage['inherited_files'].items():
        if digest(output/name)!=h:raise ValueError('Inherited complete timing evidence changed.')
    if set(lineage['reused_methods'])!=set(r['completed_methods']) or set(lineage['new_trial_methods'])!=set(r['remaining_methods']):
        raise ValueError('Recovery method scope changed.')
    return r


def prepare(review_path,policy_path,output):
    """Prepare only. A terminal funding flag is required to start new trials."""
    from .plans import check
    r=load_review(review_path);parent=Path(r['parent']);old=check(parent,current=False)
    policy=json.loads(Path(policy_path).read_text());output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh source-bound timing recovery root.')
    if (policy['review_id']!=r['review_id'] or policy['parent_plan_id']!=old['plan_id'] or
        policy['restart_whole_methods']!=['g_designer'] or policy['request_retries']!=0 or
        policy['reuse_complete_methods']!=r['completed_methods'] or
        policy['new_trial_methods']!=r['remaining_methods']):raise ValueError('Reviewed recovery policy differs.')
    for name,h in old['source'].items():
        scientific=name.startswith('src/methods/') or name in MEASUREMENT_FILES
        if scientific and digest(ROOT/name)!=h:raise ValueError('Scientific or timing instrumentation changed: '+name)
    if function_hash(parent/'source/src/runtime_timing/runtime.py','run_worker')!=function_hash(ROOT/'src/runtime_timing/runtime.py','run_worker'):
        raise ValueError('Per-method timing execution changed.')
    validate_repair_proof(old['repair_verification']['path'])
    count=r['dispatch_counts']['g_designer']
    if policy['additional_aborted_trial_call_allowance']!={'g_designer':count}:raise ValueError('Aborted trial allowance must be exactly its retained physical attempts.')
    old_decision=json.loads(next(parent.glob('*_approval.json')).read_text())
    budgets=dict(old_decision['budgets']);caps={x['method']:x['cap'] for x in old['methods']}
    caps['g_designer']+=count
    budgets['g_designer']+=r['status']['g_designer']['known']+r['status']['g_designer']['held']
    rows=[]
    for row in old['methods']:
        m=row['method'];s=r['status'][m]
        rows.append(dict(row,cap=caps[m],base_calls=s['base_calls']+r['dispatch_counts'][m],known=s['known'],held=s['held'],budget=budgets[m]))
    output.mkdir(parents=True)
    for name in ['membership.json','public_coverage_audit.json']:
        shutil.copyfile(parent/name,output/name)
    for name in old['assets']:
        destination=output/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(parent/name,destination)
    next(x for x in rows if x['method']=='st_evo')['asset_path']=str(output/'native_st_evo')
    inherited={}
    for m in r['completed_methods']:
        for name,h in r['trace_reviews'][m]['files'].items():
            target=output/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(parent/name,target);inherited[name]=h
    for name in r['telemetry']:
        lines=[line for line in (parent/name).open() if json.loads(line).get('method') in r['completed_methods']]
        if lines:
            target=output/'telemetry'/('inherited_'+Path(name).name);target.parent.mkdir(exist_ok=True)
            target.write_text(''.join(lines));inherited[str(target.relative_to(output))]=digest(target)
    shutil.copyfile(Path(review_path)/'review.json',output/'recovery_review.json')
    shutil.copyfile(policy_path,output/'recovery_policy.json')
    lineage=dict(review_file='recovery_review.json',review_sha256=digest(output/'recovery_review.json'),review_path=str(Path(review_path).resolve()),
        review_id=r['review_id'],policy_file='recovery_policy.json',policy_sha256=digest(output/'recovery_policy.json'),
        reused_methods=r['completed_methods'],new_trial_methods=r['remaining_methods'],inherited_files=inherited,
        parent_plan_id=old['plan_id'],aborted_trial='g_designer',retained_unknown_held=r['status']['g_designer']['held'],
        additional_aborted_trial_call_allowance=policy['additional_aborted_trial_call_allowance'],
        primary_trial_policy='One fresh uninterrupted complete 144-question trial per method; completed trials may come from reviewed epochs. Censored trials remain separately disclosed.')
    packet=dict(old,output_root=str(output),methods=rows,timing_recovery=lineage,source=freeze_source(output))
    packet.pop('plan_id');packet['plan_id']=object_hash(packet);write(output/'plan.json',packet)
    broker=Broker.create(output,dict(plan_id=packet['plan_id'],purpose='validation_timing',
        timing_recovery_id=r['review_id'],reused_timing_methods=r['completed_methods']),rows,pool_rpm=500,pool_tpm=200000)
    source=Broker(r['snapshot'])
    with source.read() as db:
        for m in r['completed_methods']:
            batch=[]
            for row in db.execute('SELECT * FROM calls WHERE method=?',(m,)):
                row=source.export_call(row);value=json.loads(row['completion'])
                batch.append((row,broker.encode(json.loads(row['request'])) if row['request'] else None,broker.encode(value),object_hash(value)))
                if len(batch)>=128:_import_calls(broker,batch);batch=[]
            _import_calls(broker,batch)
            for table in ('memos','outcomes'):
                for row in db.execute('SELECT * FROM '+table+' WHERE method=?',(m,)):
                    with broker.tx('import_'+table) as target:
                        if table=='memos':
                            target.execute('INSERT INTO memos VALUES(?,?,?,?,?)',tuple(row[k] for k in ['method','key','request_hash','value','state']))
                            broker.event(target,'memo',method=m,key=row['key'],request_hash=row['request_hash'],value_sha256=object_hash(json.loads(row['value'])))
                        else:
                            target.execute('INSERT INTO outcomes VALUES(?,?,?,?,?)',tuple(row[k] for k in ['method','key','value','sha256','score']))
                            broker.event(target,'outcome',method=m,key=row['key'],sha256=row['sha256'])
                            broker.event(target,'score',method=m,key=row['key'],sha256=object_hash(json.loads(row['score'])))
    broker.verify()
    with broker.read() as db:
        for m in r['completed_methods']:
            observed=object_hash([dict(row) for row in db.execute('SELECT key,value,sha256,score FROM outcomes WHERE method=? ORDER BY key',(m,))])
            if observed!=r['outcome_score_hashes'][m]:raise ValueError('Inherited outcomes or scores differ.')
        if db.execute('SELECT count(*) FROM calls WHERE method="g_designer"').fetchone()[0]:raise ValueError('Fresh G-Designer trial contains cached responses.')
    decision=dict(plan_id=packet['plan_id'],purpose='validation_timing',funding_confirmed=True,new_replacement_allowance=0,
        issued_at=datetime.now(timezone.utc).isoformat(),expires_at=old_decision['expires_at'],budgets_nano_usd=budgets,call_caps=caps,
        measurement_conditions=old_decision['measurement_conditions'],
        authorization=dict(original_user_scope='Unlimited budget for validation timing; subsequent request to review and fix G-Designer.',
            launch_requires='Explicit terminal --funding-confirmed; no inference during recovery preparation.',
            reviewed_fresh_trial='G-Designer had zero committed outcomes. All four aborted attempts remain in the parent; fresh trial gets its original 2160-call allowance in addition to those four retained attempts.'),
        recovery_review_id=r['review_id'],fresh_trial_methods=r['remaining_methods'],reused_methods=r['completed_methods'])
    write(output/'funding_decision.json',decision);(output/'funding_decision.json').chmod(0o600)
    write(output/'prepared.json',dict(plan_id=packet['plan_id'],provider_calls_made=0,new_replacement_allowance=0,reused_methods=r['completed_methods']))
    check(output);return packet
