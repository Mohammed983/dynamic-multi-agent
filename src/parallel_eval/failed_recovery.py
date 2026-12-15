"""Offline, additive recovery of one reviewed unanswered DySCo request.

The paid controller and its halt remain untouched. A new controller retains all
charges, physical attempts, responses, outcomes and scores. Its one replacement
is request-hash bound and requires an explicit confirmation at launch.
"""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

from ..arithmetic_data import ROOT, digest, object_hash
from .broker import Broker, METHODS, request_hash
from .preparation import check_native, selected_items, slot_owner, write
from .recovery import freeze_source, head, validate_repair_proof, validate_scientific, _import_calls


def failure(review):
    return dict(method=review['method'],slot=review['slot'],request_hash=review['request_hash'],
        reservation=review['reservation_nano_usd'],lease=review['lease'],state='dispatched')


def inspect_parent(parent, review):
    parent=Path(parent).resolve()
    if (review.get('schema')!=1 or review.get('purpose')!='reviewed_exact_failed_dispatch_recovery' or
        review.get('method')!='dysco' or review.get('workers')!=4 or
        review.get('new_replacement_allowance')!=1 or review.get('budget_increase_nano_usd')!=0 or
        review.get('physical_call_cap_increase')!=0 or review.get('funding_authorized_by_preparation') is not False):
        raise ValueError('Unsupported recovery review or accounting policy.')
    if parent!=(ROOT/review['parent']).resolve():raise ValueError('Review names a different parent.')
    if list(parent.glob('**/writer.lock')):raise ValueError('Parent writer lock remains; drain before recovery.')
    packet=json.loads((parent/'plan.json').read_text());broker=Broker(parent)
    if (packet.get('schema')!=2 or packet.get('purpose')!='final_accuracy_continuation' or
        packet['plan_id']!=review['parent_plan_id'] or broker.identity['plan_id']!=packet['plan_id'] or
        object_hash({k:v for k,v in packet.items() if k!='plan_id'})!=packet['plan_id']):
        raise ValueError('Reviewed parent plan/controller identity differs.')
    validate_scientific(packet)
    for name,h in packet['source'].items():
        if digest(parent/'source'/name)!=h:raise ValueError('Paid source capsule changed: '+name)
    for files in packet['historical_files'].values():
        for name,h in files.items():
            if digest(ROOT/name)!=h:raise ValueError('Historical evidence changed: '+name)
    status=broker.status();method=review['method']
    if (status[method]['committed']!=review['expected_committed'] or
        status[method]['scored']!=review['expected_scored'] or status[method]['halt']!='OpenAIError' or
        any(status[m]['committed']!=580 or status[m]['scored']!=580 or status[m]['halt'] for m in METHODS if m!=method)):
        raise ValueError('Reviewed completion/halt inventory changed.')
    with broker.read() as db:
        if json.loads(db.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0]):
            raise ValueError('Global halt is outside this recovery.')
        if db.execute('SELECT count(*) FROM memos WHERE state!="done"').fetchone()[0] or db.execute('SELECT count(*) FROM scoring').fetchone()[0]:
            raise ValueError('Unfinished local work/scoring requires separate investigation.')
        unresolved=[dict(r) for r in db.execute('SELECT method,slot,request_hash,reservation,lease,state FROM calls WHERE state!="response"')]
        if unresolved!=[failure(review)]:raise ValueError('Unanswered request differs from the exact reviewed slot.')
        last=db.execute('SELECT max(started) FROM calls').fetchone()[0]
        if last and time.time()-last<60:raise ValueError('Parent rate window has not aged out.')
        row=db.execute('SELECT * FROM calls WHERE method=? AND slot=?',(method,review['slot'])).fetchone()
        if row['completion'] is not None or broker.decode(row['request']) is None:
            raise ValueError('Reviewed request is not an unanswered, reconstructible dispatch.')
    if (parent/'inbox'/f"{review['lease']}.json").exists():
        raise ValueError('A saved response exists; reconcile it instead of replacing it.')
    # verify() checks the complete chain, requests, responses, accounts, outcomes
    # and scores before its final unresolved-dispatch guard. Only this already
    # matched, named unanswered row may reach that guard during the audit.
    try:broker.verify()
    except RuntimeError as exc:
        if str(exc)!='Unresolved dispatch evidence; explicit recovery required.':raise
    else:raise ValueError('Expected the reviewed unresolved-dispatch guard.')
    return packet,broker,status


def copy_evidence(parent, snapshot):
    snapshot.mkdir()
    source=sqlite3.connect(Path(parent,'controller.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    target=sqlite3.connect(snapshot/'controller.sqlite3')
    try:source.backup(target)
    finally:target.close();source.close()
    shutil.copyfile(Path(parent)/'controller.identity.json',snapshot/'controller.identity.json')
    shutil.copytree(Path(parent)/'evidence',snapshot/'evidence')


def import_reviewed(snapshot, target, review):
    source=Broker(snapshot)
    with source.read() as db:
        batch=[]
        for row in db.execute('SELECT * FROM calls'):
            row=source.export_call(row)
            if row['state']!='response':
                if {k:row[k] for k in failure(review)}!=failure(review):raise ValueError('Unexpected import failure.')
                payload=target.encode(json.loads(row['request']))
                with target.tx('import_failure') as dest:
                    dest.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                        (row['method'],row['slot'],row['request_hash'],payload,'imported_failure',None,0,0,0,None,None))
                    target.event(dest,'import_failure',method=row['method'],slot=row['slot'],request_hash=row['request_hash'])
                continue
            value=json.loads(row['completion'])
            batch.append((row,target.encode(json.loads(row['request'])) if row['request'] else None,
                target.encode(value),object_hash(value)))
            if len(batch)>=128:_import_calls(target,batch);batch=[]
        _import_calls(target,batch)
        for table in ('memos','outcomes'):
            for row in db.execute('SELECT * FROM '+table):
                with target.tx('import_'+table) as dest:
                    if table=='memos':
                        dest.execute('INSERT INTO memos VALUES(?,?,?,?,?)',tuple(row[k] for k in ('method','key','request_hash','value','state')))
                        target.event(dest,'memo',method=row['method'],key=row['key'],request_hash=row['request_hash'],value_sha256=object_hash(json.loads(row['value'])))
                    else:
                        dest.execute('INSERT INTO outcomes VALUES(?,?,?,?,?)',tuple(row[k] for k in ('method','key','value','sha256','score')))
                        target.event(dest,'outcome',method=row['method'],key=row['key'],sha256=row['sha256'])
                        if row['score'] is not None:target.event(dest,'score',method=row['method'],key=row['key'],sha256=object_hash(json.loads(row['score'])))


def outcome_hashes(broker):
    with broker.read() as db:
        return {m:object_hash([dict(r) for r in db.execute('SELECT key,value,sha256,score FROM outcomes WHERE method=? ORDER BY key',(m,))]) for m in METHODS}


def check_binding(folder, packet):
    binding=packet['failure_recovery'];review=json.loads((Path(folder)/'recovery_review.json').read_text())
    if digest(Path(folder)/'recovery_review.json')!=binding['review_sha256'] or packet['failures']!=[failure(review)]:
        raise ValueError('Exact recovery review changed.')
    parent=ROOT/review['parent']
    if (head(parent)!=binding['event_head'] or digest(parent/'plan.json')!=binding['parent_plan_sha256'] or
        digest(parent/'controller.identity.json')!=binding['parent_identity_sha256']):
        raise ValueError('Reviewed parent advanced or changed; prepare a new recovery.')
    receipts={str(p):digest(p) for p in parent.glob('*_approval.json')}
    if receipts!=binding['parent_receipts']:raise ValueError('Historical funding receipts changed.')
    if list(parent.glob('**/writer.lock')):raise ValueError('Reviewed parent has an active writer.')
    if packet['active_methods']!=[review['method']] or packet['parent_continuation']['new_replacement_allowance']!=1:
        raise ValueError('Recovery launch scope differs.')
    initial=Broker(folder).identity
    if initial.get('replacement_slots')!=packet['failures']:raise ValueError('Replacement/controller binding changed.')
    for row in packet['methods']:
        state=binding['parent_status'][row['method']]
        if any(row[k]!=state[k] for k in ('budget','cap','known','held')) or row['base_calls']!=binding['cumulative_calls'][row['method']]:
            raise ValueError('Recovery changed retained accounting or ceilings.')


def prepare(review_path, output):
    review=json.loads(Path(review_path).read_text());parent=(ROOT/review['parent']).resolve();output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh recovery output; never rewrite paid evidence.')
    old,source,status=inspect_parent(parent,review);before=head(parent)
    proof_path=Path(old['repair_verification']['path'])
    if digest(proof_path/'verification.json')!=old['repair_verification']['sha256']:
        raise ValueError('Inherited controller repair evidence changed.')
    proof=validate_repair_proof(proof_path)
    if proof['bulk_bytes']<2*source.path.stat().st_size:
        raise ValueError('Inherited controller verification does not cover this evidence size.')
    rows=[];cumulative={}
    with source.read() as db:
        for prior in old['methods']:
            m=prior['method'];state=status[m]
            if check_native(m,prior['native_path'])!=prior['native']:raise ValueError('Native method changed.')
            items,_=selected_items(prior['native_path'])
            if [i['key'] for i in items]!=prior['selected_keys']:raise ValueError('Membership changed.')
            cumulative[m]=state['base_calls']+db.execute('SELECT count(*) FROM calls WHERE method=? AND started IS NOT NULL',(m,)).fetchone()[0]
            if (cumulative[m]>state['cap'] or state['known']+state['held']>state['budget'] or
                (state['committed']<580 and (cumulative[m]==state['cap'] or state['known']+state['held']==state['budget']))):
                raise ValueError('No retained call/budget headroom.')
            rows.append(dict(prior,workers=4,remaining=580-state['committed'],base_calls=cumulative[m],known=state['known'],held=state['held']))
    output.mkdir(parents=True);write(output/'recovery_review.json',review)
    copy_evidence(parent,output/'paid_parent')
    snapshot=Broker(output/'paid_parent')
    if head(output/'paid_parent')!=before:raise ValueError('Snapshot differs from reviewed parent.')
    work={}
    for method in METHODS:
        for path in (parent/method/'work').rglob('*'):
            if path.is_file():
                name=str(path.relative_to(parent));work[name]=digest(path)
                target=output/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    packet={k:v for k,v in old.items() if k not in ('plan_id','source','parent_snapshot','parent_audit','parent_preparation')}
    binding=dict(review_sha256=digest(output/'recovery_review.json'),event_head=before,parent_status=status,cumulative_calls=cumulative,
        parent_plan_sha256=digest(parent/'plan.json'),parent_identity_sha256=digest(parent/'controller.identity.json'),
        parent_receipts={str(p):digest(p) for p in parent.glob('*_approval.json')},outcome_score_hashes=outcome_hashes(snapshot))
    packet.update(output_root=str(output),active_methods=[review['method']],methods=rows,failures=[failure(review)],
        parent_snapshot=dict(file='paid_parent/controller.sqlite3',sha256=digest(output/'paid_parent/controller.sqlite3')),
        parent_continuation=dict(path=str(parent),plan_id=old['plan_id'],event_head=before,new_replacement_allowance=1),
        failure_recovery=binding,initial_work_files=work,source=freeze_source(output),provider_calls_made=0)
    packet['plan_id']=object_hash(packet);write(output/'plan.json',packet)
    broker=Broker.create(output,dict(plan_id=packet['plan_id'],purpose=packet['purpose'],replacement_slots=packet['failures']),rows)
    import_reviewed(output/'paid_parent',broker,review);broker.verify()
    if outcome_hashes(broker)!=binding['outcome_score_hashes']:raise RuntimeError('Imported outcome/score bytes differ.')
    if head(parent)!=before:raise RuntimeError('Parent advanced during preparation.')
    write(output/'prepared.json',dict(plan_id=packet['plan_id'],provider_calls_made=0,funding_receipts_created=0,
        active_methods=packet['active_methods'],remaining=580-review['expected_committed'],new_replacement_allowance=1,retained_unknown_charge_nano_usd=review['reservation_nano_usd']))
    from .preparation import load
    load(output)
    return packet


def replay_pending(output, report):
    """Replay every saved response in unfinished DySCo questions, without tools."""
    from .adapters import Adapter
    from .preparation import load
    packet=load(output);broker=Broker(output);broker.verify()
    row=next(r for r in packet['methods'] if r['method']=='dysco');items,_=selected_items(row['native_path'])
    done=broker.outcomes('dysco');counts={};result={}
    with broker.read() as db:
        for saved in db.execute('SELECT slot FROM calls WHERE method="dysco" AND state="response"'):
            owner=slot_owner('dysco',saved['slot'],set(row['selected_keys']))
            if owner not in done:counts[owner]=counts.get(owner,0)+1
    class Frontier(Exception):pass
    for key,expected in counts.items():
        item=next(i for i in items if i['key']==key);observed=[0];frontier={}
        class Replay:
            guard=staticmethod(lambda:None)
            def __call__(self,slot,request):
                payload=asdict(request);cached=broker.cached('dysco',slot,payload)
                if cached is None:
                    frontier.update(slot=slot,request_hash=request_hash('dysco',payload));raise Frontier()
                observed[0]+=1;return cached
        with tempfile.TemporaryDirectory(prefix='dysco-recovery-replay-') as directory:
            adapter=Adapter('dysco',row['native_path'],row['native'],broker,Path(directory))
            try:adapter.execute({k:item[k] for k in ('key','benchmark','question','answer_format','option_labels')},Replay())
            except Frontier:pass
            else:raise RuntimeError('Paid partial unexpectedly completed during replay.')
        if observed[0]!=expected:raise RuntimeError('Replay did not reuse every saved response.')
        result[key]=dict(committed_responses_replayed=observed[0],next_request=frontier)
    review=json.loads((Path(output)/'recovery_review.json').read_text());key=slot_owner('dysco',review['slot'],set(row['selected_keys']))
    if result.get(key,{}).get('next_request')!={'slot':review['slot'],'request_hash':review['request_hash']}:
        raise RuntimeError('Reconstructed failed request differs from the reviewed request.')
    value=dict(plan_id=packet['plan_id'],partials=result,provider_calls_made=0,final_task_programs_executed=0,funding_receipts_created=0)
    write(report,value);return value
