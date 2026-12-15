"""Read-only parent audit and additive schema-2 continuation; no inference."""
import json
import importlib.metadata
import platform
from pathlib import Path
import shutil
import sqlite3
import time

from ..arithmetic_data import ROOT,digest,object_hash
from .broker import Broker,METHODS,dumps
from .preparation import write,source_files,check_native,selected_items


INFRASTRUCTURE_CHANGES={'src/parallel_eval/broker.py','src/parallel_eval/preparation.py','src/parallel_eval/runner.py'}


def validate_scientific(packet):
    if packet['python']!=platform.python_version() or any(importlib.metadata.version(n)!=v for n,v in packet['versions'].items()):
        raise ValueError('Paid-parent runtime dependencies changed.')
    for name,h in packet['source'].items():
        if name.startswith(('src/','configs/','containers/')) and name not in INFRASTRUCTURE_CHANGES:
            if digest(ROOT/name)!=h:raise ValueError('Scientific/shared source or lock changed: '+name)


def validate_repair_proof(path):
    proof=json.loads((Path(path)/'verification.json').read_text())
    if (not proof.get('passed') or proof.get('seconds',0)<7200 or proof.get('new_responses',0)<20000 or
        proof.get('processes')!=6 or proof.get('workers')!=4 or proof.get('concurrent_scoring') is not True or
        proof.get('fault_matrix')!='full' or proof.get('fault_test_exit')!=0):
        raise ValueError('Complete sustained repair/fault/scoring verification required.')
    expected={'src/parallel_eval/broker.py','src/parallel_eval/telemetry.py','src/parallel_eval/soak.py'}
    metrics=proof.get('metrics',{})
    if (set(proof.get('tested_sources',{}))!=expected or metrics.get('sql_errors')!=0 or
        metrics.get('lock',{}).get('p99',1)>=.1 or metrics.get('hold',{}).get('p99',1)>=.05 or
        proof.get('bulk_bytes',0)<2_000_000_000 or proof.get('provider_calls_made')!=0 or
        proof.get('funding_receipts_created')!=0 or any(c.get('errors') for c in proof.get('children',[]))):
        raise ValueError('Repair source/size/latency/error evidence does not meet the acceptance gates.')
    audit=load_audit(proof['parent_audit_path'])
    if (proof.get('parent_audit_id')!=audit['audit_id'] or proof.get('audited_parent_plan_id')!=audit['parent_plan_id'] or
        proof['bulk_bytes']<2*Path(audit['snapshot'],'controller.sqlite3').stat().st_size):
        raise ValueError('Repair proof is not bound to the audited parent/realistic evidence size.')
    generators=[c for c in proof['children'] if c.get('method')]
    scorers=[c for c in proof['children'] if c.get('scorer')]
    if (len(generators)!=6 or {c['method'] for c in generators}!=set(METHODS) or
        any(c.get('new_responses',0)<=0 for c in generators) or len(scorers)!=1 or scorers[0].get('scores',0)<=0):
        raise ValueError('All six methods and the concurrent scorer must make verified progress.')
    for name,h in proof['tested_sources'].items():
        if digest(ROOT/name)!=h:raise ValueError('Tested controller source changed.')
    return proof


def head(root):
    with Broker(root).read() as db:
        r=db.execute('SELECT id,sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone()
        return dict(r) if r else None


def quiescent(root):
    root=Path(root)
    if list(root.glob('**/writer.lock')): raise ValueError('Parent writer lock remains; drain before auditing.')
    broker=Broker(root)
    with broker.read() as db:
        if json.loads(db.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0]):
            raise ValueError('Unsafe global halt needs explicit investigation.')
        if db.execute('SELECT count(*) FROM calls WHERE state!="response"').fetchone()[0]:
            raise RuntimeError('Unresolved/failed paid dispatch; no replacement authorized.')
        if db.execute('SELECT count(*) FROM memos WHERE state!="done"').fetchone()[0]:
            raise RuntimeError('Unresolved tool/local operation.')
        last=db.execute('SELECT max(started) FROM calls').fetchone()[0]
        if last and time.time()-last<60: raise ValueError('Parent rate window has not aged out.')
    return broker


def audit_parent(parent,output):
    parent,output=Path(parent).resolve(),Path(output).resolve()
    if output.exists(): raise ValueError('Use a fresh parent audit output.')
    original=quiescent(parent); before=head(parent)
    p=json.loads((parent/'plan.json').read_text())
    if object_hash({k:v for k,v in p.items() if k!='plan_id'})!=p['plan_id'] or original.identity['plan_id']!=p['plan_id']:
        raise ValueError('Parent plan/controller identity corrupt.')
    validate_scientific(p)
    for name,h in p['source'].items():
        if digest(parent/'source'/name)!=h: raise ValueError('Parent source capsule corrupt.')
        scientific=name.startswith('src/methods/') or name in {
            'src/parallel_eval/adapters.py','src/method_protocol.py','src/method_backend.py',
            'src/openai_client.py','src/code_support.py','src/code_evaluator.py','src/evaluation.py',
            'src/final_cohort.py','src/final_test_sample.py'}
        if scientific and digest(ROOT/name)!=h: raise ValueError('Scientific source changed: '+name)
    output.mkdir(parents=True); snap=output/'snapshot';snap.mkdir()
    source=sqlite3.connect(f'file:{original.path.resolve()}?mode=ro',uri=True)
    target=sqlite3.connect(snap/'controller.sqlite3')
    try: source.backup(target)
    finally: target.close();source.close()
    shutil.copyfile(parent/'controller.identity.json',snap/'controller.identity.json')
    if (parent/'evidence').exists(): shutil.copytree(parent/'evidence',snap/'evidence')
    broker=Broker(snap);broker.verify();status=broker.status()
    with broker.read() as db:
        counts={m:db.execute('SELECT count(*) FROM calls WHERE method=? AND started IS NOT NULL',(m,)).fetchone()[0] for m in METHODS}
        outcomes={m:object_hash([dict(r) for r in db.execute('SELECT key,value,sha256,score FROM outcomes WHERE method=? ORDER BY key',(m,))]) for m in METHODS}
    quiescent(parent)
    if head(parent)!=before: raise RuntimeError('Parent changed while auditing.')
    dispositions={m:dict(original_halt=s['halt'],all_responses_committed=True,local_operations_complete=True,
        new_replacement_allowance=0,original_exception_detail_unavailable=True,
        action='new_epoch_only_after_repair_verification') for m,s in status.items() if s['halt']}
    write(output/'local_stop_dispositions.json',dispositions)
    report=dict(schema=1,parent=str(parent),parent_plan_id=p['plan_id'],event_head=before,
        snapshot=str(snap),snapshot_sha256=digest(snap/'controller.sqlite3'),status=status,
        dispatch_counts=counts,outcome_score_hashes=outcomes,source=p['source'],
        parent_plan_sha256=digest(parent/'plan.json'),
        receipts={str(f):digest(f) for f in parent.glob('*_approval.json')},
        dispositions_sha256=digest(output/'local_stop_dispositions.json'),provider_calls_made=0)
    report['audit_id']=object_hash(report);write(output/'audit.json',report)
    return report


def load_audit(path):
    root=Path(path); r=json.loads((root/'audit.json').read_text())
    if object_hash({k:v for k,v in r.items() if k!='audit_id'})!=r['audit_id']:
        raise ValueError('Parent audit corrupt.')
    if digest(Path(r['snapshot'])/'controller.sqlite3')!=r['snapshot_sha256'] or digest(root/'local_stop_dispositions.json')!=r['dispositions_sha256']:
        raise ValueError('Parent audit evidence changed.')
    parent=Path(r['parent'])
    if digest(parent/'plan.json')!=r['parent_plan_sha256']:raise ValueError('Parent plan changed.')
    packet=json.loads((parent/'plan.json').read_text());validate_scientific(packet)
    for name,h in r['source'].items():
        if digest(parent/'source'/name)!=h:raise ValueError('Parent source capsule changed.')
    for name,h in r['receipts'].items():
        if digest(Path(name))!=h:raise ValueError('Historical receipt changed.')
    if {str(f) for f in parent.glob('*_approval.json')}!=set(r['receipts']):raise ValueError('Historical funding-receipt set changed.')
    if head(r['parent'])!=r['event_head']: raise ValueError('Parent advanced; prepare a new audit.')
    return r


def freeze_source(output):
    sources={str(p.relative_to(ROOT)):digest(p) for p in source_files()}
    for name in sources:
        target=Path(output)/'source'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    # New executable capsules are immutable to ordinary editor/process writes.
    for file in (Path(output)/'source').rglob('*'):
        if file.is_file():file.chmod(0o444)
    for directory in sorted((p for p in (Path(output)/'source').rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):directory.chmod(0o555)
    (Path(output)/'source').chmod(0o555)
    return sources


def import_snapshot(snapshot,broker):
    source=Broker(snapshot)
    # Payload publication is outside the SQL transactions. No live writer exists.
    with source.read() as db:
        batch=[]
        for r in db.execute('SELECT * FROM calls'):
            r=source.export_call(r)
            completion=json.loads(r['completion'])
            batch.append((r,broker.encode(json.loads(r['request'])) if r['request'] else None,broker.encode(completion),object_hash(completion)))
            if len(batch)>=128:
                _import_calls(broker,batch);batch=[]
        _import_calls(broker,batch)
        for table in ('memos','outcomes'):
            for r in db.execute('SELECT * FROM '+table):
                with broker.tx('import_'+table) as target:
                    if table=='memos':
                        target.execute('INSERT INTO memos VALUES(?,?,?,?,?)',tuple(r[k] for k in ['method','key','request_hash','value','state']))
                        broker.event(target,'memo',method=r['method'],key=r['key'],request_hash=r['request_hash'],value_sha256=object_hash(json.loads(r['value'])))
                    else:
                        target.execute('INSERT INTO outcomes VALUES(?,?,?,?,?)',tuple(r[k] for k in ['method','key','value','sha256','score']))
                        broker.event(target,'outcome',method=r['method'],key=r['key'],sha256=r['sha256'])
                        if r['score'] is not None: broker.event(target,'score',method=r['method'],key=r['key'],sha256=object_hash(json.loads(r['score'])))


def _import_calls(broker,batch):
    if not batch:return
    with broker.tx('import_calls') as db:
        for r,request,completion,h in batch:
            db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (r['method'],r['slot'],r['request_hash'],request,'response',completion,0,0,0,None,None))
            broker.event(db,'import_response',method=r['method'],slot=r['slot'],request_hash=r['request_hash'],completion_sha256=h)


def continue_repaired(parent,output,parent_audit,repair_verification,*,methods,workers=4):
    from .preparation import load
    parent,output=Path(parent).resolve(),Path(output).resolve()
    audit=load_audit(parent_audit);work_audit=load_work(parent_audit);quiescent(parent)
    if output.exists(): raise ValueError('Use a fresh continuation output.')
    if str(parent)!=audit['parent'] or workers!=4: raise ValueError('Parent or worker decision differs.')
    proof=validate_repair_proof(repair_verification)
    if proof['parent_audit_id']!=audit['audit_id']:raise ValueError('Repair proof belongs to a different paid-parent audit.')
    old=json.loads((parent/'plan.json').read_text());rows=[]
    for prior in old['methods']:
        m=prior['method'];state=audit['status'][m]
        if check_native(m,prior['native_path'])!=prior['native']: raise ValueError('Native scientific plan changed.')
        items,_=selected_items(prior['native_path'])
        if [i['key'] for i in items]!=prior['selected_keys']: raise ValueError('Sample membership changed.')
        rows.append(dict(prior,workers=4,remaining=580-state['committed'],base_calls=state['base_calls']+audit['dispatch_counts'][m],known=state['known'],held=state['held']))
    expected=[r['method'] for r in rows if r['remaining']]
    if list(methods)!=expected: raise ValueError('Active methods must be exactly the unfinished methods.')
    output.mkdir(parents=True)
    packet={k:v for k,v in old.items() if k not in ('plan_id','source','parent_snapshot','parent_preparation')}
    shutil.copytree(Path(parent_audit)/'snapshot',output/'paid_parent')
    packet.update(schema=2,purpose='final_accuracy_continuation',project_root=str(ROOT),output_root=str(output),
        active_methods=expected,methods=rows,workers_per_method=4,failures=[],
        parent_snapshot=dict(file='paid_parent/controller.sqlite3',sha256=audit['snapshot_sha256']),
        parent_continuation=dict(path=str(parent),plan_id=old['plan_id'],event_head=audit['event_head'],new_replacement_allowance=0),
        repair_verification=dict(path=str(Path(repair_verification).resolve()),sha256=digest(Path(repair_verification)/'verification.json')),
        parent_audit=dict(path=str(Path(parent_audit).resolve()),audit_id=audit['audit_id'],work_audit_id=work_audit['work_audit_id']),initial_work_files=work_audit['files'],source=freeze_source(output),provider_calls_made=0)
    packet['plan_id']=object_hash(packet);write(output/'plan.json',packet)
    broker=Broker.create(output,dict(plan_id=packet['plan_id'],purpose=packet['purpose']),rows)
    import_snapshot(audit['snapshot'],broker)
    for name,h in work_audit['files'].items():
        destination=output/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(parent/name,destination)
        if digest(destination)!=h:raise RuntimeError('Copied work artifact differs.')
    broker.verify()
    with broker.read() as db:
        for m,expected_hash in audit['outcome_score_hashes'].items():
            actual=object_hash([dict(r) for r in db.execute('SELECT key,value,sha256,score FROM outcomes WHERE method=? ORDER BY key',(m,))])
            if actual!=expected_hash: raise RuntimeError('Imported outcome/score bytes differ.')
    if head(parent)!=audit['event_head']:raise RuntimeError('Parent advanced during preparation.')
    write(output/'prepared.json',dict(plan_id=packet['plan_id'],provider_calls_made=0,active_methods=expected,new_replacement_allowance=0))
    load(output)
    return packet


def replay_pending(output,report):
    """Replay paid prefixes using read-only evidence and disposable local state."""
    import tempfile
    from .adapters import Adapter
    from .preparation import load,slot_owner
    from ..method_protocol import MethodCompletion
    from dataclasses import asdict
    packet=load(output);source=Broker(output);source.verify()
    return _replay_packet(packet,Path(output),source,report)


def _replay_packet(packet,output,source,report):
    from .adapters import Adapter
    from .preparation import selected_items,slot_owner
    from dataclasses import asdict
    import tempfile
    result={}
    class Frontier(Exception):pass
    for row in packet['methods']:
        method=row['method'];items,_=selected_items(row['native_path']);done=source.outcomes(method)
        if len(done)==580:
            result[method]=dict(completed_method_skipped=True,new_provider_calls=0,new_scores=0);continue
        with source.read() as db:
            slots=[r['slot'] for r in db.execute('SELECT slot FROM calls WHERE method=?',(method,))]
        counts={}
        for slot in slots:
            owner=slot_owner(method,slot,set(row['selected_keys']))
            if owner not in done:counts[owner]=counts.get(owner,0)+1
        method_report={}
        for key,expected in counts.items():
            item=next(i for i in items if i['key']==key);observed=[0];frontier={};overlay={}
            class Reader:
                def memo(self,m,k,payload,calculate):
                    with source.read() as db:saved=db.execute('SELECT * FROM memos WHERE method=? AND key=?',(m,k)).fetchone()
                    if saved:
                        if saved['request_hash']!=object_hash(payload) or saved['state']!='done':raise RuntimeError('Paid local operation differs.')
                        return json.loads(saved['value'])
                    if 'tool' in k:
                        frontier.update(kind='unexecuted_public_tool',key_hash=object_hash(k));raise Frontier()
                    if k not in overlay:overlay[k]=calculate()
                    return overlay[k]
            class Replay:
                guard=staticmethod(lambda:None)
                def __call__(self,slot,request):
                    cached=source.cached(method,slot,asdict(request))
                    if cached is None:
                        frontier.update(kind='next_missing_request',slot_hash=object_hash(slot),request_hash=__import__('src.parallel_eval.broker',fromlist=['request_hash']).request_hash(method,asdict(request)))
                        raise Frontier()
                    observed[0]+=1;return cached
            with tempfile.TemporaryDirectory(prefix='paid-prefix-replay-') as directory:
                work=Path(directory)
                if method=='todycomm':
                    initial=Path(output)/method/'work/episodes'/object_hash(key)/'state_0000.json'
                    target=work/'episodes'/object_hash(key)/'state_0000.json'
                    target.parent.mkdir(parents=True);shutil.copyfile(initial,target)
                adapter=Adapter(method,row['native_path'],row['native'],Reader(),work)
                try:adapter.execute({k:item[k] for k in ('key','benchmark','question','answer_format','option_labels')},Replay())
                except Frontier:pass
                else:frontier.update(kind='outcome_can_commit_without_new_call')
            if observed[0]!=expected:raise RuntimeError('Paid prefix replay did not reuse every committed response: '+method)
            method_report[key]=dict(committed_responses_replayed=observed[0],frontier=frontier)
        result[method]=dict(partials=method_report,new_provider_calls=0,new_scores=0)
    value=dict(plan_id=packet['plan_id'],replay=result,provider_calls_made=0,final_task_programs_executed=0)
    write(report,value);return value


def audit_completion(output,report):
    from .preparation import load
    packet=load(output);broker=Broker(output);broker.verify();status=broker.status()
    benchmarks={};calls={}
    with broker.read() as db:
        for method in METHODS:
            row=next(r for r in packet['methods'] if r['method']==method)
            items,_=selected_items(row['native_path'])
            by_benchmark={b:dict(target_questions=sum(i['benchmark']==b for i in items),committed=0,scored=0,correct=0,invalid=0)
                for b in dict.fromkeys(i['benchmark'] for i in items)}
            for r in db.execute('SELECT key,value,score FROM outcomes WHERE method=?',(method,)):
                b=r['key'].split('/')[0];counts=by_benchmark[b]
                counts['committed']+=1;counts['invalid']+=int(json.loads(r['value']).get('invalid',False))
                if r['score'] is not None:counts['scored']+=1;counts['correct']+=int(json.loads(r['score'])['correct'])
            for counts in by_benchmark.values():
                counts['remaining']=counts['target_questions']-counts['committed']
                counts['unscored']=counts['committed']-counts['scored']
                counts['accuracy_on_complete_benchmark']=counts['correct']/counts['target_questions'] if counts['scored']==counts['target_questions'] else None
            benchmarks[method]=by_benchmark
            calls[method]=status[method]['base_calls']+db.execute('SELECT count(*) FROM calls WHERE method=? AND started IS NOT NULL',(method,)).fetchone()[0]
    sessions=[json.loads(f.read_text()) for f in Path(output).glob('launch_*_timing.json')]
    value=dict(schema=1,purpose='parallel_accuracy_completion',plan_id=packet['plan_id'],methods=status,
        benchmarks=benchmarks,cumulative_physical_calls=calls,sessions=sessions,
        actual_parallel_active_elapsed_seconds=sum(s['elapsed_seconds'] for s in sessions) if sessions else None,
        observed_calendar_span_seconds=max(s['finished'] for s in sessions)-min(s['started'] for s in sessions) if sessions else None,
        elapsed_scope='Sessions in this continuation only; historical parent elapsed is not reconstructed or counted as zero.',
        complete=all(r['committed']==r['scored']==580 for r in status.values()),
        provider_calls_made_by_audit=0,standalone_runtime_estimate=None,
        note='Parallel elapsed is observed; validation-derived standalone estimates are a separate artifact. Parent interrupted segments remain separately linked.',
        parent=packet.get('parent_continuation'))
    write(report,value);return value


def audit_work(parent_audit):
    """Supplement an immutable DB audit with immutable episode/work-file hashes."""
    audit=load_audit(parent_audit);parent=Path(audit['parent']);quiescent(parent)
    files={str(f.relative_to(parent)):digest(f) for method in METHODS
           for f in (parent/method/'work').rglob('*') if f.is_file()}
    value=dict(schema=1,parent_audit_id=audit['audit_id'],parent_event_head=audit['event_head'],files=files,provider_calls_made=0)
    value['work_audit_id']=object_hash(value)
    write(Path(parent_audit)/'work_artifacts.json',value)
    return value


def load_work(parent_audit):
    audit=load_audit(parent_audit);value=json.loads((Path(parent_audit)/'work_artifacts.json').read_text())
    if value['parent_audit_id']!=audit['audit_id'] or object_hash({k:v for k,v in value.items() if k!='work_audit_id'})!=value['work_audit_id']:
        raise ValueError('Work-artifact audit corrupt.')
    current={str(f.relative_to(Path(audit['parent']))) for method in METHODS for f in (Path(audit['parent'])/method/'work').rglob('*') if f.is_file()}
    if current!=set(value['files']):raise ValueError('Paid work/episode file membership changed.')
    for name,h in value['files'].items():
        if digest(Path(audit['parent'])/name)!=h:raise ValueError('Paid work/episode artifact changed.')
    return value


def audit_prefixes(parent_audit,report):
    """Same read-only replay as the fresh packet, before sustained gates finish."""
    audit=load_audit(parent_audit);load_work(parent_audit)
    packet=json.loads((Path(audit['parent'])/'plan.json').read_text())
    validate_scientific(packet)
    return _replay_packet(packet,Path(audit['parent']),Broker(audit['snapshot']),report)
