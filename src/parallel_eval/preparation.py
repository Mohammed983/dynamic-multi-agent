"""Offline, streaming audits and immutable continuation preparation."""
from dataclasses import asdict
import importlib
import importlib.metadata
import platform
import json
import os
from pathlib import Path
import shutil

from ..arithmetic_data import ROOT, digest, object_hash
from .. import final_cohort, final_test_sample
from ..method_protocol import MethodCompletion, validate_completion, validate_usage
from .broker import Broker, METHODS, MODEL, dumps, cost

OLD=ROOT/'results/evaluation_queue_20261210_18h_v1'
DEFAULT=ROOT/'results/parallel_sample_580_4_workers_20261211_v1'


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        f.write(dumps(value)+'\n');f.flush();os.fsync(f.fileno())


def source_files():
    paths=[p for folder in ['src','experiments','configs','containers'] for p in (ROOT/folder).rglob('*')
           if p.is_file() and (p.suffix in ['.py','.json','.yaml','.sh'] or p.name=='Dockerfile') and '__pycache__' not in p.parts]
    paths += [ROOT/'.dockerignore',ROOT/'containers/humaneval/Dockerfile']
    return sorted(set(paths))


def native_plan(method):
    if method in ['dytopo','todycomm']:
        return ROOT/f'results/{method}_sample_580/plan'
    return OLD/method/'plan'


def check_native(method,path):
    module='final_plan' if method in ['st_evo','agentprune'] else 'final'
    value=importlib.import_module(f'src.methods.{method}.{module}').check(path,current=False)
    if method=='agentprune':
        from ..methods.agentprune.artifacts import verified
        value=json.loads((Path(path)/'plan.json').read_text());return verified(value)
    return value[0]


def selected_items(path):
    _,items,refs=final_cohort.check(Path(path)/'cohort',current=False)
    return final_test_sample.select(items),refs


def limits(method,p):
    if method=='agentprune':return p['limits']['budget_nano_usd'],p['limits']['max_calls']
    if method=='todycomm':return p['sample_budget_nano_usd'],p['nominal_calls']
    if method=='st_evo':return p['config']['budget_nano_usd'],p['nominal_calls']
    return p['budget_nano_usd'],p.get('nominal_call_cap',p.get('maximum_calls',p.get('nominal_calls')))


def normalized_old_outcomes(method,root,p,items):
    allowed={i['key'] for i in items};out={};proof={}
    if method=='st_evo':
        path=root/'outcomes.jsonl'
        for line in path.open() if path.exists() else []:
            r=json.loads(line)
            if (r['plan_id']!=p['plan_id'] or object_hash({k:v for k,v in r.items() if k!='sha256'})!=r['sha256']
                    or r['key'] not in allowed or r['key'] in out):raise ValueError('Invalid historical ST-EVO outcome.')
            key=r['key'];out[key]=dict(prediction=r['parsed']['prediction'],invalid=r['parsed']['invalid'],raw=r,
                                     imported=True,source_sha256=r['sha256'])
            slot=r.get('terminal_slot',f'final_test/{key}/final')
            proof[slot]=r['final_response_sha256']
    elif method=='todycomm':
        from ..methods.todycomm.all_six import _episode
        for f in (root/'results').glob('*.json'):
            r=json.loads(f.read_text());key=r['task']['key']
            if key not in allowed or key in out or f.name!=object_hash(key)+'.json':raise ValueError('Foreign TodyComm result.')
            item=next(i for i in items if i['key']==key)
            public={k:item[k] for k in r['task']}
            if r['task']!=public or _episode(root,key)!=r or r['simulated'] is not False:
                raise ValueError('Historical TodyComm episode/result mismatch.')
            out[key]=dict(prediction=r['final']['prediction'],invalid=r['final']['prediction'] is None,
                          raw=r,imported=True,source_sha256=digest(f))
    else:
        # These runs currently have zero completed answers. Fail closed if that changes.
        for directory,pattern in [('results','*.json'),('.','result_*.json')]:
            if list((root/directory).glob(pattern)):raise ValueError('New historical outcomes require audited importer: '+method)
    return out,proof


def slot_owner(method,slot,keys):
    if method=='st_evo':slot=slot.removeprefix('final_test/')
    if method=='agentprune':slot=slot.removeprefix('evaluation/pruned/')
    for key in keys:
        if slot.startswith(key+'/'):return key
    raise ValueError('Unselected historical call slot.')


def import_shared(method,root,p,items,completed,proof):
    """Verify the full hash chain without retaining multi-gigabyte logprob traces."""
    path=root/'calls.jsonl';starts={};states={};responses={};previous=None;seen_proofs=set()
    known=held=0;calls=0;failures=[];expected_text={}
    if method=='todycomm':
        for value in completed.values():
            raw=value['raw'];key=raw['task']['key']
            for round_record in raw['trace']:
                for output in round_record['outputs']:
                    slot=f'{key}/round/{output["round"]}/agent/{output["agent"]}'
                    expected_text[slot]=object_hash(output['text'])
    keys={i['key'] for i in items}
    if not path.exists():return dict(base_calls=0,known=0,held=0),[],{}
    with path.open() as f:
        for line in f:
            if not line.endswith('\n'):raise ValueError('Truncated historical journal.')
            r=json.loads(line);h=object_hash({k:v for k,v in r.items() if k!='sha256'})
            if r.get('identity')!=p['plan_id'] or r.get('previous')!=previous or r.get('sha256')!=h:
                raise ValueError('Historical call chain mismatch: '+method)
            previous=h;event=r['event'];attempt=r['attempt'];slot=r['slot'];owner=slot_owner(method,slot,keys)
            if event=='reserved':
                if attempt in starts or r.get('parent') is not None:raise ValueError('Unexpected prior replacement.')
                request=r['request']
                if object_hash(request)!=r['request_sha256']:raise ValueError('Historical request hash mismatch.')
                starts[attempt]=r;states[attempt]='reserved';held+=r['reservation'];calls+=1
            elif event=='dispatched':
                if states.get(attempt)!='reserved':raise ValueError('Unmatched dispatch.')
                states[attempt]='dispatched'
            elif event in ['response','failed']:
                start=starts.get(attempt)
                if not start or states.get(attempt)!='dispatched' or start['slot']!=slot:raise ValueError('Unmatched call outcome.')
                states[attempt]=event
                if event=='response':
                    c=validate_completion(MethodCompletion(**r['completion']))
                    if (c.model!=MODEL or not validate_usage(c.usage) or c.usage['input_tokens']>start['input_bound'] or
                            c.usage['output_tokens']>2048 or cost(c.usage)>start['reservation']):raise ValueError('Unsafe old response.')
                    known+=cost(c.usage);held-=start['reservation']
                    if slot in expected_text and expected_text[slot]!=object_hash(c.text):
                        raise ValueError('Historical TodyComm output/journal text mismatch.')
                    if owner not in completed:responses[slot]=(start['request_sha256'],asdict(c))
                    if slot in proof:
                        if proof[slot]!=h:raise ValueError('Old outcome response binding changed.')
                        seen_proofs.add(slot)
                elif r.get('usage') is not None:raise ValueError('Known-usage failure needs explicit audit.')
            else:raise ValueError('Unknown historical call event.')
    if set(proof)!=seen_proofs:raise ValueError('Missing outcome response evidence.')
    for attempt,state in states.items():
        if state!='response':
            start=starts[attempt]
            if slot_owner(method,start['slot'],keys) in completed:raise ValueError('Completed question has unresolved call.')
            failures.append(dict(method=method,attempt=attempt,slot=start['slot'],state=state,
                request_hash=start['request_sha256'],reservation=start['reservation'],journal_head=previous))
    if method=='todycomm':
        allslots={s['slot'] for a,s in starts.items() if states[a]=='response'}
        for value in completed.values():
            if not set(value['raw']['call_ids'])<=allslots:raise ValueError('TodyComm result missing calls.')
    return dict(base_calls=calls,known=known,held=held),failures,responses


def audit_other(method,root,p,items):
    if method=='agentprune':
        from ..methods.agentprune.artifacts import verified,read,identity
        from ..methods.agentprune.final_ledger import FinalLedger
        run=verified(read(root/'run.json'))
        if run['plan_id']!=identity(p) or run['simulated']:raise ValueError('AgentPrune run binding mismatch.')
        ledger=FinalLedger(root,identity(run),run['limits'],run['pricing'],2048,simulated=False)
        sums=ledger.summary()['evaluation']
        failures=[]
        for slot,c in ledger.calls.items():
            slot_owner(method,slot,{i['key'] for i in items})
            if c['response']:raise ValueError('New AgentPrune responses require importer review.')
            failures.append(dict(method=method,slot=slot,state='failed' if c['failure'] else 'dispatched',
                request_hash=c['dispatch']['prompt_sha256'],reservation=c['dispatch']['reservation'],journal_head=ledger.previous))
        return dict(base_calls=sums['calls'],known=sums['known_nano_usd'],held=sums['held_nano_usd']),failures,{}
    if method=='g_designer':
        from ..methods.g_designer.final_execution import ParallelJournal
        journal=ParallelJournal(root,p)
        journal.assert_recoverable()
        if journal.starts:raise ValueError('New G-Designer calls require importer review.')
        artifacts={}
        for key,r in journal.artifacts.items():
            if key=='execution/header':continue
            if not key.endswith('/graph'):raise ValueError('Unexpected historical G-Designer operation.')
            artifacts[key]=dict(request_hash=r['request_hash'],value=r['value'])
        return dict(base_calls=0,known=0,held=0),[],artifacts
    raise ValueError('Unknown audit method.')


def prepare(folder=DEFAULT):
    folder=Path(folder).resolve()
    if folder.exists():raise ValueError('Use a fresh directory; existing continuation is immutable.')
    folder.mkdir(parents=True)
    rows=[];imports={};all_failures=[];outcomes={};source_bindings={}
    for method in METHODS:
        print('Auditing '+method,flush=True)
        path=native_plan(method);p=check_native(method,path);items,refs=selected_items(path)
        if len(items)!=580 or p.get('selected_keys',p.get('ordered_question_keys',p.get('supported_keys')))!=[i['key'] for i in items]:raise ValueError('Exact sample mismatch.')
        root=OLD/method/'run'
        if (root/'writer.lock').exists():raise ValueError('Old method has an active/stale writer lock; inspect first: '+method)
        old,proof=normalized_old_outcomes(method,root,p,items);outcomes[method]=old
        if method in ['agentprune','g_designer']:account,failures,cache=audit_other(method,root,p,items)
        else:account,failures,cache=import_shared(method,root,p,items,old,proof)
        budget,cap=limits(method,p)
        if account['known']+account['held']>budget or account['base_calls']>cap:raise ValueError('Historical cap exceeded.')
        row=dict(method=method,native_path=str(path),native=p,budget=budget,original_cap=cap,replacement_call_allowance=len(failures),cap=cap+len(failures),**account,
                 selected_keys=[i['key'] for i in items],remaining=580-len(old),workers=4)
        rows.append(row);imports[method]=cache;all_failures+=failures
        tracked=[f for f in root.rglob('*') if f.is_file() and not any(x in f.parts for x in ['plan','source'])]
        source_bindings[method]={str(f.relative_to(ROOT)):digest(f) for f in tracked}
        if method=='todycomm':
            # Preserve the old episode identity, including the pending request's state.
            if (root/'episodes').exists():shutil.copytree(root/'episodes',folder/method/'work/episodes')
        print(f'{method}: {len(old)} committed, {580-len(old)} pending, {len(failures)} exact recovery slots',flush=True)
    source={str(p.relative_to(ROOT)):digest(p) for p in source_files()}
    # Historical algorithm sources must match, except for the verified RNG-context extension.
    for method in METHODS:
        for old_file in (OLD/'source/src/methods'/method).glob('*.py'):
            rel=old_file.relative_to(OLD/'source');current=ROOT/rel
            if current.exists() and digest(current)!=digest(old_file) and str(rel)!='src/methods/st_evo/runtime.py':
                raise ValueError('Historical scientific/execution source changed; review before continuation: '+str(rel))
    packet=dict(schema=1,output_root=str(folder),python=platform.python_version(),versions={n:importlib.metadata.version(n) for n in ['torch','numpy','openai','tiktoken','sentence-transformers','transformers']},cohort='final_test_sample_580_v1',methods=rows,failures=all_failures,
                historical_files=source_bindings,source=source,aggregate_rpm=3000,aggregate_reserved_tpm=1200000,
                static_sparse_reservation=dict(rpm=500,reserved_tpm=200000),initial_pool=[2500,1000000],
                per_method_rpm=500,per_method_reserved_tpm=200000,workers_per_method=4,
                policy='replay_exact_saved_responses_one_explicit_historical_slot_replacement_stop_on_new_failure',
                provider_calls_made=0)
    packet['plan_id']=object_hash(packet)
    write(folder/'plan.json',packet)
    for p in source_files():
        target=folder/'source'/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    broker=Broker.create(folder,dict(plan_id=packet['plan_id']),rows)
    with broker.tx() as db:
        for method,cache in imports.items():
            for slot,value in cache.items():
                if method=='g_designer':
                    broker.event(db,'memo',method=method,key=slot,request_hash=value['request_hash'],value_sha256=object_hash(value['value']))
                    db.execute('INSERT INTO memos VALUES(?,?,?,?,?)',(method,slot,value['request_hash'],dumps(value['value']),'done'))
                else:
                    h,c=value
                    broker.event(db,'import_response',method=method,slot=slot,request_hash=h,completion_sha256=object_hash(c))
                    db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                        (method,slot,h,None,'response',dumps(c),0,0,0,None,None))
        for failure in all_failures:
            broker.event(db,'import_failure',method=failure['method'],slot=failure['slot'],request_hash=failure['request_hash'])
            db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (failure['method'],failure['slot'],failure['request_hash'],None,'imported_failure',None,0,0,0,None,None))
    for method,values in outcomes.items():
        for key,value in values.items():broker.outcome(method,key,value)
    broker.verify()
    write(folder/'prepared.json',dict(plan_id=packet['plan_id'],provider_calls_made=0,
          remaining={r['method']:r['remaining'] for r in rows},exact_replacement_slots=all_failures))
    return packet


def load(folder, *, historical=True):
    folder=Path(folder);p=json.loads((folder/'plan.json').read_text())
    if not (folder/'prepared.json').is_file():raise ValueError('Preparation did not finish; do not launch or regenerate imported work.')
    ready=json.loads((folder/'prepared.json').read_text())
    if ready.get('plan_id')!=p.get('plan_id') or ready.get('provider_calls_made')!=0:
        raise ValueError('Preparation completion marker mismatch.')
    if object_hash({k:v for k,v in p.items() if k!='plan_id'})!=p['plan_id']:raise ValueError('Continuation plan corrupt.')
    if p.get('output_root')!=str(folder.resolve()):raise ValueError('Continuation binds one exact output root; no copied-run budget.')
    if p['python']!=platform.python_version() or any(importlib.metadata.version(n)!=v for n,v in p['versions'].items()):
        raise ValueError('Frozen runtime dependencies changed.')
    for name,h in p['source'].items():
        from .launch_support import execution_root
        if digest(execution_root(ROOT)/name)!=h or digest(folder/'source'/name)!=h:raise ValueError('Source changed; prepare a fresh continuation: '+name)
    if historical:
        for fs in p['historical_files'].values():
            for name,h in fs.items():
                if digest(ROOT/name)!=h:raise ValueError('Historical evidence changed: '+name)
    if p.get('parent_snapshot'):
        snapshot=p['parent_snapshot']
        if digest(folder/snapshot['file'])!=snapshot['sha256']:raise ValueError('Paid parent snapshot changed.')
    for row in p['methods']:
        if check_native(row['method'],row['native_path'])!=row['native']:raise ValueError('Native scientific plan changed.')
        items,_=selected_items(row['native_path'])
        if [i['key'] for i in items]!=row['selected_keys']:raise ValueError('Membership changed.')
    for name,h in p.get('initial_work_files',{}).items():
        if digest(folder/name)!=h:raise ValueError('Initial paid work/episode artifact changed.')
    broker=Broker(folder)
    if broker.identity['plan_id']!=p['plan_id']:raise ValueError('Controller/plan identity mismatch.')
    if p.get('failure_recovery'):
        from .failed_recovery import check_binding
        check_binding(folder,p)
    with broker.read() as db:
        saved_keys={}
        for saved in db.execute('SELECT method,key FROM outcomes'):saved_keys.setdefault(saved['method'],set()).add(saved['key'])
    for row in p['methods']:
        if not saved_keys.get(row['method'],set())<=set(row['selected_keys']):raise ValueError('Foreign committed question in controller.')
    return p


def refresh_offline_preparation(parent,output):
    """Create a fresh source freeze from audited imports, before any new inference.

    Preserves the parent packet. A paid/dispatched continuation can never use this
    shortcut; that requires a separately reviewed recovery with its own charges.
    """
    parent,output=Path(parent).resolve(),Path(output).resolve()
    old=json.loads((parent/'plan.json').read_text())
    if not (parent/'prepared.json').is_file() or json.loads((parent/'prepared.json').read_text()).get('plan_id')!=old.get('plan_id'):
        raise ValueError('Parent offline preparation is incomplete.')
    if object_hash({k:v for k,v in old.items() if k!='plan_id'})!=old['plan_id']:raise ValueError('Parent packet corrupt.')
    for name,h in old['source'].items():
        if digest(parent/'source'/name)!=h:raise ValueError('Parent source capsule corrupt.')
    previous=Broker(parent);previous.verify()
    with previous.read() as db:
        if db.execute('SELECT count(*) FROM calls WHERE started IS NOT NULL').fetchone()[0]:
            raise ValueError('Cannot refresh after dispatch; preserve paid evidence and prepare explicit recovery.')
        calls=[previous.export_call(r) for r in db.execute('SELECT * FROM calls')]
        memos=[dict(r) for r in db.execute('SELECT * FROM memos')]
        outcomes=[dict(r) for r in db.execute('SELECT * FROM outcomes')]
        if any(r['halt'] for r in db.execute('SELECT halt FROM methods')):raise ValueError('Parent has failed runtime evidence.')
    if output.exists():raise ValueError('Use a fresh continuation directory.')
    expected_text={}
    for saved in outcomes:
        if saved['method']=='todycomm':
            raw=json.loads(saved['value'])['raw'];key=raw['task']['key']
            for round_record in raw['trace']:
                for value in round_record['outputs']:
                    expected_text[f'{key}/round/{value["round"]}/agent/{value["agent"]}']=object_hash(value['text'])
    for line in (OLD/'todycomm/run/calls.jsonl').open():
        event=json.loads(line)
        if event['event']=='response' and event['slot'] in expected_text and object_hash(event['completion']['text'])!=expected_text[event['slot']]:
            raise ValueError('Historical TodyComm result/response binding changed.')
    for row in old['methods']:
        if check_native(row['method'],row['native_path'])!=row['native']:raise ValueError('Native scientific plan changed.')
    packet={k:v for k,v in old.items() if k not in ['plan_id','source']}
    packet['output_root']=str(output)
    for row in packet['methods']:
        original=row.get('original_cap',row['cap'])
        allowance=sum(f['method']==row['method'] for f in packet['failures'])
        row.update(original_cap=original,replacement_call_allowance=allowance,cap=original+allowance)
    packet['python']=platform.python_version()
    packet['versions']={n:importlib.metadata.version(n) for n in ['torch','numpy','openai','tiktoken','sentence-transformers','transformers']}
    packet['parent_preparation']=dict(path=str(parent),plan_id=old['plan_id'],reason='fresh_executable_freeze_before_any_new_provider_dispatch')
    packet['source']={str(p.relative_to(ROOT)):digest(p) for p in source_files()}
    packet['plan_id']=object_hash(packet)
    output.mkdir(parents=True);write(output/'plan.json',packet)
    for p in source_files():
        dest=output/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    broker=Broker.create(output,dict(plan_id=packet['plan_id']),packet['methods'])
    with broker.tx() as db:
        for r in calls:
            if r['state'] not in ['response','imported_failure']:raise ValueError('Unresolved parent evidence.')
            db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',tuple(r[k] for k in ['method','slot','request_hash','request','state','completion','reservation','input_bound','tokens','started','lease']))
            if r['state']=='response':
                broker.event(db,'import_response',method=r['method'],slot=r['slot'],request_hash=r['request_hash'],completion_sha256=object_hash(json.loads(r['completion'])))
            else:broker.event(db,'import_failure',method=r['method'],slot=r['slot'],request_hash=r['request_hash'])
        for r in memos:
            if r['state']!='done':raise ValueError('Unresolved parent local operation.')
            db.execute('INSERT INTO memos VALUES(?,?,?,?,?)',tuple(r[k] for k in ['method','key','request_hash','value','state']))
            broker.event(db,'memo',method=r['method'],key=r['key'],request_hash=r['request_hash'],value_sha256=object_hash(json.loads(r['value'])))
    for r in outcomes:
        broker.outcome(r['method'],r['key'],json.loads(r['value']))
        if r['score'] is not None:broker.score(r['method'],r['key'],json.loads(r['score']))
    completed={r['key'] for r in outcomes if r['method']=='todycomm'}
    row=next(r for r in packet['methods'] if r['method']=='todycomm')
    for key in row['selected_keys']:
        episode=parent/'todycomm/work/episodes'/object_hash(key)
        if key not in completed and episode.exists():
            shutil.copytree(episode,output/'todycomm/work/episodes'/episode.name)
    broker.verify();write(output/'prepared.json',dict(plan_id=packet['plan_id'],provider_calls_made=0,
       remaining={r['method']:r['remaining'] for r in packet['methods']},exact_replacement_slots=packet['failures']))
    return packet


def continue_paid_run(parent, output, *, workers=4):
    """Freeze a scheduling-only continuation of a stopped, fully drained paid run.

    No failed dispatch is replaced here. Existing held historical charges remain
    charged to the same cumulative budget; physical calls become the new baseline.
    """
    import sqlite3
    import time
    if type(workers) is not int or workers != 4:
        raise ValueError('This reviewed continuation uses four question workers per method.')
    parent,output=Path(parent).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh continuation output.')
    if list(parent.glob('*/writer.lock')) or (parent/'writer.lock').exists():
        raise ValueError('Parent writer lock remains; allow shutdown to drain before continuing.')
    old=json.loads((parent/'plan.json').read_text())
    ready=json.loads((parent/'prepared.json').read_text())
    if (object_hash({k:v for k,v in old.items() if k!='plan_id'})!=old['plan_id'] or
            ready.get('plan_id')!=old['plan_id'] or old.get('output_root')!=str(parent)):
        raise ValueError('Parent packet/ready/root binding mismatch.')
    for name,h in old['source'].items():
        if digest(parent/'source'/name)!=h:raise ValueError('Parent source capsule changed.')
        scientific=(name.startswith('src/methods/') or name in {
            'src/parallel_eval/adapters.py','src/method_protocol.py','src/method_backend.py',
            'src/openai_client.py','src/code_support.py','src/code_evaluator.py','src/evaluation.py',
            'src/final_cohort.py','src/final_test_sample.py'})
        if scientific and digest(ROOT/name)!=h:
            raise ValueError('Scientific/runtime contract changed; scheduling-only continuation refused: '+name)
    if old['python']!=platform.python_version() or any(importlib.metadata.version(n)!=v for n,v in old['versions'].items()):
        raise ValueError('Parent runtime dependencies changed.')
    output.mkdir(parents=True)
    evidence=output/'paid_parent';evidence.mkdir()
    original=sqlite3.connect(f'file:{parent}/controller.sqlite3?mode=ro',uri=True)
    copy=sqlite3.connect(evidence/'controller.sqlite3')
    try:original.backup(copy)
    finally:copy.close();original.close()
    shutil.copyfile(parent/'controller.identity.json',evidence/'controller.identity.json')
    if (parent/'evidence').exists():shutil.copytree(parent/'evidence',evidence/'evidence')
    snapshot=Broker(evidence);snapshot.verify()
    if snapshot.identity['plan_id']!=old['plan_id']:raise ValueError('Parent controller/plan mismatch.')
    with snapshot.read() as db:
        head=db.execute('SELECT id,sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone()
        parent_head=dict(head) if head else None
        initial_status={r['name']:dict(r) for r in db.execute('SELECT * FROM methods')}
        if json.loads(db.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0]):
            raise ValueError('Account-wide unsafe halt requires explicit investigation.')
        if db.execute('SELECT count(*) FROM calls WHERE state!="response"').fetchone()[0]:
            raise ValueError('Unresolved/failed paid call; no automatic replacement authorized.')
        latest=db.execute('SELECT max(started) FROM calls').fetchone()[0]
        if latest is not None and time.time()-latest<60:
            raise ValueError('Wait for the parent dispatch window to age out before preparing continuation.')
        counts={m:db.execute('SELECT count(*) FROM calls WHERE method=? AND started IS NOT NULL',(m,)).fetchone()[0] for m in METHODS}
        completed={m:db.execute('SELECT count(*) FROM outcomes WHERE method=?',(m,)).fetchone()[0] for m in METHODS}
        rows=[]
        for prior in old['methods']:
            method=prior['method'];state=initial_status[method]
            if check_native(method,prior['native_path'])!=prior['native']:
                raise ValueError('Native checkpoint/scientific plan changed.')
            items,_=selected_items(prior['native_path'])
            if [i['key'] for i in items]!=prior['selected_keys']:raise ValueError('Sample membership changed.')
            row=dict(prior,workers=workers,remaining=580-completed[method],
                     base_calls=state['base_calls']+counts[method],known=state['known'],held=state['held'])
            if row['budget']!=state['budget'] or row['cap']!=state['cap']:
                raise ValueError('Parent budget/call ceiling changed.')
            rows.append(row)
    packet={k:v for k,v in old.items() if k not in ['plan_id','source','parent_preparation','parent_snapshot']}
    packet.update(output_root=str(output),methods=rows,workers_per_method=workers,failures=[],
        historical_recovery_slots=old.get('historical_recovery_slots',old.get('failures',[])),
        parent_continuation=dict(path=str(parent),plan_id=old['plan_id'],event_head=parent_head,
            reason='operator_requested_four_workers_after_clean_drained_interruption',
            committed_new_responses=sum(counts.values()),new_replacement_allowance=0),
        parent_snapshot=dict(file='paid_parent/controller.sqlite3',sha256=digest(evidence/'controller.sqlite3'),
            receipts={str(f):digest(f) for f in parent.glob('*_approval.json')}),
        source={str(p.relative_to(ROOT)):digest(p) for p in source_files()},provider_calls_made=0)
    packet['plan_id']=object_hash(packet)
    write(output/'plan.json',packet)
    for file in source_files():
        dest=output/'source'/file.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    broker=Broker.create(output,dict(plan_id=packet['plan_id']),rows)
    with snapshot.read() as source,broker.tx() as target:
        for raw in source.execute('SELECT * FROM calls'):
            r=snapshot.export_call(raw)
            target.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (r['method'],r['slot'],r['request_hash'],r['request'],'response',r['completion'],0,0,0,None,None))
            broker.event(target,'import_response',method=r['method'],slot=r['slot'],request_hash=r['request_hash'],
                         completion_sha256=object_hash(json.loads(r['completion'])))
        for r in source.execute('SELECT * FROM memos'):
            if r['state']!='done':raise ValueError('Unresolved local/public tool operation.')
            target.execute('INSERT INTO memos VALUES(?,?,?,?,?)',tuple(r[k] for k in ['method','key','request_hash','value','state']))
            broker.event(target,'memo',method=r['method'],key=r['key'],request_hash=r['request_hash'],value_sha256=object_hash(json.loads(r['value'])))
        for r in source.execute('SELECT * FROM outcomes'):
            target.execute('INSERT INTO outcomes VALUES(?,?,?,?,?)',tuple(r[k] for k in ['method','key','value','sha256','score']))
            broker.event(target,'outcome',method=r['method'],key=r['key'],sha256=r['sha256'])
            if r['score'] is not None:broker.event(target,'score',method=r['method'],key=r['key'],sha256=object_hash(json.loads(r['score'])))
    episode_source=parent/'todycomm/work/episodes'
    if episode_source.exists():shutil.copytree(episode_source,output/'todycomm/work/episodes')
    # Verify the old run did not change while the scheduling handoff was built.
    live=sqlite3.connect(f'file:{parent}/controller.sqlite3?mode=ro',uri=True);live.row_factory=sqlite3.Row
    try:
        last=live.execute('SELECT id,sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone()
        if (dict(last) if last else None)!=parent_head or list(parent.glob('*/writer.lock')):
            raise ValueError('Parent changed or restarted during continuation preparation.')
    finally:live.close()
    broker.verify()
    write(output/'prepared.json',dict(plan_id=packet['plan_id'],provider_calls_made=0,
        remaining={r['method']:r['remaining'] for r in rows},exact_replacement_slots=[],workers_per_method=workers,
        reused_new_paid_responses=sum(counts.values())))
    return packet
