"""Explicitly funded six-process launch with plan-bound question workers."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

from ..arithmetic_data import ROOT,object_hash
from ..method_execution import writer
from ..method_protocol import MethodCompletion
from .broker import Broker,METHODS,MODEL,dumps
from .preparation import load,selected_items,write
from .adapters import Adapter


class Calls:
    def __init__(self,broker,row,receipt,stopped,*,factory=None):
        self.broker,self.row,self.receipt,self.stopped=broker,row,receipt,stopped
        self.method=row['method'];self.client=None;self.factory=factory
    def guard(self):
        if self.stopped.is_set() or (self.broker.root/'STOP').exists():raise RuntimeError('Operator/method stop requested.')
        r=json.loads(Path(self.receipt).read_text())
        if (r['plan_id']!=self.broker.identity['plan_id'] or r['output']!=str(self.broker.root.resolve()) or
                r['funding_confirmed'] is not True or
                (not self.broker.identity.get('purpose') and r.get('exact_replacements_confirmed') is not True) or
                datetime.now(timezone.utc)>=datetime.fromisoformat(r['expires_at'])):
            raise RuntimeError('Expired or mismatched parallel funding receipt.')
        slots=self.broker.identity.get('replacement_slots',[])
        if self.broker.identity.get('purpose') and (r.get('purpose')!=self.broker.identity['purpose'] or self.method not in r.get('methods',[]) or r.get('new_replacement_allowance')!=len(slots) or r.get('workers')!=4 or r.get('exact_slots',[])!=slots or (slots and r.get('exact_replacements_confirmed') is not True)):
            raise RuntimeError('Receipt purpose/method/worker scope mismatch.')
        if self.broker.identity.get('purpose'):
            initial=next(x for x in self.broker.identity['initial_methods'] if x['method']==self.method)
            if (r.get('model')!=MODEL or r.get('rpm')!=500 or r.get('reserved_tpm')!=200000 or
                r.get('budgets',{}).get(self.method)!=initial['budget'] or
                r.get('call_caps',{}).get(self.method)!=initial['cap']):
                raise RuntimeError('Receipt model/quota/accounting scope mismatch.')
        with self.broker.read() as db:
            global_halt=json.loads(db.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0])
            method_halt=db.execute('SELECT halt FROM methods WHERE name=?',(self.method,)).fetchone()[0]
        if global_halt or method_halt:raise RuntimeError('Controller admission is halted.')
        if datetime.now(timezone.utc).date().isoformat()>='2027-01-14':raise RuntimeError('Frozen model retirement guard.')
    def create(self):
        if self.factory:return self.factory()
        if os.environ.get('DMA_OFFLINE_VERIFY')=='1':raise RuntimeError('Provider construction is disabled during offline verification.')
        from dotenv import load_dotenv
        if self.broker.identity.get('purpose'):
            from .launch_support import load_key
            key=load_key(os.environ['DMA_KEY_FILE'])
        else:
            load_dotenv(ROOT/'.env');key=os.getenv('OPENAI_API_KEY')
        if self.method=='todycomm':
            from ..methods.todycomm.backend import OpenAIBackend
            return OpenAIBackend(api_key=key)
        if self.method=='st_evo':
            from ..method_backend import OpenAIMethodLLM
            cls=OpenAIMethodLLM
        elif self.method in ['dytopo','dysco']:
            import importlib
            cls=importlib.import_module(f'src.methods.{self.method}.execution').Backend
        else:
            from ..openai_client import OpenAILLM
            cls=OpenAILLM
        return cls(api_key=key,model=MODEL,max_output_tokens=2048,temperature=1.,timeout=60)
    def __call__(self,slot,request):
        from .preparation import slot_owner
        from ..runtime_timing.traces import recording,poll
        slot_owner(self.method,slot,set(self.row['selected_keys']))
        from .telemetry import context
        token=context.set(dict(context.get(),method=self.method,slot_hash=object_hash(slot),attempt_id=uuid.uuid4().hex))
        phase='cache';lease=None;invoking=False
        try:
            payload=asdict(request)
            with recording('storage'):
                cached=self.broker.cached(self.method,slot,payload)
            if cached is not None:
                from ..runtime_timing.traces import current
                if current.get() is not None:current.get().cached=True
                self.broker.log('cache_hit',method=self.method,slot_hash=object_hash(slot))
                return cached
            self.guard()
            bound=1024+sum(len(m['content'].encode()) for m in request.messages)
            context_limit=self.row['native'].get('max_context_tokens',self.row['native'].get('context_token_limit',128000))
            if bound+2048>context_limit:raise RuntimeError('Native context bound exceeded.')
            phase='client_setup'
            if self.client is None:
                with recording('client_setup'):self.client=self.create()
            phase='admission'
            while lease is None:
                lease=poll(lambda:self.broker.try_admit(self.method,slot,payload,bound,guard=self.guard))
                if lease is None:
                    with recording('admission'):time.sleep(getattr(self.broker.local,'delay',.5))
            self.guard()
            context.set(dict(context.get(),lease=lease))
            while not poll(lambda:self.broker.dispatch(self.method,slot,lease)):
                self.guard()
                with recording('admission'):time.sleep(.02)
            # Recheck after any lock wait, at the last point before the SDK. A
            # rejected marked lease stays conservatively held for explicit audit.
            self.guard()
            invoking=True;phase='provider'
            with recording('api',tokens=bound+2048,slot_hash=object_hash(slot),lease=lease,attempt_id=context.get()['attempt_id']) as api_span:
                if hasattr(self.client,'generate_request'):
                    result=self.client.generate_request(request)
                else:
                    value=self.client.generate_messages(list(request.messages));meta=self.client.last_response
                    result=MethodCompletion(value.text,meta.get('usage'),meta.get('returned_model'),meta.get('request_id'),
                        meta.get('finish_reason'),bool(meta.get('refusal')),None,value.latency)
                if api_span is not None:
                    api_span.update(usage=result.usage,provider_reported_seconds=result.latency,
                        request_id=result.request_id,finish_reason=result.finish_reason)
            phase='response_commit'
            with recording('storage'):self.broker.finish(self.method,slot,lease,result)
            self.broker.log('provider_duration',method=self.method,slot_hash=object_hash(slot),seconds=result.latency,request_id=result.request_id)
            return result
        except BaseException as exc:
            self.stopped.set()
            self.broker.log('call_error',method=self.method,slot_hash=object_hash(slot),phase=phase,
                error_type=type(exc).__name__,sqlite_code=getattr(exc,'sqlite_errorcode',None),sqlite_name=getattr(exc,'sqlite_errorname',None),http_status=getattr(exc,'status',None))
            if lease and not invoking:
                try:self.broker.cancel_admission(self.method,slot,lease)
                except Exception:pass  # A committed dispatch barrier keeps its hold.
            try:self.broker.halt(self.method,type(exc).__name__,global_stop=getattr(exc,'status',None)==429)
            except Exception as secondary:
                self.broker.log('halt_error',error_type=type(secondary).__name__,original_phase=phase)
            raise
        finally:context.reset(token)
    def close(self):
        if self.client:self.client.close()


def evaluator_config(method,p):
    return p['evaluator']['settings'] if method=='agentprune' else p['evaluator']


def score_all(broker,row,items,refs):
    """Evaluator-only reference access, after immutable outcome commitment."""
    from ..evaluation import exact_match,option_exact_match
    from ..humaneval_data import evaluator_tasks,read_lock
    from ..code_evaluator import ContainerEvaluator,evaluator_source_hash
    method,p=row['method'],row['native'];evaluator=None;tasks=None
    split=row.get('scoring_split','test')
    if split not in ('test','validation') or ((row.get('purpose')=='validation_timing')!=(split=='validation')):
        raise ValueError('Scoring purpose/split mismatch.')
    for item in items:
        with broker.read() as db:
            saved=db.execute('SELECT value,score FROM outcomes WHERE method=? AND key=?',(method,item['key'])).fetchone()
        if not saved or saved['score'] is not None:continue
        started=time.perf_counter();lease=broker.claim_score(method,item['key'])
        if lease is None:continue
        claim_seconds=time.perf_counter()-started;setup_seconds=0.;evaluation_started=time.perf_counter()
        try:
            value=json.loads(saved['value']);prediction=value['prediction'];ref=refs[item['key']];evaluation=None
            if item['answer_format']=='code' and not value['invalid'] and prediction is not None:
                if evaluator is None:
                    setup_started=time.perf_counter()
                    expected=p['evaluator']['source_sha256'] if method=='agentprune' else p['evaluator_source_sha256']
                    if evaluator_source_hash()!=expected:raise RuntimeError('Evaluator source changed.')
                    evaluator=ContainerEvaluator(evaluator_config(method,p))
                    prepared=(p['evaluator']['prepared_root'] if method=='agentprune' else p.get('humaneval_prepared',str(ROOT/'data/prepared/humaneval_v2')))
                    split=row.get('scoring_split','test')
                    if split not in ('test','validation'):raise ValueError('Invalid evaluation split.')
                    if (row.get('purpose')=='validation_timing')!=(split=='validation'):raise ValueError('Scoring purpose/split mismatch.')
                    tasks=evaluator_tasks(Path(prepared),split)
                    if set(tasks)!=set(read_lock()['split_membership'][split]):raise RuntimeError('Hidden-test membership mismatch.')
                    setup_seconds=time.perf_counter()-setup_started
                if tasks[ref]['prompt']!=item['question']:raise RuntimeError('Scorer public-prompt mismatch.')
                evaluation=evaluator.evaluate(tasks[ref],prediction)
                if evaluation['passed'] is None:raise RuntimeError('Scorer infrastructure failed; generation remains committed.')
                correct=bool(evaluation['passed'])
            elif item['answer_format']=='code':correct=False
            elif item['answer_format']=='numeric':correct=exact_match(prediction,ref)
            else:correct=option_exact_match(prediction,ref,option_labels=item['option_labels'])
            evaluation_seconds=time.perf_counter()-evaluation_started-setup_seconds;commit_started=time.perf_counter()
            broker.score(method,item['key'],dict(correct=bool(correct),evaluation=evaluation,outcome_sha256=object_hash(value)))
            broker.log('scoring',method=method,question_hash=object_hash(item['key']),seconds=time.perf_counter()-started,
                benchmark=item['benchmark'],split=row.get('scoring_split','test'),claim_seconds=claim_seconds,
                evaluator_setup_seconds=setup_seconds,evaluation_seconds=evaluation_seconds,
                score_commit_seconds=time.perf_counter()-commit_started,
                container_wall_seconds=evaluation.get('container_wall_seconds') if evaluation else None,
                program_execution_seconds=evaluation.get('execution_seconds') if evaluation else None)
        except BaseException as exc:
            broker.log('scoring_error',method=method,question_hash=object_hash(item['key']),
                error_type=type(exc).__name__,seconds=time.perf_counter()-started,generation_preserved=True)
            raise
        finally:
            broker.release_score(method,item['key'],lease)


def run_method(folder,method,receipt,*,adapter_factory=Adapter,call_factory=Calls,score=True):
    folder=Path(folder).resolve();packet=load(folder,historical=False)
    row=next(r for r in packet['methods'] if r['method']==method)
    from .observability import instrument_errors
    broker=instrument_errors(Broker(folder));items,refs=selected_items(row['native_path'])
    if packet.get('schema')==2:
        from ..runtime_timing.traces import instrument_broker
        broker=instrument_broker(broker)
    root=folder/method;root.mkdir(exist_ok=True)
    with writer(root):
        broker.verify(method=method)
        with broker.read() as db:old={r['key'] for r in db.execute('SELECT key FROM outcomes WHERE method=?',(method,))}
        pending=[i for i in items if i['key'] not in old]
        if pending:
            stopped=threading.Event();probe=call_factory(broker,row,receipt,stopped);probe.guard()
            # Local asset and evaluator deployment checks precede paid generation.
            from ..code_evaluator import preflight
            preflight(evaluator_config(method,row['native']))
            adapter=adapter_factory(method,row['native_path'],row['native'],broker,root/'work')
            if packet.get('schema')==2:
                from ..runtime_timing.traces import instrument
                adapter=instrument(adapter)
            errors=[];session=uuid.uuid4().hex
            def worker(item):
                if stopped.is_set():return
                from ..runtime_timing.traces import Recorder,current
                from .telemetry import context
                rec=Recorder(dict(item,phase='final_accuracy_observation'),method,session) if packet.get('schema')==2 else None
                rt=current.set(rec);ct=context.set(dict(method=method,question_hash=object_hash(item['key']),session=session))
                success=False;value=None
                calls=call_factory(broker,row,receipt,stopped)
                try:
                    public={k:item[k] for k in TaskFields}
                    value=adapter.execute(public,calls)
                    broker.outcome(method,item['key'],value);success=True
                    status=broker.status()[method]
                    print(f'{method}: {status["committed"]}/580 committed; known_usd={status["known"]/1e9:.6f}; held_usd={status["held"]/1e9:.6f}',flush=True)
                except BaseException as exc:
                    stopped.set();broker.log('worker_error',error_type=type(exc).__name__)
                    try:broker.halt(method,type(exc).__name__)
                    except Exception as secondary:broker.log('halt_error',error_type=type(secondary).__name__)
                    raise
                finally:
                    try:
                        calls.close()
                        if rec:
                            from .broker import durable_file
                            trace=rec.finish(complete=success,invalid=bool(value and value['invalid']))
                            trace['purpose']='parallel_accuracy_observation'
                            durable_file(root/'timing'/(object_hash(item['key'])+'_'+session+'.json'),(dumps(trace)+'\n').encode())
                    except BaseException as exc:
                        stopped.set()
                        broker.log('trace_preservation_error',error_type=type(exc).__name__)
                        try:broker.halt(method,type(exc).__name__)
                        except Exception as secondary:broker.log('halt_error',error_type=type(secondary).__name__)
                        raise
                    finally:
                        current.reset(rt);context.reset(ct)
            generation_started=time.time();generation_clock=time.perf_counter()
            broker.log('generation_started',method=method,session=session,pending=len(pending),started=generation_started)
            try:
                with ThreadPoolExecutor(max_workers=row['workers']) as pool:
                    futures=[pool.submit(worker,item) for item in pending]
                    try:
                        for future in as_completed(futures):
                            try:future.result()
                            except Exception as exc:errors.append(type(exc).__name__)
                    except BaseException:
                        stopped.set();broker.halt(method,'operator_interruption')
                        for future in futures:future.cancel()
                        raise
            finally:
                broker.log('generation_drained',method=method,session=session,started=generation_started,finished=time.time(),
                    seconds=time.perf_counter()-generation_clock,stopped=stopped.is_set())
            if score:
                scoring_clock=time.perf_counter();broker.log('scoring_started',method=method,session=session)
                try:score_all(broker,row,items,refs)
                finally:broker.log('scoring_drained',method=method,session=session,seconds=time.perf_counter()-scoring_clock)
            if errors:raise RuntimeError('Method stopped; inspect durable evidence. No automatic retry. '+','.join(sorted(set(errors))))
        elif score:score_all(broker,row,items,refs)
    return broker.status()[method]

TaskFields=('key','benchmark','question','answer_format','option_labels')


def authorize(folder,packet):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    receipt=Path(folder)/f'{stamp}_approval.json'
    value=dict(plan_id=packet['plan_id'],output=str(Path(folder).resolve()),funding_confirmed=True,
               exact_replacements_confirmed=True,exact_slots=packet['failures'],
               budgets={r['method']:r['budget'] for r in packet['methods']},issued_at=datetime.now(timezone.utc).isoformat(),
               expires_at=(datetime.now(timezone.utc)+timedelta(hours=72)).isoformat())
    if packet.get('schema')==2:
        value.update(purpose=packet['purpose'],methods=packet['active_methods'],workers=4,new_replacement_allowance=len(packet['failures']),model=MODEL,rpm=500,reserved_tpm=200000,
            call_caps={r['method']:r['cap'] for r in packet['methods']},source_sha256=object_hash(packet['source']))
    write(receipt,value);receipt.chmod(0o600);return receipt


def release_static_capacity(folder):
    """Only release after complete outcomes, no writer and no unresolved dispatches."""
    root=ROOT/'results/baselines_sample_580/static_sparse'
    if (root/'writer.lock').exists() or len(list((root/'outcomes').glob('*.json')))!=580:return False
    # Stream once when the completion condition is met; never inspect a live journal.
    states={};latest=0;previous=None
    path=root/'calls.jsonl'
    for line in path.open():
        r=json.loads(line)
        if not line.endswith('\n') or r.get('previous')!=previous or object_hash({k:v for k,v in r.items() if k!='sha256'})!=r.get('sha256'):
            raise RuntimeError('Static sparse journal invalid; retain its capacity reservation.')
        previous=r['sha256'];kind=r['event'];a=r['attempt']
        if kind=='reserved':states[a]='reserved'
        elif kind=='dispatched':states[a]='dispatched';latest=max(latest,r['time'])
        elif kind=='response':states[a]='response'
        elif kind=='failed':states[a]='failed'
        elif kind=='abandoned':states[a]='abandoned'
        else:raise RuntimeError('Unknown static sparse evidence.')
    if (root/'writer.lock').exists() or any(s not in ['response','abandoned'] for s in states.values()) or time.time()-latest<60:return False
    broker=Broker(folder)
    with broker.tx() as db:
        db.execute('UPDATE meta SET value=? WHERE key="pool"',(dumps([3000,1200000]),))
        broker.event(db,'static_sparse_drained',last_dispatch=latest,journal_sha256=previous)
    return True


def launch(folder,*,funding=False,replacements=False,key_file=None):
    if not funding:raise ValueError('Launch requires explicit funding confirmation.')
    folder=Path(folder).resolve();packet=load(folder)
    if packet.get('schema')!=2 or packet.get('purpose')!='final_accuracy_continuation':
        raise ValueError('Legacy launch retired; prepare a verified repaired continuation.')
    if packet['failures'] and not replacements:
        raise ValueError('Reviewed recovery requires --confirm-exact-failed-request-replacement.')
    broker=Broker(folder);broker.verify()
    if packet['failures']!=broker.identity.get('replacement_slots',[]):
        raise ValueError('Recovery slots differ from the controller identity.')
    if broker.schema!=2:raise ValueError('Historical controller is read-only; prepare a repaired continuation.')
    from dotenv import load_dotenv
    if packet.get('schema')==2:
        from .launch_support import load_key
        load_key(key_file or ROOT/'.env')
    else:load_dotenv(ROOT/'.env')
    if not os.getenv('OPENAI_API_KEY','').strip():raise ValueError('OPENAI_API_KEY missing from environment and project .env.')
    statuses=broker.status()
    if any(r['halt'] for r in statuses.values()):raise RuntimeError('Prior method failure needs explicit reviewed continuation.')
    with writer(folder/'supervisor'):
        from .launch_support import command_started
        launch_started=command_started(folder,'experiments.parallel_sample_580')
        receipt=authorize(folder,packet);children=[];handles=[];stop=threading.Event();windows={}
        def interrupted(signum,frame):
            if stop.is_set():return
            stop.set()
            print('Stopping admission; waiting for in-flight requests to commit. Please allow shutdown to finish.',flush=True)
            for _,child in children:
                if child.poll() is None:child.send_signal(signal.SIGINT)
        previous={s:signal.signal(s,interrupted) for s in [signal.SIGINT,signal.SIGTERM]}
        try:
            release_static_capacity(folder)
            for method in packet.get('active_methods',METHODS):
                handle=(folder/method/'run.log');handle.parent.mkdir(exist_ok=True)
                f=handle.open('a');handles.append(f)
                command=[sys.executable,'-u','-m','experiments.parallel_sample_580','worker',
                         '--output',str(folder),'--method',method,'--receipt',str(receipt)]
                if packet.get('schema')==2:
                    command=[sys.executable,'-u',str(folder/'source/experiments/frozen_launch.py'),'--output',str(folder),'--module','experiments.parallel_sample_580','--',*command[4:]]
                if key_file:command+=['--key-file',str(key_file)]
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                         HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                # Only the supervisor receives terminal Ctrl+C. It forwards one
                # interrupt so a second signal cannot tear down durable draining.
                started=time.time();child=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                windows[method]=dict(started=started,pid=child.pid)
                children.append((method,child));print(f'{method}: PID {child.pid}, log {handle}',flush=True)
            last=0;released=broker.pool()==[3000,1200000]
            while any(p.poll() is None for _,p in children):
                for method,child in children:
                    if child.poll() is not None:windows[method].setdefault('finished_observed',time.time())
                if stop.is_set():break
                if time.monotonic()-last>=60:
                    if not released:released=release_static_capacity(folder)
                    print(dumps(dict(pool=broker.pool(),methods=broker.status())),flush=True);last=time.monotonic()
                time.sleep(1)
            for method,p in children:
                p.wait();windows[method].setdefault('finished_observed',time.time());windows[method]['exit_code']=p.returncode
            result={m:p.returncode for m,p in children};print(dumps(result),flush=True)
            write(folder/f'launch_{receipt.stem}_result.json',result)
            write(folder/f'launch_{receipt.stem}_timing.json',dict(started=launch_started,finished=time.time(),elapsed_seconds=time.time()-launch_started,interrupted=stop.is_set(),methods=[m for m,_ in children],method_windows=windows))
            return int(stop.is_set() or any(code!=0 for code in result.values()))
        finally:
            for _,p in children:
                if p.poll() is None:p.send_signal(signal.SIGINT)
            for _,p in children:
                if p.poll() is None:p.wait()
            for f in handles:f.close()
            for s,h in previous.items():signal.signal(s,h)
