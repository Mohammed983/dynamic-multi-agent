"""Single-writer parallel final execution; no change to within-question semantics.

Every client belongs to one worker. Journal and budget/rate reservations share a
lock; network/tool execution releases it. Unsafe evidence blocks all new calls.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time

from ...arithmetic_data import object_hash
from ...paired_execution import publish, read_json, writer
from . import checkpoint, study
from .embeddings import Encoder
from .executor import execute
from .journal import Journal, InvalidGeneration
from .policy import Policy
from .upstream import Source


def atomic_head(path, value):
    fd, temp = tempfile.mkstemp(prefix='.head-', dir=path.parent)
    try:
        with os.fdopen(fd,'w') as handle:
            json.dump(value,handle,allow_nan=False)
            handle.flush();os.fsync(handle.fileno())
        os.replace(temp,path)
        directory=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
    finally:
        if os.path.exists(temp):os.unlink(temp)


class ParallelJournal(Journal):
    def __init__(self,root,plan,*,create=False,clock=time.time):
        self.lock=threading.Condition(threading.RLock())
        self.plan,self.clock=plan,clock
        self.halted=None
        self.total=None
        self.inflight_memos=set()
        self.head=Path(root)/'journal_head.json'
        self.allowed=set(plan['selected_keys'])
        self.tokenizer=None
        if 'tokenizer' in plan:
            from . import final
            spec=final.tokenizer_spec()
            if spec!=plan['tokenizer']:raise ValueError('Tokenizer differs from final plan.')
            os.environ['TIKTOKEN_CACHE_DIR']=spec['cache_dir']
            import tiktoken
            self.tokenizer=tiktoken.get_encoding(spec['encoding'])
        if not create and (not self.head.is_file() or not (Path(root)/'events.jsonl').is_file()
                           or not (Path(root)/'events.jsonl').stat().st_size):
            raise RuntimeError('Missing journal/head; never recreate final-test evidence on resume.')
        if create and (self.head.exists() or (Path(root)/'events.jsonl').exists()):
            raise ValueError('Use a fresh final journal.')
        super().__init__(root,plan['plan_id'],budget=plan['budget_nano_usd'],pricing=plan['generation']['pricing'],
            max_output_tokens=plan['generation']['max_output_tokens'],minimum_interval=0,max_calls=plan['nominal_calls'])
        self.total=super().accounting()
        expected=self.head_value()
        if not create and read_json(self.head)!=expected:
            raise RuntimeError('Final journal head mismatch; preserve evidence, no dispatch.')
        self.recent=deque()
        self.older_inflight={}
        self.by_question={}
        now=self.clock()
        for row in self.rows:
            self.owner(row['key'])
            if row['phase']!='evaluation':raise ValueError('Foreign phase in final-test journal.')
        for key,start in self.starts.items():
            owner=self.owner(key)
            self.by_question[owner]=self.by_question.get(owner,0)+1
            bound,reserve=self.bounds(start['messages'])
            if (start['input_bound']!=bound or start['reservation']!=reserve or
                    start['request_hash']!=object_hash(start['messages'])):
                raise ValueError('Final request/reservation evidence differs.')
            terminal=self.ends.get(key,{})
            # A committed local dispatch time is retained with the response.
            # Pending calls block resume; terminal time is a conservative fallback.
            when=terminal.get('metadata',{}).get('dispatch_started',datetime.fromisoformat(terminal.get('timestamp',start['timestamp'])).timestamp())
            tokens=self.rate_tokens(start['messages'])
            if start.get('rate_tokens')!=tokens:raise ValueError('Final token-rate reservation differs.')
            if when>now+1:raise RuntimeError('Journal timestamps are ahead of the current clock.')
            if now-when<60:self.recent.append((when,tokens,key))
            elif key not in self.ends:self.older_inflight[key]=tokens
        self.recent=deque(sorted(self.recent))
        self.last_start=max((datetime.fromisoformat(s['timestamp']).timestamp() for s in self.starts.values()),default=None)
        if (len(self.starts)>self.max_calls or any(n>plan['maximum_calls_per_question'] for n in self.by_question.values())
                or self.exposure()>self.budget):self.ceilings_exceeded=True
        else:self.ceilings_exceeded=False
        header=dict(plan_id=plan['plan_id'],selected_keys_sha256=object_hash(plan['selected_keys']),
                    scheduling=plan['scheduling'],source_sha256=plan['host_source_sha256'])
        if create:self.memo('execution/header',header,lambda:header)
        elif ('execution/header' not in self.artifacts or self.artifacts['execution/header']['value']!=header
              or self.artifacts['execution/header']['request_hash']!=object_hash(header)):
            raise ValueError('Final journal header differs.')

    def owner(self,key):
        if key=='execution/header':return None
        match=re.fullmatch(r'(.+)/(?:graph|result|score|decision|round/[1-3]/(?:agent/[0-4]|summary)|tool/[1-9][0-9]*)',key)
        if not match or match[1] not in self.allowed:raise ValueError('Unselected final question or operation.')
        return match[1]

    def head_value(self):
        return dict(plan_id=self.identity,events=len(self.rows),sha256=self.rows[-1]['sha256'] if self.rows else None)

    def _accept(self,row):
        super()._accept(row)
        if self.total is None:return
        totals=self.total[row['phase']];kind=row['event']
        if kind=='started':
            totals['physical_api_calls']+=1
            totals['unresolved_reservation_nano_usd']+=row['reservation']
        elif kind in {'returned','failed'}:
            cost=self.cost(row.get('usage'))
            if cost is not None:
                totals['unresolved_reservation_nano_usd']-=self.starts[row['key']]['reservation']
                totals['known_cost_nano_usd']+=cost
                for name in ('input_tokens','output_tokens','cached_input_tokens'):totals[name]+=row['usage'][name]
        elif kind=='tool_started':totals['tool_operations']+=1
        elif kind=='tool_returned':totals['tool_wall_seconds']+=row.get('wall_seconds',0.)

    def append(self,*args,**kwargs):
        with self.lock:
            try:
                row=super().append(*args,**kwargs)
                atomic_head(self.head,self.head_value())
                self.lock.notify_all()
                return row
            except BaseException:
                self.stop('journal_write_error')
                raise

    def accounting(self):
        with self.lock:return deepcopy(self.total) if self.total is not None else super().accounting()

    def exposure(self):
        return sum(x['known_cost_nano_usd']+x['unresolved_reservation_nano_usd'] for x in self.total.values())

    def stop(self,reason):
        with self.lock:
            self.halted=self.halted or reason
            self.lock.notify_all()

    def assert_recoverable(self):
        if (self.ceilings_exceeded or self.bound_exceeded or any(k not in self.ends or self.ends[k]['event']!='returned'
                or self.cost(self.ends[k].get('usage')) is None
                or self.ends[k].get('metadata',{}).get('returned_model')!=self.plan['generation']['model']
                or self.ends[k]['usage']['input_tokens']+self.max_output_tokens>self.starts[k]['rate_tokens']
                for k in self.starts) or any(k not in self.artifacts for k in self.tool_starts)):
            raise RuntimeError('Unresolved/failed/unsafe final evidence; no automatic retry or provider construction.')

    def guard(self):
        if self.halted:raise RuntimeError('Final dispatch halted: '+self.halted)
        if (self.root/'STOP_REQUESTED.json').exists():
            self.stop('operator_stop');raise RuntimeError('Operator stop marker present.')
        if self.deadline is not None and datetime.now(timezone.utc)>=self.deadline:
            self.stop('authorization_expired');raise RuntimeError('Final-test authorization expired.')

    def bounds(self,messages):
        if (not isinstance(messages,list) or not messages or any(set(m)!={'role','content'} or
                m['role'] not in {'system','user','assistant'} or not isinstance(m['content'],str) for m in messages)):
            raise ValueError('Invalid final message shape.')
        bound=sum(len(m['content'].encode('utf-8')) for m in messages)+1024
        if bound+self.max_output_tokens>128000:raise ValueError('Conservative context bound exceeded.')
        price=self.pricing
        return bound,bound*price['input_nano_usd_per_token']+self.max_output_tokens*price['output_nano_usd_per_token']

    def rate_tokens(self,messages):
        if self.tokenizer is None:return self.bounds(messages)[0]+self.max_output_tokens
        return self.max_output_tokens+256+sum(64+len(self.tokenizer.encode(m['role'],disallowed_special=()))+
            len(self.tokenizer.encode(m['content'],disallowed_special=())) for m in messages)

    def rate_delay(self,now,tokens):
        profile=self.plan['scheduling']
        if tokens>profile['reserved_tokens_per_minute']:raise RuntimeError('Single request exceeds token-rate allowance.')
        if self.last_start is not None and now<self.last_start:raise RuntimeError('Clock moved backwards; stop dispatch.')
        while self.recent and self.recent[0][0]<=now-60:
            _,n,key=self.recent.popleft()
            if key not in self.ends:self.older_inflight[key]=n
        self.older_inflight={k:n for k,n in self.older_inflight.items() if k not in self.ends}
        active=len(self.recent)+len(self.older_inflight)
        held=sum(n for _,n,_ in self.recent)+sum(self.older_inflight.values())
        gap=0 if self.last_start is None else max(0,profile['minimum_start_gap_seconds']-(now-self.last_start))
        if active>=profile['requests_per_minute'] or held+tokens>profile['reserved_tokens_per_minute']:
            return max(gap,self.recent[0][0]+60-now if self.recent else .1)
        return gap

    def safe_usage(self,metadata):
        try:
            usage=metadata.get('usage')
            self.cost(usage)
            return usage
        except (ValueError,TypeError,KeyError):return None

    def validate_response(self,row):
        if (self.cost(row.get('usage')) is None or self.bound_exceeded or
                row.get('metadata',{}).get('returned_model')!=self.plan['generation']['model'] or
                row.get('usage',{}).get('input_tokens',0)+self.max_output_tokens>self.starts[row['key']]['rate_tokens']):
            self.stop('usage_model_or_bound_error')
            raise RuntimeError('Unsafe usage/model/bound response; generation preserved.')

    def call(self,key,messages,backend,*,phase='evaluation'):
        owner=self.owner(key)
        try:
            if phase!='evaluation' or not (key.endswith('/decision') or '/round/' in key):
                raise ValueError('Invalid final call phase/slot.')
            bound,reserve=self.bounds(messages)
            tokens=self.rate_tokens(messages)
            request_hash=object_hash(messages)
            while True:
                with self.lock:
                    if key in self.starts:
                        start=self.starts[key];row=self.ends.get(key)
                        if start['request_hash']!=request_hash or start['phase']!=phase:raise ValueError('Replay request changed.')
                        if row is None or row['event']!='returned':raise RuntimeError('Unresolved call cannot be retried.')
                        break
                    if key in self.artifacts or key in self.tool_starts:raise ValueError('Call conflicts with artifact/tool.')
                    self.guard()
                    if (len(self.starts)>=self.max_calls or self.by_question.get(owner,0)>=self.plan['maximum_calls_per_question']
                            or self.exposure()+reserve>self.budget):raise RuntimeError('Final budget/call ceiling reached.')
                    if hasattr(backend,'prepare'):backend.prepare()
                    now=self.clock();delay=self.rate_delay(now,tokens)
                    if delay>0:
                        self.lock.wait(min(delay,.2));continue
                    self.append('started',phase,key,request_hash=request_hash,messages=messages,reservation=reserve,input_bound=bound,rate_tokens=tokens)
                    self.by_question[owner]=self.by_question.get(owner,0)+1
                    self.guard()
                    dispatch_started=self.clock()
                    self.last_start=dispatch_started;self.recent.append((dispatch_started,tokens,key))
                    row=None;break
            if row is None:
                try:
                    backend.last_response=None
                    response=backend.generate_messages(messages)
                    metadata=deepcopy(getattr(backend,'last_response',None) or {})
                    metadata['dispatch_started']=dispatch_started
                    if not isinstance(response.text,str):raise ValueError('Provider returned non-text content.')
                    with self.lock:
                        row=self.append('returned',phase,key,text=response.text,usage=self.safe_usage(metadata),metadata=metadata)
                        self.validate_response(row)
                except BaseException as exc:
                    with self.lock:
                        if key not in self.ends:
                            metadata=deepcopy(getattr(backend,'last_response',None) or {})
                            self.append('failed',phase,key,category='provider_or_response_error',usage=self.safe_usage(metadata))
                        self.stop('provider_error')
                    raise RuntimeError('Final provider operation failed; preserved without retry.') from None
            with self.lock:
                self.validate_response(row)
                meta=row['metadata']
                if meta.get('refusal') or meta.get('finish_reason')!='stop':
                    raise InvalidGeneration('Completed refusal/truncation/invalid finish; do not regenerate.')
                return row['text']
        except InvalidGeneration:raise
        except BaseException:
            self.stop('call_or_accounting_error');raise

    def memo(self,key,payload,calculate,*,phase='evaluation',operation='artifact'):
        self.owner(key);request_hash=object_hash(payload)
        with self.lock:
            if phase!='evaluation':raise ValueError('Foreign final artifact phase.')
            if key in self.artifacts:
                row=self.artifacts[key]
                if row['request_hash']!=request_hash or row['phase']!=phase or row['operation']!=operation:
                    self.stop('replay_mismatch');raise ValueError('Replay artifact/tool request changed.')
                return row['value']
            if key in self.starts or key in self.inflight_memos:raise ValueError('Duplicate concurrent operation.')
            if key in self.tool_starts:raise RuntimeError('Unresolved public tool; no automatic reexecution.')
            # Accepted results and offline scores may commit after dispatch stops.
            if not key.endswith(('/result','/score')):self.guard()
            self.inflight_memos.add(key)
            if operation=='tool':self.append('tool_started',phase,key,request_hash=request_hash,operation=operation)
        try:
            before=time.monotonic();value=calculate()
            with self.lock:
                self.append('tool_returned' if operation=='tool' else 'artifact',phase,key,
                    request_hash=request_hash,operation=operation,value=value,wall_seconds=time.monotonic()-before)
                self.inflight_memos.remove(key)
            return value
        except BaseException:
            self.stop('local_operation_error');raise


class LockedEncoder:
    def __init__(self,encoder):self.encoder,self.lock=encoder,threading.Lock()
    def encode(self,text):
        with self.lock:return self.encoder.encode(text)


def load_assets(plan):
    import torch
    torch.set_num_threads(plan['local_torch_threads'])
    from .tools import PublicTools
    models={};encoders={}
    for benchmark,binding in study.checkpoint_bindings(plan).items():
        model,manifest,state=checkpoint.load(binding['path'])
        models[benchmark]=(model,state)
        embed=manifest['provenance']['embedding']
        identity=object_hash(embed)
        if identity not in encoders:encoders[identity]=LockedEncoder(Encoder(plan['embedding_path'],embed['revision'],embed['files']))
        models[benchmark]+=(encoders[identity],)
    return models,Source(plan['upstream_path']),PublicTools(plan['tool_context'],plan['tool_image'])


def run(path,output,*,authorization_file=None,resume=False,backend_factory=None,scope='full'):
    from . import final
    plan,items,_=final.check(path)
    receipt=final.validate_receipt(plan,authorization_file)
    output=Path(output).resolve()
    if str(output)!=plan['run_output']:
        raise ValueError('Final receipt and plan bind one output root; no duplicate run elsewhere.')
    if output.exists() and not resume:raise ValueError('Existing final output requires explicit resume.')
    if resume and not output.exists():raise ValueError('Cannot resume a missing final output.')
    with writer(output):
        if plan.get('study')=='final_test_sample_580_v1' and scope!='full':
            raise ValueError('The 580-question G-Designer plan runs with scope full. Poster stays on the historical plan.')
        if scope not in {'full','poster'}:
            raise ValueError('G-Designer scope must be full or poster.')
        if plan.get('study')=='final_test_sample_580_v1':
            by_key={i['key']: i for i in items}
            items=[by_key[key] for key in plan['selected_keys']]
        if resume and output.exists() and (output/'execution.json').is_file():
            scope=read_json(output/'execution.json').get('scope','full')
        binding=dict(plan_id=plan['plan_id'],source_sha256=plan['host_source_sha256'],**({'scope':'poster'} if scope=='poster' else {}))
        if scope=='poster':
            from ...poster_subset import restrict
            items=restrict(items)
            if len(items)!=120:
                raise ValueError('G-Designer poster scope escaped the locked 120 questions.')
        if resume:
            if read_json(output/'execution.json')!=binding or read_json(output/'plan/manifest.json')!=plan:
                raise ValueError('Final output is bound to a different plan.')
        else:
            import shutil
            if any(p.name!='writer.lock' for p in output.iterdir()):raise ValueError('Use a fresh final output.')
            shutil.copytree(path,output/'plan');publish(output/'execution.json',binding)
        journal=ParallelJournal(output,plan,create=not resume)
        journal.deadline=datetime.fromisoformat(receipt['expires'])
        journal.assert_recoverable()
        pending=deque(i for i in items if i['key']+'/result' not in journal.artifacts)
        if not pending:return study.report(output)
        journal.guard()
        # Deployment and exact test partition checks precede provider construction.
        final.preflight(path)
        models,source,tools=load_assets(plan)
        if backend_factory is None:
            from ...openai_client import OpenAILLM
            backend_factory=lambda:OpenAILLM(api_key=os.environ.get('OPENAI_API_KEY',''),
                **{k:plan['generation'][k] for k in ('model','temperature','max_output_tokens','timeout')})
        tls=threading.local();clients=[];errors=[]
        class LazyBackend:
            model=plan['generation']['model']
            def __init__(self):self.client=None
            @property
            def last_response(self):return self.client.last_response if self.client is not None else None
            @last_response.setter
            def last_response(self,value):
                if self.client is not None:self.client.last_response=value
            def prepare(self):
                if self.client is None:
                    self.client=backend_factory()
                    with journal.lock:clients.append(self.client)
            def generate_messages(self,messages):
                self.prepare()
                return self.client.generate_messages(messages)
        def worker():
            tls.backend=LazyBackend()
            while True:
                with journal.lock:
                    if journal.halted or not pending:return
                    item=pending.popleft()
                try:
                    model,state,encoder=models[item['benchmark']]
                    public={k:item[k] for k in ('key','question','benchmark')}
                    result=execute(public,Policy(**plan['policy']),source,model,encoder,journal,tls.backend,
                                   tools=tools,temporal_logits=state['temporal_logits'])
                    journal.memo(item['key']+'/result',public,lambda:result)
                except BaseException as exc:
                    with journal.lock:errors.append(type(exc).__name__)
                    journal.stop('question_failed');return
        pool=ThreadPoolExecutor(max_workers=plan['scheduling']['workers'])
        try:
            futures=[pool.submit(worker) for _ in range(plan['scheduling']['workers'])]
            for future in futures:future.result()
        except BaseException:
            journal.stop('interruption');raise
        finally:
            pool.shutdown(wait=True,cancel_futures=True)
            for client in clients:client.close()
        if errors:raise RuntimeError('Final execution stopped; in-flight responses preserved. Inspect journal before explicit resume.')
        journal.assert_recoverable()
        final.check(path)
    return study.report(output)


def graph_preflight(path,output):
    """Run production graph construction on public final inputs, with no agent call."""
    from . import final
    plan,items,_=final.check(path)
    models,source,_=load_assets(plan)
    graphs=[]
    class GraphReady(Exception):pass
    class Probe:
        def memo(self,key,payload,calculate,**kwargs):
            if not key.endswith('/graph'):raise AssertionError('Only graph construction is permitted.')
            graph=calculate();graphs.append(dict(key=payload['item']['key'],graph_sha256=object_hash(graph)))
            raise GraphReady
        def call(self,*args,**kwargs):raise AssertionError('Graph preflight cannot generate answers.')
    for item in items:
        model,state,encoder=models[item['benchmark']]
        try:execute({k:item[k] for k in ('key','question','benchmark')},Policy(**plan['policy']),source,model,encoder,Probe(),None,
                    temporal_logits=state['temporal_logits'])
        except GraphReady:pass
    if len(graphs)!=len(items):raise ValueError('Incomplete public graph preflight.')
    result=dict(plan_id=plan['plan_id'],checked=len(graphs),graphs=graphs,provider_calls_made=0,
                final_test_outputs_generated=0,evaluation_references_accessed_by_graph=False)
    publish(output,result)
    return dict(plan_id=plan['plan_id'],checked=len(graphs),provider_calls_made=0,final_test_outputs_generated=0)
