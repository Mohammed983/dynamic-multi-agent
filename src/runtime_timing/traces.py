"""Exclusive service trajectories and separately retained queue/lock observations."""
from contextlib import contextmanager
import contextvars
import threading
import time
import uuid

current=contextvars.ContextVar('timing_question',default=None)
OBSERVED={'admission','admission_poll','lock_wait','db_wait','cache_hit'}


class Recorder:
    def __init__(self,item,method,session):
        self.item=item;self.method=method;self.session=session
        self.utc=time.time();self.start=time.perf_counter();self.spans=[];self.stack=[];self.cached=False

    @contextmanager
    def measure(self,kind,**fields):
        span=dict(kind=kind,start=time.perf_counter(),depth=len(self.stack),span_id=uuid.uuid4().hex,
            parent_span_id=self.stack[-1]['span_id'] if self.stack else None,**fields)
        self.stack.append(span)
        try:yield span
        finally:
            span['end']=time.perf_counter();self.stack.pop();self.spans.append(span)

    def interval(self,kind,start,end,depth,**fields):
        self.spans.append(dict(kind=kind,start=start,end=end,depth=depth,span_id=uuid.uuid4().hex,
            parent_span_id=self.stack[-1]['span_id'] if self.stack else None,**fields))

    def finish(self,*,complete,invalid=False,cached=False):
        end=time.perf_counter();building=time.perf_counter()
        boundaries=sorted({self.start,end,*[s[k] for s in self.spans for k in ('start','end')]})
        steps=[];exclusive_waits=[]
        for left,right in zip(boundaries,boundaries[1:]):
            if right<=left:continue
            active=[s for s in self.spans if s['start']<=left and s['end']>=right]
            # A denied admission poll or quota/lock wait is observational work.
            # Its nested SQL spans are retained, but waits are re-created by the
            # estimator rather than added to service duration a second time.
            observed_active=[s for s in active if s['kind'] in OBSERVED]
            if observed_active:
                leaf=max(observed_active,key=lambda s:s['depth'])
                exclusive_waits.append(dict(kind=leaf['kind'],seconds=right-left))
                continue
            leaf=max(active,key=lambda s:s['depth']) if active else None
            fields={k:v for k,v in leaf.items() if k not in ('start','end','depth')} if leaf else dict(kind='local')
            if steps and {k:v for k,v in steps[-1].items() if k!='seconds'}==fields:
                steps[-1]['seconds']+=right-left
            else:steps.append(dict(**fields,seconds=right-left))
        observed=[dict(**{k:v for k,v in s.items() if k not in ('start','end','depth')},seconds=s['end']-s['start'])
                  for s in self.spans if s['kind'] in OBSERVED]
        overhead=time.perf_counter()-building
        steps.append(dict(kind='telemetry',seconds=overhead))
        return dict(schema=1,method=self.method,key=self.item['key'],benchmark=self.item['benchmark'],
            phase=self.item.get('phase','measured'),stratum=self.item.get('stratum',0),
            stratum_weight=self.item.get('stratum_weight',1.),sample_order=self.item.get('order',0),session=self.session,
            seconds=end-self.start+overhead,started_utc=self.utc,finished_utc=time.time(),
            started_monotonic=self.start,finished_monotonic=end+overhead,
            complete=complete,invalid=invalid,cached=cached or self.cached,steps=steps,observed_waits=observed,exclusive_observed_waits=exclusive_waits,
            raw_spans=[dict(s,seconds=s['end']-s['start']) for s in self.spans])


@contextmanager
def recording(kind,**fields):
    recorder=current.get()
    if recorder:
        with recorder.measure(kind,**fields) as span:yield span
    else:yield None


def poll(function):
    # Successful admission/dispatch SQL is service. Denied polls remain observed;
    # their work overlaps the quota interval, which the simulator recomputes.
    with recording('admission_poll') as span:result=function()
    if result and span is not None:span['kind']='storage'
    return result


def instrument_broker(broker):
    if getattr(broker,'timing_instrumented',False):return broker
    original=broker.tx;original_read=broker.read;original_log=broker.log;captures=threading.local()
    def capture_log(operation,**fields):
        stack=getattr(captures,'stack',[])
        if operation=='db_transaction' and stack:stack[-1].update(fields)
        original_log(operation,**fields)
    broker.log=capture_log
    @contextmanager
    def transaction(operation='write'):
        recorder=current.get();start=time.perf_counter();entered=None;depth=len(recorder.stack)+1 if recorder else 0
        capture={};captures.stack=getattr(captures,'stack',[])+[capture]
        try:
            with original(operation) as db:
                entered=time.perf_counter();yield db
        finally:
            end=time.perf_counter();captures.stack.pop()
            if recorder:
                wait_start=max(start,(entered or end)-capture.get('lock_seconds',(entered or end)-start))
                recorder.interval('db_setup',start,wait_start,depth,sql_operation=operation)
                recorder.interval('db_wait',wait_start,entered or end,depth,sql_operation=operation)
                if entered is not None:recorder.interval('db',entered,end,depth,resource='db',sql_operation=operation)
    @contextmanager
    def read():
        with recording('db_read',connection_mode='read_only'):
            with original_read() as db:yield db
    broker.tx=transaction;broker.read=read;broker.timing_instrumented=True
    return broker


class TimedLock:
    def __init__(self,lock,resource):self.lock,self.resource=lock,resource;self.local=threading.local()
    def __enter__(self):
        with recording('lock_wait',resource=self.resource):self.lock.acquire()
        self.local.start=time.perf_counter();return self
    def __exit__(self,*args):
        end=time.perf_counter();recorder=current.get()
        if recorder and self.resource=='rng':
            recorder.interval('rng_compute',self.local.start,end,len(recorder.stack)+1,resource='rng')
        self.lock.release()


class Proxy:
    def __init__(self,value,kind):self.value,self.kind=value,kind
    def __getattr__(self,name):return getattr(self.value,name)
    def encode(self,*args,**kwargs):
        with recording(self.kind,resource='encoder'):return self.value.encode(*args,**kwargs)
    def __call__(self,*args,**kwargs):
        with recording(self.kind,resource='encoder' if self.kind=='encoder' else 'tool'):return self.value(*args,**kwargs)


def instrument(adapter):
    """Wrap existing operations/locks without changing method/RNG/request bytes."""
    def encoder_proxy(encoder):
        if hasattr(encoder,'lock') and hasattr(encoder,'encoder'):
            if not isinstance(encoder.lock,TimedLock):encoder.lock=TimedLock(encoder.lock,'encoder')
            if not isinstance(encoder.encoder,Proxy):encoder.encoder=Proxy(encoder.encoder,'encoder')
            return encoder
        return encoder if isinstance(encoder,Proxy) else Proxy(encoder,'encoder')
    if hasattr(adapter,'encoder'):
        adapter.encoder=encoder_proxy(adapter.encoder)
    if hasattr(adapter,'tools'):adapter.tools=Proxy(adapter.tools,'tool')
    if hasattr(adapter,'tool_lock'):adapter.tool_lock=TimedLock(adapter.tool_lock,'tool')
    if getattr(adapter,'method',None)=='st_evo':
        from ..parallel_eval.adapters import LocalRNG
        if not isinstance(LocalRNG.lock,TimedLock):LocalRNG.lock=TimedLock(LocalRNG.lock,'rng')
    if getattr(adapter,'method',None)=='g_designer':
        for key,asset in list(adapter.assets.items()):
            model,state,encoder=asset;adapter.assets[key]=(model,state,encoder_proxy(encoder))
    return adapter
