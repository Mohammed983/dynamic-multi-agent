"""Native per-question algorithms over the shared continuation call interface."""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import threading
from types import SimpleNamespace

from ..arithmetic_data import object_hash
from ..method_protocol import MethodRequest, TaskView


class LockedEncoder:
    def __init__(self, encoder):
        self.encoder=encoder; self.lock=threading.RLock()
    def encode(self,*args,**kwargs):
        with self.lock:return self.encoder.encode(*args,**kwargs)
    def __getattr__(self,name):return getattr(self.encoder,name)


class LocalRNG:
    lock=threading.RLock()
    def __init__(self, seed):
        import torch
        self.state=torch.Generator().manual_seed(seed).get_state()
    @contextmanager
    def context(self):
        import torch
        with self.lock,torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.state)
            try:yield
            finally:self.state=torch.get_rng_state()


class Adapter:
    def __init__(self, method, plan_path, native, broker, work):
        import torch
        torch.set_num_threads(1)
        self.method,self.path,self.plan,self.broker,self.work=method,Path(plan_path),native,broker,Path(work)
        self.assets={}; self.load_lock=threading.RLock()
        if method=='dytopo':
            from ..methods.dytopo.encoder import MiniLMEncoder
            self.encoder=LockedEncoder(MiniLMEncoder(native['config']['encoder_path'],native['encoder']))
        elif method=='st_evo':
            import json
            from ..methods.st_evo import artifacts
            self.embeddings=json.loads((self.path/'embeddings.json').read_text())
            # Loading modules consumes global randomness; load before workers exist.
            for benchmark in native['checkpoint_hashes']:
                model,memory,_=artifacts.load_checkpoint(self.path/'checkpoints'/f'{benchmark}.pt',benchmark=benchmark)
                model.eval();self.assets[benchmark]=(model,memory)
        elif method=='g_designer':
            from ..methods.g_designer.final_execution import load_assets
            self.assets,self.source,self.tools=load_assets(native)
            self.tool_lock=threading.Lock()
        elif method=='agentprune':
            from ..methods.agentprune.config import Config,BENCHMARKS
            from ..methods.agentprune.artifacts import verified,read
            from ..methods.agentprune import study
            self.config=Config.from_dict(native['settings'])
            origin=verified(read(self.path/'origin/study.json'))
            self.assets={n:study.learned(self.path/'origin',n,origin,False) for n in BENCHMARKS}
        elif method=='todycomm':
            from ..methods.todycomm import all_six
            from ..methods.todycomm.encoder import MiniLMEncoder
            self.encoder=LockedEncoder(MiniLMEncoder(native['encoder_root']))
            self.assets=all_six._load_policies(native)

    def execute(self,item,call):
        method,p,b=self.method,self.plan,self.broker
        if method=='dytopo':
            from ..methods.dytopo.orchestrator import run_task
            from ..methods.dytopo.schemas import ProtocolError
            class Caller:
                def call(_,request):
                    result=call(f'{request.key}/round/{request.round}/{request.stage}/{request.agent}',
                                MethodRequest(tuple(request.messages)))
                    if result.refusal or result.finish_reason!='stop':raise ProtocolError('refused_filtered_or_truncated_response')
                    return result.text
                def local(_,key,n,stage,inputs,compute):
                    return b.memo(method,f'{key}/local/{n}/{stage}',inputs,compute)
                def checkpoint(_,key,n,record):
                    b.memo(method,f'{key}/checkpoint/{n}',record,lambda:record)
            caller=Caller();cfg=p['config']
            raw=run_task(TaskView.from_item(item),caller,self.encoder,
                         **{k:cfg[k] for k in ['rounds','threshold','max_in_degree','early_stop']},checkpoint=caller.checkpoint)
            return dict(prediction=raw['prediction'],invalid=raw['prediction'] is None,raw=raw)
        if method=='dysco':
            from ..methods.dysco.runner import execute
            from ..methods.dysco.policy import Policy
            from ..methods.dysco.parsing import ProtocolError
            try:raw=execute(TaskView.from_item(item),Policy(**p['policy']),call,code_contract=p.get('code_contract'))
            except ProtocolError as exc:raw=dict(prediction=None,status='invalid',reason=str(exc))
            return dict(prediction=raw['prediction'],invalid=raw['prediction'] is None,raw=raw)
        if method=='st_evo':
            import torch
            from ..methods.st_evo import artifacts,final_contract
            from ..methods.st_evo.runtime import execute,InvalidIntermediateResponse
            model,memory=self.assets[item['benchmark']]
            features,query=artifacts.vectors(self.embeddings,item)
            before=artifacts.tensor_fingerprint(model,memory)
            rng=LocalRNG(int(object_hash([p['seed'],item['key']])[:8],16))
            try:
                with torch.no_grad():
                    trajectory=execute(item,model,features,query,memory,
                        lambda suffix,request:call(f'final_test/{item["key"]}/{suffix}',request),
                        request_builder=final_contract.build_request,rng_context=rng.context)
                result=trajectory.final
                parsed=final_contract.parse_final(item,result.text,result.refusal,result.finish_reason)
                raw=dict(parsed=parsed,trace=trajectory.trace,uncertainty=trajectory.uncertainty,
                         agent_completion_tokens=trajectory.agent_completion_tokens)
            except InvalidIntermediateResponse as exc:
                parsed=dict(prediction=None,invalid=True,status='invalid_intermediate')
                raw=dict(parsed=parsed,terminal_slot=exc.slot)
            if before!=artifacts.tensor_fingerprint(model,memory):raise RuntimeError('ST-EVO model or memory mutated.')
            return dict(prediction=parsed['prediction'],invalid=parsed['invalid'],raw=raw)
        if method=='agentprune':
            from ..methods.agentprune.graph import Graph
            from ..methods.agentprune.executor import execute
            from ..evaluation import extract_for_format
            from ..code_support import parse_continuation
            last={}
            def generate(slot,prompt):
                result=call(slot,MethodRequest((dict(role='user',content=prompt),),top_logprobs=0))
                last[slot]=result
                return result.text
            graph=Graph(self.config.for_benchmark(item['benchmark'])).load(self.assets[item['benchmark']]['graph'])
            raw,_=execute(graph,item,generate,identity=f'evaluation/pruned/{item["key"]}',dense=False)
            result=last[f'evaluation/pruned/{item["key"]}/aggregate']
            invalid=result.refusal or result.finish_reason!='stop'
            if item['answer_format']=='code':
                parsed=parse_continuation(item['question'],raw['answer'])
                prediction=parsed.continuation if parsed.extraction_status=='extracted' and parsed.syntax_status=='valid' else None
            else:
                from ..methods.agentprune.study import extract_answer,extract_choice
                prediction=(extract_answer(raw['answer']) if item['answer_format']=='numeric' else
                    extract_choice(raw['answer'],option_labels=item['option_labels'],contract=self.config.answer_contract))
            return dict(prediction=None if invalid else prediction,invalid=invalid or prediction is None,raw=raw)
        if method=='g_designer':
            from ..methods.g_designer.executor import execute
            from ..methods.g_designer.policy import Policy
            from ..methods.g_designer.journal import InvalidGeneration
            from ..evaluation import extract_for_format
            from ..code_support import parse_continuation
            class Journal:
                def memo(_,key,payload,calculate,**kwargs):
                    # Tool intent is durable before local isolated execution.
                    return b.memo(method,key,payload,calculate)
                def call(_,key,messages,backend,**kwargs):
                    result=call(key,MethodRequest(tuple(messages),top_logprobs=0))
                    if result.refusal or result.finish_reason!='stop':raise InvalidGeneration('Completed invalid generation')
                    return result.text
            model,state,encoder=self.assets[item['benchmark']]
            def tools(*args):
                with self.tool_lock:return self.tools(*args)
            raw=execute({k:item[k] for k in ['key','question','benchmark']},Policy(**p['policy']),
                        self.source,model,encoder,Journal(),None,tools=tools,temporal_logits=state['temporal_logits'])
            if item['answer_format']=='code':
                parsed=parse_continuation(item['question'],raw['text'])
                prediction=parsed.continuation if parsed.extraction_status=='extracted' else None
            else:prediction=extract_for_format(raw['text'],item['answer_format'],option_labels=item['option_labels'])
            return dict(prediction=None if raw['invalid'] else prediction,invalid=raw['invalid'] or prediction is None,raw=raw)
        if method=='todycomm':
            from ..methods.todycomm.recovery import run_episode
            from ..methods.todycomm.schemas import Task,Settings
            from ..methods.todycomm.contracts import request,legacy_completion
            ask=call
            class Caller:
                root=self.work
                simulated=False
                ledger=SimpleNamespace(identity=p['plan_id'])
                authorized_plan=p
                authorization_check=staticmethod(ask.guard)
                def call(_,backend,prompt,*,context,max_output_tokens):
                    slot=f'{context["task_key"]}/round/{context["round"]}/agent/{context["agent"]}'
                    value=ask(slot,request(prompt));completion,metadata=legacy_completion(value)
                    return completion,metadata,slot
            controller=p['controller'];head=controller['support'][item['benchmark']]['policy_head']
            kwargs=dict(code_adaptation=controller['code_adaptation']) if item['answer_format']=='code' else {}
            raw=run_episode(Task.from_dict({k:item[k] for k in Task.__dataclass_fields__}),None,
                            self.assets[head],self.encoder,Caller(),settings=Settings(**controller['settings']),**kwargs)
            prediction=raw['final']['prediction']
            return dict(prediction=prediction,invalid=prediction is None,raw=raw)
        raise ValueError('Unknown method.')
