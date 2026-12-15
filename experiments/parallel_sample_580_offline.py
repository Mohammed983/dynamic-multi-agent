"""Offline verification entry point: blocks provider network and removes API keys."""
import argparse
import json
import os
from pathlib import Path
import socket


def disable_network():
    os.environ.pop('OPENAI_API_KEY',None)
    os.environ['DMA_OFFLINE_VERIFY']='1'
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    def blocked(*a,**k):raise AssertionError('Offline verification attempted Python network access')
    socket.socket.connect=blocked;socket.create_connection=blocked;socket.getaddrinfo=blocked


def deployment():
    from src.parallel_eval.preparation import native_plan,check_native
    from src.parallel_eval.runner import evaluator_config
    from src.arithmetic_data import object_hash
    from src.code_evaluator import ContainerEvaluator
    configurations={}
    for method in ['dytopo','st_evo','agentprune','g_designer','dysco','todycomm']:
        p=check_native(method,native_plan(method));cfg=evaluator_config(method,p)
        configurations[object_hash(cfg)]=cfg
    for cfg in configurations.values():
        evaluator=ContainerEvaluator(cfg)
        toy=dict(task_id='ParallelOffline/add',prompt='def add(a, b):\n    """Return the sum."""\n',entry_point='add',
                 test='def check(candidate):\n    assert candidate(2, 3) == 5\n')
        if evaluator.evaluate(toy,'    return a + b\n')['passed'] is not True:raise RuntimeError('Isolated toy evaluator failed.')
    from src.methods.g_designer.tools import PublicTools
    p=check_native('g_designer',native_plan('g_designer'))
    tools=PublicTools(p['tool_context'],p['tool_image'])
    value=tools('arithmetic','answer = 2 + 3',[])
    if str(value['answer']).strip()!='5':raise RuntimeError('Isolated public arithmetic toy failed.')
    result=dict(isolated_evaluator_configurations=len(configurations),toy_passed=True,
        public_tool_toy_passed=True,provider_calls=0,final_task_programs_executed=0)
    print(json.dumps(result),flush=True)
    return result



def replay(folder):
    """Rebuild actual partial questions from paid responses without a provider."""
    import shutil
    import tempfile
    from src.parallel_eval.preparation import load,selected_items
    from src.parallel_eval.broker import Broker
    from src.parallel_eval.adapters import Adapter
    from src.arithmetic_data import object_hash
    packet=load(folder);broker=Broker(folder);broker.verify();report={}
    class NeedsNewCall(Exception):pass
    for method in ['st_evo','todycomm']:
        row=next(r for r in packet['methods'] if r['method']==method)
        items,_=selected_items(row['native_path']);done=broker.outcomes(method)
        pending=next(i for i in items if i['key'] not in done)
        count=[0]
        class Replay:
            guard=staticmethod(lambda:None)
            def __call__(self,slot,request):
                from dataclasses import asdict
                cached=broker.cached(method,slot,asdict(request))
                if cached is None:raise NeedsNewCall()
                count[0]+=1
                return cached
        with tempfile.TemporaryDirectory(prefix='parallel-paid-replay-') as directory:
            work=Path(directory)
            if method=='todycomm':
                initial=Path(folder)/method/'work/episodes'/object_hash(pending['key'])/'state_0000.json'
                target=work/'episodes'/object_hash(pending['key'])/'state_0000.json'
                target.parent.mkdir(parents=True);shutil.copyfile(initial,target)
            adapter=Adapter(method,row['native_path'],row['native'],broker,work)
            try:adapter.execute({k:pending[k] for k in ['key','benchmark','question','answer_format','option_labels']},Replay())
            except NeedsNewCall:pass
            else:raise RuntimeError('Expected replay to stop at the exact historical failed request.')
        report[method]=dict(committed_responses_replayed=count[0],stopped_before_new_provider_call=True)
    print(json.dumps(dict(replay=report,provider_calls=0,final_task_programs_executed=0)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','check','test','deployment','replay','continue-4','audit-parent','audit-work','audit-prefixes','soak','continue-repaired','replay-pending','reconcile-inbox','status','score','audit-completion'])
    p.add_argument('--output',type=Path)
    p.add_argument('--parent',type=Path,default=Path('results/parallel_sample_580_4_workers_20261211_v1'))
    p.add_argument('--parent-audit',type=Path)
    p.add_argument('--repair-verification',type=Path)
    p.add_argument('--report',type=Path)
    p.add_argument('--junit-report',type=Path)
    p.add_argument('--fixture-parent',type=Path)
    p.add_argument('--methods',nargs='+',default=['dytopo','g_designer','dysco','todycomm'])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--processes',type=int,default=6)
    p.add_argument('--seconds',type=int,default=7200)
    p.add_argument('--seed-history-calls',type=int,default=110000)
    p.add_argument('--minimum-new-responses',type=int,default=20000)
    p.add_argument('--concurrent-scoring',action='store_true')
    p.add_argument('--fault-matrix',choices=['full','none'],default='full')
    args=p.parse_args();disable_network()
    if args.command in ('prepare','continue-4','replay'):
        p.error('Legacy preparation/replay is retired; use audit-parent, continue-repaired and replay-pending.')
    from src.parallel_eval.preparation import DEFAULT,load
    if args.command=='audit-parent':
        from src.parallel_eval.recovery import audit_parent
        audit_parent(args.parent,args.output)
    elif args.command=='audit-work':
        from src.parallel_eval.recovery import audit_work
        audit_work(args.parent_audit)
    elif args.command=='audit-prefixes':
        from src.parallel_eval.recovery import audit_prefixes
        audit_prefixes(args.parent_audit,args.report)
    elif args.command=='soak':
        from src.parallel_eval.soak import run
        report=run(args.parent_audit,args.output,processes=args.processes,workers=args.workers,
            seconds=args.seconds,seed_history_calls=args.seed_history_calls,minimum_new_responses=args.minimum_new_responses,
            concurrent_scoring=args.concurrent_scoring,fault_matrix=args.fault_matrix,fixture_parent=args.fixture_parent)
        print(json.dumps(report,indent=2));return int(not report['passed'])
    elif args.command=='continue-repaired':
        from src.parallel_eval.recovery import continue_repaired
        continue_repaired(args.parent,args.output,args.parent_audit,args.repair_verification,methods=args.methods,workers=args.workers)
    elif args.command=='replay-pending':
        from src.parallel_eval.recovery import replay_pending
        replay_pending(args.output,args.report)
    elif args.command=='reconcile-inbox':
        from src.parallel_eval.maintenance import reconcile_saved
        result=reconcile_saved(args.output)
        if args.report:
            from src.parallel_eval.preparation import write
            write(args.report,result)
        print(json.dumps(result,indent=2))
    elif args.command=='status':
        from src.parallel_eval.broker import Broker
        print(json.dumps(Broker(args.output).status(),indent=2))
    elif args.command=='score':
        from src.parallel_eval.broker import Broker
        from src.parallel_eval.runner import score_all
        from src.parallel_eval.preparation import selected_items
        packet=load(args.output);broker=Broker(args.output);broker.verify()
        from src.parallel_eval.scoring import recover_dead_scorers
        recover_dead_scorers(broker)
        for row in packet['methods']:
            items,refs=selected_items(row['native_path']);score_all(broker,row,items,refs)
    elif args.command=='audit-completion':
        from src.parallel_eval.recovery import audit_completion
        audit_completion(args.output,args.report)
    elif args.command=='check':
        from src.parallel_eval.broker import Broker
        folder=args.output or DEFAULT;load(folder);Broker(folder).verify()
        print(json.dumps(dict(checked=True,provider_calls=0)),flush=True)
    elif args.command=='deployment':
        result=deployment()
        if args.report:
            from src.parallel_eval.preparation import write
            write(args.report,result)
    else:
        import pytest
        test_args=['-q','--basetemp=/private/tmp/parallel_sample_580_offline_tests','--tb=short',
            'tests/test_parallel_sample.py','tests/test_parallel_repair.py','tests/test_parallel_recovery_lifecycle.py','tests/test_st_evo_core.py','tests/test_st_evo_execution.py',
            'tests/test_st_evo_final.py','tests/test_st_evo_official.py','tests/test_dytopo_protocol.py',
            'tests/test_agentprune_answers.py','tests/test_todycomm_parallel.py','tests/test_dysco_humaneval.py',
            'tests/test_g_designer_parallel.py','tests/test_runtime_timing.py','tests/test_parallel_bulk_evidence.py']
        if args.junit_report:test_args.append('--junitxml='+str(args.junit_report))
        return pytest.main(test_args)
    return 0

if __name__=='__main__':raise SystemExit(main())
