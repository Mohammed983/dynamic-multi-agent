"""Final-test execution, offline scoring and reports; preparation is not funding."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import shutil
import time
import uuid

from ...arithmetic_data import ROOT, digest, object_hash
from ...evaluation import exact_match, option_exact_match
from ...method_protocol import TaskView
from ...paired_execution import publish, read_json, writer, ensure_journal
from . import VARIANT, prompts
from .execution import Backend, artifact
from .final_execution import Coordinator
from .final_plan import STUDY, prepare, check, summary
from .parsing import ProtocolError
from .policy import Policy
from .runner import SUPPORTED, execute
from .code import support


def authorize(path, output, *, funding_confirmed=False):
    m,_,_ = check(path)
    if funding_confirmed is not True:
        raise ValueError('Separate final-test funding confirmation required.')
    output = Path(output)
    if not output.name.endswith('_approval.json'):
        raise ValueError('Use a private filename ending in _approval.json.')
    now = datetime.now(timezone.utc)
    row = dict(schema=1,method='dysco',stage='final_test',study=STUDY,plan_id=m['plan_id'],
               model=m['generation']['model'],budget_nano_usd=m['budget_nano_usd'],
               maximum_calls=m['maximum_calls'],funding_confirmed=True,
               created_at=now.isoformat(),expires_at=(now+timedelta(hours=1)).isoformat())
    publish(output,row)
    output.chmod(0o600)
    return row


def _authorization(path,m):
    if path is None:
        raise ValueError('Separate final-test authorization required before live dispatch.')
    row = read_json(path)
    expected = dict(schema=1,method='dysco',stage='final_test',study=STUDY,plan_id=m['plan_id'],
                    model=m['generation']['model'],budget_nano_usd=m['budget_nano_usd'],
                    maximum_calls=m['maximum_calls'],funding_confirmed=True)
    if set(row) != {*expected,'created_at','expires_at'} or any(row[k] != v or type(row[k]) is not type(v) for k,v in expected.items()):
        raise ValueError('Final-test receipt mismatch; development approvals are invalid here.')
    created,expires = datetime.fromisoformat(row['created_at']),datetime.fromisoformat(row['expires_at'])
    if (created.tzinfo is None or expires.tzinfo is None or not created <= datetime.now(timezone.utc) < expires or
            not timedelta(0) < expires-created <= timedelta(hours=1)):
        raise ValueError('Expired/invalid final-test authorization; refresh before starting a new session.')


def _binding(root,m,simulated=None,fixture_keys=None):
    row = read_json(Path(root)/'execution.json')
    if (set(row) - {'scope'} != {'schema','study','variant','plan_id','simulated','fixture_keys'} or row.get('scope','full') not in {'full','poster'} or row['schema'] != 2 or
            row['study'] != STUDY or row['variant'] != VARIANT or row['plan_id'] != m['plan_id'] or
            type(row['simulated']) is not bool or (simulated is not None and row['simulated'] != simulated) or
            (not row['simulated'] and row['fixture_keys'] != []) or
            (fixture_keys is not None and row['fixture_keys'] != fixture_keys)):
        raise ValueError('Final execution binding mismatch.')
    return row


def _backend(m):
    from .study import _key
    if datetime.now(timezone.utc).date() >= date(2027,1,14):
        raise ValueError('Exact model shutdown guard reached; no fallback.')
    cfg = m['generation']
    return Backend(api_key=_key(),**{k:cfg[k] for k in ('model','temperature','max_output_tokens','timeout')})


def run(path, output, *, authorization_file=None, resume=False, fixture_factory=None, fixture_keys=None, scope='full'):
    m,items,_ = check(path)
    output,path = Path(output).resolve(),Path(path).resolve()
    if (output == path or output in path.parents or path in output.parents) and not (resume and path == output/'plan'):
        raise ValueError('Plan and run paths must be separate and non-nested.')
    simulated = fixture_factory is not None
    fixture_keys = list(fixture_keys or [])
    if m.get('membership')=='final_test_sample_580_v1' and scope!='full':
        raise ValueError('The 580-question DySCo plan runs with scope full. Poster stays on the historical plan.')
    if scope not in {'full','poster'}:
        raise ValueError('DySCo scope must be full or poster.')
    if output.exists() and (output/'execution.json').is_file():
        saved = read_json(output/'execution.json').get('scope','full')
        if saved != scope:
            raise ValueError('Existing DySCo run scope differs. Refusing to expand it.')
        scope = saved
    if fixture_keys and (not simulated or len(fixture_keys) != len(set(fixture_keys)) or not set(fixture_keys) <= {i['key'] for i in items}):
        raise ValueError('Subset execution is permitted only for explicit offline fixtures.')
    if scope == 'poster':
        from ...poster_subset import restrict
        targets = restrict(items)
        if len(targets) != 120:
            raise ValueError('DySCo poster scope escaped the locked 120 questions.')
    else:
        targets = [i for i in items if not fixture_keys or i['key'] in fixture_keys]
    if output.exists():
        if not resume:
            raise ValueError('Existing final run requires explicit resume.')
        _binding(output,m,simulated,fixture_keys)
        if not (output/'calls.jsonl').is_file():
            raise ValueError('Final call journal is missing; preserve evidence, do not recreate it on resume.')
        if check(output/'plan')[0] != m:
            raise ValueError('Saved final plan differs.')
    elif resume:
        raise ValueError('Cannot resume a missing final run.')
    pending = [i for i in targets if artifact(output,'results',i['key'],m['plan_id']) is None]
    if pending and not simulated:
        _authorization(authorization_file,m)
    with writer(output):
        if not (output/'execution.json').exists():
            shutil.copytree(path,output/'plan')
            binding=dict(schema=2,study=STUDY,variant=VARIANT,
                    plan_id=m['plan_id'],simulated=simulated,fixture_keys=fixture_keys)
            if scope=='poster':
                binding['scope']='poster'
            publish(output/'execution.json',binding)
            ensure_journal(output/'calls.jsonl')
        _binding(output,m,simulated,fixture_keys)
        coordinator = Coordinator(output,m,simulated=simulated)
        _outcomes(output,m,items,coordinator.state)
        if not pending:
            _score_locked(output,m,items)
            return report(output)
        policy = Policy(**m['policy'])
        session,started = uuid.uuid4().hex,time.time()
        artifact(output,'sessions',session,m['plan_id'],dict(started_at=started,simulated=simulated,stage='final_test'))
        # Authorization is for this whole frozen session. Expiry gates session
        # entry/resume, not individual questions in a potentially long workload.
        def worker(item):
            task,holder = TaskView.from_item(item),[]
            def factory():
                backend = fixture_factory() if simulated else _backend(m)
                if simulated and getattr(backend,'simulated',None) is not True:
                    raise ValueError('Fixture backend must explicitly declare simulated=True.')
                return backend
            try:
                try:
                    result = execute(task,policy,lambda slot,request:coordinator.call(slot,request,factory,holder),
                        checkpoint=lambda key,n,value:artifact(output,'rounds',[key,n],m['plan_id'],value),code_contract=m.get('code_contract'))
                except ProtocolError as exc:
                    # This is the frozen final policy, not a repair or retry.
                    result = dict(variant=VARIANT,key=task.key,status='invalid',prediction=None,
                                  reason=str(exc),completed_rounds=None,trace=[])
                with coordinator.lock:
                    result['call_slots'] = sorted(coordinator.slots[task.key])
                    artifact(output,'results',task.key,m['plan_id'],result)
                return result['status']
            except BaseException:
                coordinator.stop('worker_error')
                raise
            finally:
                if holder and hasattr(holder[0],'close'):
                    holder[0].close()
        errors = []
        try:
            for item in pending:
                if item['benchmark'] not in support(m):
                    worker(item)  # Unsupported rows never construct a client.
            supported = [i for i in pending if i['benchmark'] in support(m)]
            with ThreadPoolExecutor(max_workers=m['scheduling']['workers']) as pool:
                futures = {pool.submit(worker,item):item['key'] for item in supported}
                try:
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception as exc:
                            errors.append(dict(key=futures[future],category=type(exc).__name__))
                except BaseException:
                    coordinator.stop('operator_interruption')
                    for future in futures:
                        future.cancel()
                    raise
        finally:
            artifact(output,'session_ends',session,m['plan_id'],dict(ended_at=time.time(),elapsed_seconds=time.time()-started,
                     halt_reason=coordinator.halted,errors=errors))
            _score_locked(output,m,items)
        if errors:
            raise RuntimeError('Final run stopped on infrastructure/accounting error; inspect preserved evidence, no automatic retries.')
    return report(output)


def _outcomes(root,m,items,state):
    results,scores = {},{}
    filenames = {object_hash(i['key'])+'.json' for i in items}
    if any(p.name not in filenames for namespace in ('results','scores') for p in (Path(root)/namespace).glob('*.json')):
        raise ValueError('Foreign final output/score artifact.')
    slots = defaultdict(set)
    supported = set(m['supported_keys'])
    for slot in state['latest']:
        key = slot.split('/round/')[0]
        if key not in supported:
            raise ValueError('Foreign/unsupported dispatch in final-test journal.')
        if slot in state['responses']:
            slots[key].add(slot)
    for item in items:
        key = item['key']
        result = artifact(root,'results',key,m['plan_id'])
        score = artifact(root,'scores',key,m['plan_id'])
        if result is not None:
            if (result.get('key') != key or result.get('variant') != VARIANT or result.get('status') not in
                    {'completed','unresolved','invalid','unsupported_method'} or result.get('call_slots',[]) != sorted(slots[key])):
                raise ValueError('Final outcome lacks exact committed call evidence.')
            unsupported = key not in supported
            if ((result['status']=='unsupported_method') != unsupported or
                    (unsupported and (slots[key] or result['prediction'] is not None)) or
                    (not unsupported and not slots[key]) or
                    (result['status'] in {'invalid','unresolved'} and result['prediction'] is not None)):
                raise ValueError('Invalid final support/prediction status.')
            results[key] = result
        if score is not None:
            if (result is None or result['status']=='unsupported_method' or score.get('key') != key or
                    score.get('result_sha256') != object_hash(result) or type(score.get('correct')) is not bool or
                    score.get('evaluator_sha256') != m['source']['src/evaluation.py']):
                raise ValueError('Score lacks matching committed final output/evaluator.')
            if item['answer_format']=='code':
                from .code_scoring import validate_score
                validate_score(m,item,result,score,_binding(root,m)['simulated'])
            scores[key] = score
    return results,scores


def _score_locked(root,m,items):
    # Private references/tests remain at this offline scoring boundary.
    if digest(ROOT/'src/evaluation.py') != m['source']['src/evaluation.py']:
        raise ValueError('Evaluator source changed; preserve outputs before rescoring.')
    _,_,references = check(Path(root)/'plan',current=False)
    from ...method_execution import Ledger
    from .final_execution import config
    state = Ledger(root,m['plan_id'],config(m)).inspect()
    results,existing_scores = _outcomes(root,m,items,state)
    for item in items:
        key = item['key']
        result = results.get(key)
        if result is None or result['status']=='unsupported_method' or key in existing_scores:
            continue
        if item['answer_format']=='code':
            from .code_scoring import score_code
            score_code(root,m,item,result,state,artifact,_binding(root,m)['simulated'])
            continue
        correct = False
        if result['status']=='completed':
            correct = (exact_match(result['prediction'],references[key]) if item['answer_format']=='numeric' else
                option_exact_match(result['prediction'],references[key],option_labels=item['option_labels']))
        artifact(root,'scores',key,m['plan_id'],dict(key=key,result_sha256=object_hash(result),correct=correct,
                 evaluator_sha256=m['source']['src/evaluation.py']))


def score(root):
    m,items,_ = check(Path(root)/'plan',current=False)
    _binding(root,m)
    with writer(root):
        _score_locked(root,m,items)
    return report(root)


def report(root):
    from ...method_execution import Ledger
    from .final_execution import config
    root = Path(root)
    m,items,_ = check(root/'plan',current=False)
    binding = _binding(root,m)
    ledger = Ledger(root,m['plan_id'],config(m))
    state = ledger.inspect()
    results,scores = _outcomes(root,m,items,state)
    attempts_by_benchmark = defaultdict(list)
    by_key = {i['key']:i for i in items}
    for attempt in state['attempts'].values():
        key = attempt['start']['slot'].split('/round/')[0]
        attempts_by_benchmark[by_key[key]['benchmark']].append(attempt)
    rows = {}
    for name in m['counts']:
        keys = {i['key'] for i in items if i['benchmark']==name}
        tokens = dict.fromkeys(state['known_tokens'],0)
        cost = held = physical = 0
        for a in attempts_by_benchmark[name]:
            physical += a['status'] != 'reserved'
            usage = a.get('outcome',{}).get('completion',{}).get('usage') if a['status']=='response' else a.get('outcome',{}).get('usage')
            if usage is None:
                held += a['start']['reservation']
            else:
                cost += ledger.cost(usage)
                for key,value in usage.items():
                    tokens[key] += value
        n = sum(k in scores for k in keys)
        correct = sum(scores[k]['correct'] for k in keys if k in scores)
        rows[name] = dict(eligible=len(keys),supported=len(keys) if name in support(m) else 0,
            unsupported=len(keys) if name not in support(m) else 0,scored=n,correct=correct,
            statuses=dict(Counter(results[k]['status'] for k in keys if k in results)),
            missing=len(keys)-sum(k in results for k in keys),accuracy=correct/n if n else None,
            provisional=n!=len(keys) if name in support(m) else False,
            accuracy_denominator='scored_supported_outcomes_including_invalid',
            metric='empirical_final_program_pass@1' if name=='humaneval' and m.get('code_contract') else 'accuracy',
            committed_unscored=sum(k in results and k not in scores for k in keys),
            physical_api_calls=0 if binding['simulated'] else physical,
            simulated_dispatches=physical if binding['simulated'] else 0,known_tokens=tokens,
            known_cost_nano_usd=cost,held_reservation_nano_usd=held)
    unresolved = [a['start']['slot'] for a in state['attempts'].values() if a['status'] in {'reserved','dispatched'}]
    failed = [a['start']['slot'] for a in state['attempts'].values() if a['status']=='failed']
    clean = not (unresolved or failed or state['unknown_usage_attempts'] or state['model_errors'] or state['bound_violations'] or state['reserved_exposure_nano_usd'])
    complete = len(scores)==m['supported_count'] and len(results)==m['selected_count'] and clean
    journal = digest(root/'calls.jsonl') if (root/'calls.jsonl').exists() else None
    receipt = artifact(root,'resume_checks',journal,m['plan_id']) if journal else None
    resumed = receipt == dict(plan_id=m['plan_id'],journal_sha256=journal,no_new_generation=True,simulated=binding['simulated'])
    elapsed = unclosed = 0
    for path in (root/'sessions').glob('*.json'):
        session = read_json(path)['key']
        artifact(root,'sessions',session,m['plan_id'])
        end = artifact(root,'session_ends',session,m['plan_id'])
        unclosed += end is None
        if end is not None:
            elapsed += end['elapsed_seconds']
    return dict(study=STUDY,plan_id=m['plan_id'],cohort_id=m['cohort_id'],evaluation_split='test',
        simulated=binding['simulated'],reproduction=False,selected_count=m['selected_count'],
        supported_count=m['supported_count'],unsupported_count=m['unsupported_count'],benchmarks=rows,
        physical_api_calls=0 if binding['simulated'] else state['physical_calls'],
        simulated_dispatches=state['physical_calls'] if binding['simulated'] else 0,
        known_tokens=state['known_tokens'],known_cost_nano_usd=state['known_cost_nano_usd'],
        held_reservation_nano_usd=state['reserved_exposure_nano_usd'],unknown_usage_attempts=state['unknown_usage_attempts'],
        unresolved_slots=unresolved,failed_slots=failed,model_mismatches=state['model_errors'],bound_violations=state['bound_violations'],
        accounting_reconciled=clean,complete=complete,no_new_generation_resume=resumed,
        final_test_acceptance=complete and resumed and not binding['simulated'] and not unclosed,
        timing=dict(scheduling=m['scheduling'],active_session_seconds=elapsed,unclosed_sessions=unclosed),
        caveats=['Controlled DySCo adaptation; no official-paper parity claim.',
                 ('HumanEval empirical final-program pass@1; one selected program per question.' if m.get('code_contract') else 'HumanEval unsupported and unscored.'),
                 'Provider tokens at frozen rates; account invoice not independently verified.',
                 'Fixtures never establish final-test accuracy or real final-test acceptance.'])


def verify_resume(root, *, fixture=False):
    root = Path(root)
    m,items,_ = check(root/'plan')
    binding = _binding(root,m)
    if binding['simulated'] != fixture:
        raise ValueError('Resume verification must match the explicit execution mode.')
    keys = binding['fixture_keys'] or [i['key'] for i in items]
    if any(artifact(root,'results',k,m['plan_id']) is None or
           (k in m['supported_keys'] and artifact(root,'scores',k,m['plan_id']) is None) for k in keys):
        raise ValueError('Complete and score the selected scope before resume verification.')
    before = digest(root/'calls.jsonl')
    def forbidden():
        raise RuntimeError('Completed resume attempted provider construction.')
    run(root/'plan',root,resume=True,fixture_factory=forbidden if fixture else None,
        fixture_keys=binding['fixture_keys'])
    if digest(root/'calls.jsonl') != before:
        raise ValueError('Completed resume changed the call journal.')
    receipt = dict(plan_id=m['plan_id'],journal_sha256=before,no_new_generation=True,simulated=fixture)
    with writer(root):
        if digest(root/'calls.jsonl') != before:
            raise ValueError('Journal changed during resume verification.')
        artifact(root,'resume_checks',before,m['plan_id'],receipt)
    return receipt


def local_preflight(path):
    m,items,_ = check(path)
    maximum = 0
    for item in items:
        task = TaskView.from_item(dict(item,reference='PRIVATE_REFERENCE_CANARY',hidden_tests='HIDDEN_TEST_CANARY'))
        if item['benchmark'] not in support(m):
            if execute(task,Policy(**m['policy']),None)['status'] != 'unsupported_method':
                raise ValueError('Unsupported task unexpectedly dispatched.')
            continue
        if task.answer_format=='code':
            from .code import CodeAdapter
            request = CodeAdapter(task).solve_prompt(task)
        else:
            request = prompts.solve(task)
        if 'CANARY' in str(request.messages):
            raise ValueError('Private field reached initial prompt.')
        bound = sum(len(msg['content'].encode())+len(msg['role'].encode()) for msg in request.messages)+1024
        maximum = max(maximum,bound)
        if bound+2048 > m['context_token_limit']:
            raise ValueError('Initial solve exceeds context bound.')
    code_preflight = {}
    if m.get('code_contract'):
        from ...code_evaluator import ContainerEvaluator
        toy = dict(task_id='synthetic/dysco-preflight',prompt='def increment(x):\n    \"\"\"Add one.\"\"\"\n',
                   entry_point='increment',test='def check(candidate):\n    assert candidate(1) == 2\n')
        evaluated = ContainerEvaluator(m['evaluator']).evaluate(toy,'    return x + 1\n')
        if evaluated['passed'] is not True:
            raise RuntimeError('Synthetic isolated preflight failed.')
        code_preflight = dict(synthetic_evaluator_status=evaluated['status'],final_test_programs_executed=0)
    return dict(code_preflight=code_preflight,plan_id=m['plan_id'],questions_checked=m['selected_count'],
                supported_initial_prompts_checked=m['supported_count'],
                unsupported_no_generation_checked=m['unsupported_count'],maximum_initial_input_bound=maximum,
                provider_calls_made=0,final_outputs_generated=0,trained_checkpoint_required=False)
