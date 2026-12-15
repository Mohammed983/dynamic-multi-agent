"""Frozen held-out final-test plan and explicitly authorized lifecycle.

Preserves historical schema-1 plans. No preparation/preflight command performs
paid inference. Tests are never used to revise prompts, routing or selections.
"""
from pathlib import Path
import os
import shutil

import yaml

from ... import final_cohort, final_test_sample, single_agent_poc as poc
from ...code_evaluator import evaluator_source_hash, settings, preflight
from ...method_protocol import TaskView
from ...paired_execution import publish, read_json, writer
from . import plan, prompts
from .encoder import MiniLMEncoder, verify_artifacts
from .execution import Caller, Backend
from .orchestrator import run_task
from .schemas import roles, PROFILE


def source_identity():
    extra = ['src/final_cohort.py','src/mmlu_data.py','src/agents.py','src/roles.py','src/difficulty.py',
             'src/__init__.py','src/methods/__init__.py','src/methods/dytopo/__init__.py','experiments/__init__.py',
             'experiments/dytopo_final.py','configs/dytopo.yaml',
             'configs/dytopo_final.yaml','configs/final_test_cohort.yaml',
             'configs/mmlu_test_153.yaml','configs/humaneval_sources_v2.yaml']
    return poc.object_hash(dict(method=plan.source_identity(),files={n:poc.digest(plan.ROOT/n) for n in extra}))


def prepare(config_path,output,*,sample=False):
    cfg = yaml.safe_load(Path(config_path).read_text())
    if (set(cfg)!={'profile','method_config','cohort_config','protocol_invalid_policy','final_invalid_policy','budget_usd'}
            or cfg['profile']!=PROFILE or cfg['protocol_invalid_policy']!='record_and_continue'
            or cfg['final_invalid_policy']!='retain_and_score_false'):
        raise ValueError('Use the explicit frozen DyTopo final-test profile.')
    method = plan.configuration(plan.resolve(cfg['method_config']))
    historical,_,_ = plan.load_cohort(plan.resolve(method.pop('cohort_plan')))
    generation = {k:historical['config'][k] for k in
                  ('model','temperature','max_output_tokens','timeout','minimum_request_interval_seconds','pricing')}
    if (generation['model']!=poc.MODEL or generation['temperature']!=1 or generation['max_output_tokens']!=2048
            or generation['timeout']!=60 or generation['minimum_request_interval_seconds']!=5):
        raise ValueError('Frozen generation settings differ from reviewed DyTopo profile.')
    encoder = read_json(plan.resolve(method.pop('encoder_spec')))
    if encoder!=read_json(plan.ROOT/'configs/dytopo_encoder.json'):
        raise ValueError('Pinned encoder specification differs.')
    method['encoder_path'] = str(plan.resolve(method['encoder_path']))
    verify_artifacts(method['encoder_path'],encoder)
    output = Path(output)
    if output.exists():
        raise ValueError('Use a fresh final-test plan directory.')
    # Validate all membership/source evidence before publishing plan artifacts.
    cohort,_,_ = final_cohort.build(cfg['cohort_config'])
    evaluator = settings(historical['evaluator'])
    if historical['evaluator_source_sha256']!=evaluator_source_hash():
        raise ValueError('Reviewed evaluator sources changed; verify/review a fresh evaluator first.')
    output.mkdir(parents=True)
    final_cohort.prepare(cfg['cohort_config'],output/'cohort')
    frozen,items,_ = final_cohort.check(output/'cohort')
    chosen = final_test_sample.select(items) if sample else items
    calls = sum((len(roles(TaskView.from_item(i)))+1)*method['rounds'] for i in chosen)
    maximum_input = method['max_context_tokens']-generation['max_output_tokens']
    price = generation['pricing']
    maximum_call = maximum_input*price['input_nano_usd_per_token']+generation['max_output_tokens']*price['output_nano_usd_per_token']
    first_round = sum((len(roles(TaskView.from_item(i)))+1) for i in chosen)
    study = final_test_sample.STUDY if sample else 'final_test_2286_v1'
    counts = dict(final_test_sample.COUNTS) if sample else dict(final_cohort.COUNTS)
    m = dict(schema_version=2,method='dytopo',profile=PROFILE,study=study,evaluation_split='test',
             reproduction_status='paper_grounded_adaptation_official_parity_unavailable',
             prompt_version=prompts.VERSION,config=method,generation=generation,encoder=encoder,
             selected_count=len(chosen),counts=counts,cohort_plan_id=frozen['cohort_id'],
             source_sha256=source_identity(),versions=plan.versions(),
             evaluator=evaluator,evaluator_source_sha256=evaluator_source_hash(),
             humaneval_prepared=frozen['humaneval_prepared'],sources=frozen['sources'],
             cohort_files={name:poc.digest(output/'cohort'/name) for name in ('manifest.json',*final_cohort.FILES)},
             budget_nano_usd=poc.money(cfg['budget_usd']),budget_usd=poc.dollars(poc.money(cfg['budget_usd'])),
             max_context_tokens=method['max_context_tokens'],nominal_call_cap=calls,smoke_call_cap=0,smoke_keys=[],
             cross_benchmark_question_groups=frozen['cross_benchmark_question_groups'],
             policies=dict(protocol_invalid=cfg['protocol_invalid_policy'],final_invalid=cfg['final_invalid_policy'],
                           no_retries=True,no_score_based_adaptation=True),
             bounds=dict(maximum_per_call_nano_usd=maximum_call,context_envelope_nano_usd=maximum_call*calls,
                         minimum_complete_call_count=first_round,maximum_calls=calls,
                         pacing_only_minimum_seconds=max(0,first_round-1)*5,
                         pacing_only_maximum_seconds=max(0,calls-1)*5),
             provider_calls_made=0)
    if sample:
        m['selected_keys']=[i['key'] for i in chosen]
        m['parent_counts']=dict(final_cohort.COUNTS)
    m['plan_id']=poc.object_hash(m)
    publish(output/'manifest.json',m)
    return summary(m)


def check(path,*,current=True):
    path=Path(path)
    m=read_json(path/'manifest.json')
    sample = m.get('study')==final_test_sample.STUDY
    if (m.get('schema_version')!=2 or m.get('method')!='dytopo'
            or m.get('study') not in {'final_test_2286_v1', final_test_sample.STUDY}
            or m.get('profile')!=PROFILE or m.get('evaluation_split')!='test'
            or poc.object_hash({k:v for k,v in m.items() if k!='plan_id'})!=m.get('plan_id')
            or (sample and (m.get('counts')!=dict(final_test_sample.COUNTS) or m.get('selected_count')!=580
                            or m.get('parent_counts')!=dict(final_cohort.COUNTS)))
            or (not sample and (m.get('counts')!=final_cohort.COUNTS or m.get('selected_count')!=2286))):
        raise ValueError('Invalid DyTopo held-out test plan.')
    expected={'manifest.json',*final_cohort.FILES}
    if set(m['cohort_files'])!=expected:
        raise ValueError('Incomplete final-test cohort binding.')
    for name,h in m['cohort_files'].items():
        if poc.digest(path/'cohort'/name)!=h:
            raise ValueError('Final-test cohort changed.')
    cohort,items,refs=final_cohort.check(path/'cohort',current=current)
    if m['cohort_plan_id']!=cohort['cohort_id']:
        raise ValueError('Final-test cohort identity mismatch.')
    if sample:
        chosen=final_test_sample.select(items)
        if m.get('selected_keys')!=[i['key'] for i in chosen]:
            raise ValueError('DyTopo sample plan does not match the locked 580-question test.')
        items=chosen
    expected_calls=sum((len(roles(TaskView.from_item(i)))+1)*m['config']['rounds'] for i in items)
    if (m['nominal_call_cap']!=expected_calls or m['smoke_keys']!=[] or m['smoke_call_cap']!=0
            or m['generation']['model']!=poc.MODEL or m['generation']['temperature']!=1
            or m['generation']['max_output_tokens']!=2048 or m['generation']['timeout']!=60
            or m['generation']['minimum_request_interval_seconds']!=5
            or m['policies']!=dict(protocol_invalid='record_and_continue',final_invalid='retain_and_score_false',
                                  no_retries=True,no_score_based_adaptation=True)
            or poc.money(m['budget_usd'])!=m['budget_nano_usd']):
        raise ValueError('Frozen final-test settings/call/budget policies differ.')
    if current:
        if m['source_sha256']!=source_identity() or m['versions']!=plan.versions():
            raise ValueError('Final executable source/dependencies changed; prepare a fresh plan.')
        if m['evaluator_source_sha256']!=evaluator_source_hash():
            raise ValueError('Frozen evaluator changed.')
        expected_config=plan.configuration(plan.ROOT/'configs/dytopo.yaml')
        expected_config.pop('cohort_plan')
        expected_config.pop('encoder_spec')
        expected_config['encoder_path']=str(plan.resolve(expected_config['encoder_path']))
        if m['config']!=expected_config or m['encoder']!=read_json(plan.ROOT/'configs/dytopo_encoder.json'):
            raise ValueError('Method/encoder configuration differs from frozen final-test plan.')
        verify_artifacts(m['config']['encoder_path'],m['encoder'])
    return m,items,refs


def summary(m):
    return dict(plan.summary(m),study=m['study'],counts=m['counts'],evaluation_split='test',
                context_envelope_usd=poc.dollars(m['bounds']['context_envelope_nano_usd']),
                minimum_complete_call_count=m['bounds']['minimum_complete_call_count'],
                authorized=False)


def local_preflight(path):
    """Local artifacts, embeddings and isolated toy evaluator; zero API calls."""
    import socket
    import numpy as np
    from ...code_evaluator import ContainerEvaluator
    m,items,_=check(path)
    connect=socket.socket.connect
    def forbidden(*args,**kwargs):
        raise RuntimeError('Local encoder attempted network access.')
    try:
        socket.socket.connect=forbidden
        encoder=MiniLMEncoder(m['config']['encoder_path'],m['encoder'])
        vectors=encoder.encode(['Need arithmetic verification.','Offer arithmetic verification.'])
        if vectors.shape!=(2,384) or not np.isfinite(vectors).all():
            raise ValueError('Nonfinite or incorrect local encoder output.')
    finally:
        socket.socket.connect=connect
    evaluator=ContainerEvaluator(m['evaluator'])
    # No final-test canonical solution or hidden test is executed as preflight.
    toy=dict(task_id='DyTopoPreflight/sum',prompt='def add(a, b):\n    """Return the sum."""\n',entry_point='add',
             test='def check(candidate):\n    assert candidate(2, 3) == 5\n')
    result=evaluator.evaluate(toy,'    return a + b\n')
    if result.get('passed') is not True:
        raise RuntimeError('Isolated evaluator toy probe failed.')
    return dict(plan_id=m['plan_id'],questions=len(items),encoder=dict(local_only=True,finite=True,shape=[2,384]),
                evaluator=evaluator.environment,toy_evaluator_passed=True,provider_calls_made=0,
                final_test_outputs_generated=0)


def authorize(path,output,*,funding_confirmed=False):
    m,_,_=check(path)
    if funding_confirmed is not True:
        raise ValueError('Separate final-test funding confirmation required.')
    output=Path(output)
    if not output.name.endswith('_approval.json'):
        raise ValueError('Use a private ignored filename ending in _approval.json.')
    value=dict(schema_version=1,method='dytopo',stage='final_test',plan_id=m['plan_id'],
               model=m['generation']['model'],budget_nano_usd=m['budget_nano_usd'],approved=True,funding_confirmed=True)
    publish(output,value)
    output.chmod(0o600)
    return dict(authorization_file=str(output),plan_id=m['plan_id'],provider_calls_made=0)


def run(path,output,*,authorization_file=None,resume=False,backend_factory=None,encoder_factory=None,scope='full'):
    from . import study
    m,items,_=check(path)
    if authorization_file is None:
        raise ValueError('Separate final-test authorization required before provider construction.')
    receipt=read_json(authorization_file)
    expected=dict(schema_version=1,method='dytopo',stage='final_test',plan_id=m['plan_id'],
                  model=m['generation']['model'],budget_nano_usd=m['budget_nano_usd'],approved=True,funding_confirmed=True)
    if (set(receipt)!=set(expected) or any(receipt[k]!=v or type(receipt[k]) is not type(v) for k,v in expected.items())):
        raise ValueError('Final-test receipt mismatch; development receipts cannot authorize testing.')
    output=Path(output)
    with writer(output):
        if m.get('study')==final_test_sample.STUDY and scope!='full':
            raise ValueError('The 580-question DyTopo plan runs with scope full. Poster stays on the historical plan.')
        if scope not in {'full','poster'}:
            raise ValueError('DyTopo scope must be full or poster.')
        if (output/'execution.json').exists():
            scope = read_json(output/'execution.json').get('scope','full')
        binding=dict(schema_version=1,plan_id=m['plan_id'],**({'scope':'poster'} if scope=='poster' else {}))
        if (output/'execution.json').exists():
            if not resume or read_json(output/'execution.json')!=binding:
                raise ValueError('Explicit matching resume required.')
        else:
            if resume or any(p.name!='writer.lock' for p in output.iterdir()):
                raise ValueError('Use a fresh final-test output.')
            shutil.copytree(path,output/'plan')
            publish(output/'execution.json',binding)
        done=study._artifacts(output,'results',m)
        if not set(done)<={i['key'] for i in items}:
            raise ValueError('Unknown test output.')
        pending=[i for i in items if i['key'] not in done]
        if scope=='poster':
            from ...poster_subset import restrict
            allowed={i['key'] for i in restrict(items)}
            pending=[i for i in pending if i['key'] in allowed]
            if len(allowed)!=120:
                raise ValueError('DyTopo poster scope escaped the locked 120 questions.')
        if not pending:
            return study.report(output)
        caller=Caller(output,m,call_limit=m['nominal_call_cap'])
        state=caller.ledger.inspect()
        if (state['unknown_usage_attempts'] or state['bound_violations'] or state['model_errors']
                or any(a['status'] in {'reserved','dispatched','failed'} for a in state['attempts'].values())):
            raise RuntimeError('Unresolved final-test call; preserve evidence, no automatic retry.')
        if any(i['answer_format']=='code' for i in pending):
            preflight(m['evaluator'])
        encoder=(encoder_factory or MiniLMEncoder)(m['config']['encoder_path'],m['encoder'])
        backend=(backend_factory or Backend)(api_key=os.environ.get('OPENAI_API_KEY',''),
                    **{k:m['generation'][k] for k in ('model','temperature','max_output_tokens','timeout')})
        caller.backend=backend
        try:
            for item in pending:
                task=TaskView.from_item(item)
                cfg=m['config']
                result=run_task(task,caller,encoder,rounds=cfg['rounds'],threshold=cfg['threshold'],
                                max_in_degree=cfg['max_in_degree'],early_stop=cfg['early_stop'],checkpoint=caller.checkpoint)
                caller.result(task,result)
                # Terminal invalids remain scored failures; frozen method continues.
                # Infrastructure/accounting errors propagate and stop all dispatch.
        finally:
            backend.close()
    return study.report(output)
