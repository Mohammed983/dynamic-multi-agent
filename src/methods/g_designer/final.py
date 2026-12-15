"""Held-out final-test lifecycle; preparation never authorizes paid inference."""
from collections import Counter
from pathlib import Path

from ... import final_cohort, final_test_sample
from ...arithmetic_data import object_hash
from ...code_evaluator import evaluator_source_hash, settings
from ...experiment_plan import code_digest
from ...paired_execution import publish, read_json, read_rows
from ...single_agent_poc import money
from . import UPSTREAM_COMMIT, CONTROLLED
from . import checkpoint, study
from .policy import Policy
from .training import question_hash
from .upstream import Source

PRICING=dict(input_nano_usd_per_token=150,cached_input_nano_usd_per_token=75,output_nano_usd_per_token=600)

EXECUTION_BLOCKERS = ['Shared request/token scheduler and final execution validation remain required.']

POLICIES = dict(protocol_invalid='record_and_continue', final_invalid='retain_and_score_false',
                no_retries=True, no_score_based_adaptation=True)


def valid_pricing(value):
    return isinstance(value,dict) and all(type(value.get(k)) is int and value[k]==v for k,v in PRICING.items())


def scheduling():
    import yaml
    from ...single_agent_poc import ROOT
    config=ROOT/'configs/g_designer_final.yaml'
    shared=ROOT/'configs/openai_rate_limits.json'
    value=yaml.safe_load(config.read_text())
    expected=dict(workers=16,requests_per_minute=500,reserved_tokens_per_minute=200000,minimum_start_gap_seconds=.12)
    budget=read_json(shared)['per_instance_planning_budget']
    if value!=expected or any(type(value[k]) is not type(v) for k,v in expected.items()) or (
            budget['requests_per_minute']!=500 or budget['reserved_tokens_per_minute']!=200000 or
            budget['request_only_minimum_start_gap_seconds']!=.12):
        raise ValueError('Use the reviewed study-wide 16-worker shared rate allocation.')
    return value,dict(config=str(config),config_sha256=study.sha(config),
                      shared_policy=str(shared),shared_policy_sha256=study.sha(shared))


def tokenizer_spec():
    import importlib.metadata
    from ...single_agent_poc import ROOT
    path=ROOT/'configs/g_designer_tokenizer.json'
    value=read_json(path)
    if (value['encoding']!='o200k_base' or value['version']!=importlib.metadata.version('tiktoken')
            or len(value['files'])!=1 or any(study.sha(Path(value['cache_dir'])/n)!=h for n,h in value['files'].items())):
        raise ValueError('Pinned local tokenizer asset/version differs; no implicit download.')
    return value


def exclusion_audit(plan, items):
    """Check every training domain against every held-out domain, not just itself."""
    bindings = study.validate_bindings(plan, items)
    keys = {i['key'] for i in items}
    hashes = {question_hash(i['question']) for i in items}
    domains = {}
    for benchmark, binding in bindings.items():
        artifact = checkpoint.inspect(binding['path'])
        provenance = artifact['provenance']
        rows = read_rows(Path(binding['path'])/'training_rows.jsonl')
        # inspect validates these rows against the immutable provenance and journal.
        key_overlap = sorted(keys & set(provenance['training_keys']))
        question_overlap = sorted(hashes & set(provenance['training_question_hashes']))
        if key_overlap or question_overlap:
            raise ValueError('Checkpoint training overlaps final-test cohort: '+benchmark)
        domains[benchmark] = dict(checkpoint_id=artifact['checkpoint_id'], training_rows=len(rows),
            training_rows_sha256=study.sha(Path(binding['path'])/'training_rows.jsonl'),
            training_manifest_sha256=study.sha(Path(binding['path'])/'training_manifest.json'),
            training_events_sha256=study.sha(Path(binding['path'])/'training_events.jsonl'),
            compared_test_questions=len(items), key_overlap=key_overlap, question_overlap=question_overlap)
    return dict(cohort_id=plan['cohort_plan_id'], selected_count=len(items),
                comparison='Each checkpoint versus all final-test keys and normalized question hashes',
                benchmarks=domains, provider_calls_made=0)


def prepare(output, *, checkpoints, upstream_path, embedding_path, tool_context, tool_image,
            evaluator, generation, budget_usd, cohort_config='configs/final_test_cohort.yaml', policy=None,
            sample=False):
    from .launch import environment
    # Default is the current five-agent policy. A plan may keep an older
    # trained policy when every supplied checkpoint was trained at that size.
    policy = policy or Policy()
    profile,rate_sources=scheduling()
    generation=dict(generation,minimum_request_interval_seconds=profile['minimum_start_gap_seconds'])
    if set(checkpoints) != set(policy.support()):
        raise ValueError('Supply exactly one trained checkpoint per benchmark.')
    output = Path(output)
    if output.exists():
        raise ValueError('Use a fresh final-test plan directory.')
    cohort, items, _ = final_cohort.build(cohort_config)
    source_files = Source(upstream_path).audit()
    bindings = {b:dict(path=str(Path(p).resolve()), checkpoint_id=checkpoint.inspect(p)['checkpoint_id'])
                for b,p in checkpoints.items()}
    from ...openai_client import MODEL
    if (generation.get('model')!=MODEL or generation.get('temperature')!=1 or
            generation.get('max_output_tokens')!=2048 or generation.get('timeout')!=60 or not valid_pricing(generation.get('pricing'))):
        raise ValueError('Preserve the reviewed model and decoding settings.')
    chosen = final_test_sample.select(items) if sample else items
    plan = dict(schema=4, study=final_test_sample.STUDY if sample else 'final_test_2286_v1', evaluation_split='test', method=CONTROLLED,
        policy=policy.identity(), support=policy.support(), checkpoints=bindings,
        host_source_sha256=code_digest(),tokenizer=tokenizer_spec(), environment=environment(), upstream_commit=UPSTREAM_COMMIT,
        upstream_path=str(Path(upstream_path).resolve()), source_files=source_files,
        cohort_plan_id=cohort['cohort_id'], cohort_counts=dict(final_cohort.COUNTS),
        embedding_path=str(Path(embedding_path).resolve()), tool_context=tool_context, tool_image=tool_image,
        evaluator=settings(evaluator), evaluator_source_sha256=evaluator_source_hash(),
        humaneval_prepared=cohort['humaneval_prepared'], humaneval_split='test',
        run_output=str((output.parent/'run').resolve()),generation=generation, budget_nano_usd=money(budget_usd), nominal_calls=len(chosen)*policy.calls_per_question(), smoke_keys=[],
        policies=POLICIES, blockers=[], scheduling=profile, rate_sources=rate_sources,
        selected_keys=[i['key'] for i in chosen],selected_count=len(chosen),local_torch_threads=1,maximum_calls_per_question=policy.calls_per_question(),execution_contract='parallel_final_v1',
        adaptations=['deterministic released GCN, not paper VGAE', 'six benchmark-specific real trained checkpoints',
                     'controlled numeric, choice and HumanEval body-continuation outputs'],
        paper_reproduction_blockers=list(study.PAPER_BLOCKERS))
    audit = exclusion_audit(plan,items)
    plan['checkpoint_exclusions_sha256'] = object_hash(audit)
    output.mkdir(parents=True)
    final_cohort.prepare(cohort_config,output/'cohort')
    plan['cohort_files'] = {name:study.sha(output/'cohort'/name) for name in ('manifest.json',*final_cohort.FILES)}
    plan['maximum_initial_cost_nano_usd'] = plan['nominal_calls']*((128000-2048)*generation['pricing']['input_nano_usd_per_token']+2048*generation['pricing']['output_nano_usd_per_token'])
    plan['plan_id'] = object_hash(plan)
    publish(output/'checkpoint_exclusions.json',audit)
    publish(output/'manifest.json',plan)
    return summary(check(output)[0])


def check(path, *, current=True):
    path=Path(path)
    plan=read_json(path/'manifest.json')
    if (plan.get('schema') not in (3,4) or plan.get('study') not in {'final_test_2286_v1', final_test_sample.STUDY} or
            plan.get('evaluation_split')!='test' or plan.get('humaneval_split')!='test' or
            object_hash({k:v for k,v in plan.items() if k!='plan_id'})!=plan.get('plan_id')):
        raise ValueError('Invalid G-Designer final-test identity or evaluator split.')
    if set(plan['cohort_files'])!={'manifest.json',*final_cohort.FILES}:
        raise ValueError('Incomplete final-test cohort binding.')
    for name,h in plan['cohort_files'].items():
        if study.sha(path/'cohort'/name)!=h:
            raise ValueError('Final-test cohort bytes changed.')
    cohort,items,refs=final_cohort.check(path/'cohort',current=current)
    from ...openai_client import MODEL
    # The plan keeps the policy its checkpoints were trained with. That can be
    # the current five-agent default or an older four-agent trained policy.
    policy=Policy(**plan['policy'])
    if plan['policy']!=policy.identity():
        raise ValueError('Final-test method/membership/generation policy differs.')
    per_question=policy.calls_per_question()
    sample = plan.get('study')==final_test_sample.STUDY
    chosen = final_test_sample.select(items) if sample else items
    if (plan['cohort_plan_id']!=cohort['cohort_id'] or plan['cohort_counts']!=final_cohort.COUNTS or
            Counter(i['benchmark'] for i in items)!=final_cohort.COUNTS or
            plan['support']!=policy.support() or plan['method']!=CONTROLLED or
            plan['upstream_commit']!=UPSTREAM_COMMIT or plan['nominal_calls']!=len(chosen)*per_question or
            plan['smoke_keys']!=[] or plan['policies']!=POLICIES or plan['blockers']!=(EXECUTION_BLOCKERS if plan['schema']==3 else []) or
            plan['humaneval_prepared']!=cohort['humaneval_prepared'] or
            plan['generation']['model']!=MODEL or plan['generation']['temperature']!=1 or
            plan['generation']['max_output_tokens']!=2048 or plan['generation']['timeout']!=60):
        raise ValueError('Final-test method/membership/generation policy differs.')
    if plan['schema']==4:
        from .launch import environment
        if not valid_pricing(plan['generation']['pricing']):
            raise ValueError('Final token pricing differs from frozen rates.')
        if current and tokenizer_spec()!=plan['tokenizer']:
            raise ValueError('Local tokenizer changed; prepare a fresh plan.')
        if current and environment()!=plan['environment']:
            raise ValueError('Final runtime dependencies changed; prepare a fresh plan.')
        if (plan['selected_keys']!=[i['key'] for i in chosen]
                or plan.get('selected_count', len(chosen))!=len(chosen)
                or plan['maximum_calls_per_question']!=per_question or plan['local_torch_threads']!=1
                or plan['execution_contract']!='parallel_final_v1' or plan['budget_nano_usd']<=0 or not Path(plan['run_output']).is_absolute()
                or plan['generation']['minimum_request_interval_seconds']!=.12):
            raise ValueError('Final parallel execution contract differs.')
        if current and (plan['scheduling'],plan['rate_sources'])!=scheduling():
            raise ValueError('Shared rate allocation changed; prepare a fresh plan.')
    audit=read_json(path/'checkpoint_exclusions.json')
    if object_hash(audit)!=plan['checkpoint_exclusions_sha256']:
        raise ValueError('Checkpoint exclusion audit changed.')
    if current:
        if code_digest()!=plan['host_source_sha256'] or Source(plan['upstream_path']).audit()!=plan['source_files']:
            raise ValueError('Executable/upstream source changed; prepare a fresh final plan.')
        if plan['evaluator_source_sha256']!=evaluator_source_hash():
            raise ValueError('Final evaluator source changed.')
        if exclusion_audit(plan,items)!=audit:
            raise ValueError('Final-test checkpoint exclusion evidence differs.')
    return plan,items,refs


def summary(plan):
    return dict(study.summary(plan),scheduling=plan.get('scheduling'),run_output=plan.get('run_output'),study=plan['study'],evaluation_split='test',
                humaneval_split='test',checkpoint_exclusions_verified=True,authorized=False,
                final_test_outputs_generated=0)


def preflight(path):
    """Validate local deployment and test-80 membership; use only toy test code."""
    from ...code_evaluator import ContainerEvaluator
    from ...humaneval_data import evaluator_tasks
    from .tools import PublicTools
    plan,items,refs=check(path)
    for binding in study.checkpoint_bindings(plan).values():
        checkpoint.load(binding['path'])
    PublicTools(plan['tool_context'],plan['tool_image'])
    evaluator=ContainerEvaluator(plan['evaluator'])
    tasks=evaluator_tasks(Path(plan['humaneval_prepared']),'test')
    wanted={refs[i['key']] for i in items if i['benchmark']=='humaneval'}
    if set(tasks)!=wanted or len(tasks)!=80:
        raise ValueError('HumanEval evaluator does not bind exact final test-80 IDs.')
    toy=dict(task_id='GDesignerPreflight/add',prompt='def add(a, b):\n    """Return the sum."""\n',entry_point='add',
             test='def check(candidate):\n    assert candidate(2, 3) == 5\n')
    result=evaluator.evaluate(toy,'    return a + b\n')
    if result['passed'] is not True:
        raise RuntimeError('Hidden evaluator toy probe failed: '+str(result))
    return dict(plan_id=plan['plan_id'],questions=len(plan['selected_keys']),humaneval_split='test',
                evaluator_tasks=80,toy_evaluator_passed=True,provider_calls_made=0,
                final_test_outputs_generated=0,execution_blockers=plan['blockers'])


def validate_receipt(plan,path):
    from datetime import datetime, timezone
    if plan.get('schema')!=4 or plan['blockers'] or path is None:
        raise ValueError('Separate final-test funding authorization required before provider construction.')
    value=read_json(path)
    expected=dict(schema_version=1,method='g_designer',phase='final_test',stage='final_test',
        plan_id=plan['plan_id'],model=plan['generation']['model'],budget_nano_usd=plan['budget_nano_usd'],
        maximum_calls=plan['nominal_calls'],run_output=plan['run_output'],scheduling_sha256=object_hash(plan['scheduling']),funding_confirmed=True)
    if (set(value)!=set(expected)|{'expires'} or any(value[k]!=v or type(value[k]) is not type(v) for k,v in expected.items())
            or datetime.fromisoformat(value['expires'])<=datetime.now(timezone.utc)):
        raise ValueError('Final-test receipt differs or expired; development/training receipts cannot authorize testing.')
    return value


def authorize(path,output,*,funding_confirmed=False):
    from datetime import datetime, timedelta, timezone
    plan,_,_=check(path)
    if funding_confirmed is not True or plan.get('schema')!=4 or plan['blockers']:
        raise ValueError('Separate final-test funding confirmation required.')
    output=Path(output)
    if not output.name.endswith('_approval.json'):
        raise ValueError('Use an ignored local filename ending in _approval.json.')
    preflight(path)
    value=dict(schema_version=1,method='g_designer',phase='final_test',stage='final_test',
        plan_id=plan['plan_id'],model=plan['generation']['model'],budget_nano_usd=plan['budget_nano_usd'],
        maximum_calls=plan['nominal_calls'],run_output=plan['run_output'],scheduling_sha256=object_hash(plan['scheduling']),funding_confirmed=True,
        expires=(datetime.now(timezone.utc)+timedelta(hours=72)).isoformat())
    publish(output,value);output.chmod(0o600)
    return dict(plan_id=plan['plan_id'],authorization_file=str(output),provider_calls_made=0)
