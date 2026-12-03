"""Independent final-test plan schema; historical development plans stay intact."""
from dataclasses import asdict
from pathlib import Path
import yaml

from ... import final_cohort, single_agent_poc as poc
from ...arithmetic_data import ROOT, digest, object_hash
from ...paired_execution import publish, read_json
from . import VARIANT, plan as development
from .policy import Policy
from .runner import SUPPORTED

STUDY = 'dysco_final_test_v1'
POLICIES = dict(protocol_invalid='record_and_continue',final_invalid='retain_and_score_false',
                automatic_retries=0,score_based_adaptation=False,unsupported='retain_unscored_no_generation')


def source_identity():
    paths = list((ROOT/'src').glob('*.py'))+list(Path(__file__).parent.glob('*.py'))
    paths += [ROOT/'src/methods/__init__.py', ROOT/'experiments/__init__.py']
    paths += list((ROOT/'experiments').glob('dysco*.py'))
    paths += [ROOT/'configs'/n for n in ('dysco.yaml','dysco_final.yaml','dysco_validation_profile.json',
              'dysco_final_fast.yaml','dysco_throughput_profile.json',
              'openai_rate_limits.json',
              'final_test_cohort.yaml','gpt4o_mini_single_agent_poc.yaml','mmlu_test_153.yaml','humaneval_sources_v2.yaml')]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(set(paths))}


def configuration(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if (not isinstance(cfg,dict) or set(cfg) != {'schema_version','study','method_config','cohort_config',
            'execution_profile','protocol_invalid_policy','final_invalid_policy','budget_usd'} or
            cfg['schema_version'] != 1 or cfg['study'] != STUDY or
            cfg['protocol_invalid_policy'] != POLICIES['protocol_invalid'] or
            cfg['final_invalid_policy'] != POLICIES['final_invalid']):
        raise ValueError('Use the explicit frozen DySCo final-test configuration.')
    method,shared,policy = development.configuration(poc.resolve(cfg['method_config']))
    profile = read_json(poc.resolve(cfg['execution_profile']))['scheduling']
    legacy = dict(name='independent_questions_v1',workers=4,requests_per_minute=300,
                  reserved_tokens_per_minute=1_000_000,minimum_start_gap_seconds=.2)
    allocation = read_json(ROOT/'configs/openai_rate_limits.json')['per_instance_planning_budget']
    fast = dict(name='independent_questions_16_shared_v1',workers=16,
                requests_per_minute=allocation['requests_per_minute'],
                reserved_tokens_per_minute=allocation['reserved_tokens_per_minute'],
                minimum_start_gap_seconds=allocation['request_only_minimum_start_gap_seconds'])
    if profile not in (legacy,fast):
        raise ValueError('Use an explicit frozen four- or sixteen-question profile.')
    generation = {k:shared[k] for k in ('model','temperature','max_output_tokens','timeout','pricing')}
    generation['minimum_request_interval_seconds'] = profile['minimum_start_gap_seconds']
    return cfg,method,generation,policy,profile


def prepare(config_path, output):
    config_path = Path(config_path).resolve()
    cfg,method,generation,policy,profile = configuration(config_path)
    budget = poc.money(cfg['budget_usd'])
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Choose a fresh final-test plan destination.')
    final_cohort.build(cfg['cohort_config'])  # Validate before publishing anything.
    output.mkdir(parents=True)
    final_cohort.prepare(cfg['cohort_config'],output/'cohort')
    cohort,items,_ = final_cohort.check(output/'cohort')
    supported = [i['key'] for i in items if i['benchmark'] in SUPPORTED]
    p = generation['pricing']
    per_call = (method['context_token_limit']-generation['max_output_tokens'])*p['input_nano_usd_per_token']+generation['max_output_tokens']*p['output_nano_usd_per_token']
    m = dict(schema=2,method='dysco',variant=VARIANT,study=STUDY,evaluation_split='test',reproduction=False,
             choices=development.CHOICES,policy=asdict(policy),generation=generation,scheduling=profile,
             historical_sequential_interval_seconds=5,policies=POLICIES,
             selected_count=2286,counts=final_cohort.COUNTS,supported_count=len(supported),unsupported_count=80,
             supported_keys=supported,unsupported_keys=[i['key'] for i in items if i['benchmark'] not in SUPPORTED],
             maximum_calls_per_question=policy.maximum_calls,maximum_calls=len(supported)*policy.maximum_calls,
             minimum_complete_calls=len(supported)*30,budget_nano_usd=budget,budget_usd=poc.dollars(budget),
             context_token_limit=method['context_token_limit'],cohort_id=cohort['cohort_id'],
             config_path=str(config_path),config=cfg,config_sha256=digest(config_path),
             files={n:digest(output/'cohort'/n) for n in ('manifest.json',*final_cohort.FILES)},
             source=source_identity(),versions=development.versions(),
             bounds=dict(maximum_per_call_nano_usd=per_call,context_envelope_nano_usd=per_call*len(supported)*policy.maximum_calls),
             provider_calls_made=0)
    m['plan_id'] = object_hash(m)
    publish(output/'manifest.json',m)
    return summary(m)


def check(path, *, current=True):
    path = Path(path)
    m = read_json(path/'manifest.json')
    if (m.get('schema') != 2 or m.get('method') != 'dysco' or m.get('variant') != VARIANT or
            m.get('study') != STUDY or m.get('evaluation_split') != 'test' or m.get('reproduction') is not False or
            m.get('plan_id') != object_hash({k:v for k,v in m.items() if k != 'plan_id'}) or
            m.get('counts') != final_cohort.COUNTS or m.get('selected_count') != 2286):
        raise ValueError('Invalid DySCo final-test plan identity.')
    if set(m['files']) != {'manifest.json',*final_cohort.FILES} or any(digest(path/'cohort'/n) != h for n,h in m['files'].items()):
        raise ValueError('Frozen final-test cohort files changed.')
    cohort,items,refs = final_cohort.check(path/'cohort',current=current)
    supported = [i['key'] for i in items if i['benchmark'] in SUPPORTED]
    policy = Policy(**m['policy'])
    if (m['cohort_id'] != cohort['cohort_id'] or m['supported_keys'] != supported or
            m['unsupported_keys'] != [i['key'] for i in items if i['benchmark'] not in SUPPORTED] or
            m['supported_count'] != 2206 or m['unsupported_count'] != 80 or
            m['maximum_calls_per_question'] != policy.maximum_calls or m['maximum_calls'] != 2206*78 or
            m['minimum_complete_calls'] != 2206*30 or (policy.agents,policy.rounds,policy.neighbors) != (6,3,2) or
            m['generation']['model'] != poc.MODEL or m['generation']['temperature'] != 1 or
            m['generation']['max_output_tokens'] != 2048 or m['generation']['timeout'] != 60 or
            m['generation']['minimum_request_interval_seconds'] != m['scheduling']['minimum_start_gap_seconds'] or
            m['policies'] != POLICIES or type(m['budget_nano_usd']) is not int or
            poc.money(m['budget_usd']) != m['budget_nano_usd']):
        raise ValueError('Final-test policy/generation/support bounds differ.')
    price = m['generation']['pricing']
    ceiling = (m['context_token_limit']-2048)*price['input_nano_usd_per_token']+2048*price['output_nano_usd_per_token']
    if m['bounds'] != dict(maximum_per_call_nano_usd=ceiling,context_envelope_nano_usd=ceiling*m['maximum_calls']):
        raise ValueError('Final-test reservation bounds differ.')
    if current:
        if m['source'] != source_identity() or m['versions'] != development.versions():
            raise ValueError('Final executable/settings/dependencies changed; prepare a fresh plan.')
        if digest(Path(m['config_path'])) != m['config_sha256']:
            raise ValueError('Final configuration changed.')
        cfg,method,generation,checked,profile = configuration(m['config_path'])
        if (cfg != m['config'] or generation != m['generation'] or asdict(checked) != m['policy'] or
                profile != m['scheduling'] or m['choices'] != development.CHOICES or
                m['context_token_limit'] != method['context_token_limit'] or poc.money(cfg['budget_usd']) != m['budget_nano_usd']):
            raise ValueError('Frozen final configuration differs from current settings.')
    return m,items,refs


def summary(m):
    return {k:m[k] for k in ('plan_id','study','selected_count','supported_count','unsupported_count',
                              'counts','maximum_calls','budget_usd','scheduling')} | dict(authorized=False,provider_calls_made=0)
