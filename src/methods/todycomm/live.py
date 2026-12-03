"""Immutable staged plans and expiring receipts. Preparation never reads keys.

Only run_authorized constructs a provider, after all source/artifact checks.
Receipts are explicit local operator attestations, not proof of account balance
or cryptographic authorization from a service. No receipt is created implicitly.
"""
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path

import torch

from ...method_execution import writer, Ledger
from . import plan as offline_plan
from .encoder import DEFAULT_ROOT, verify_artifacts, check_regression
from .policy import load_checkpoint
from .pools import audit_pools
from .profile import load_profile, identity as profile_identity
from .recovery import publish, Caller, run_episode
from .schemas import canonical, fingerprint, integer, Settings, Task


def now():
    return datetime.now(timezone.utc)


def timestamp(text):
    value = datetime.fromisoformat(text)
    if value.utcoffset() is None:
        raise ValueError('Authorization timestamps require an explicit timezone.')
    return value.astimezone(timezone.utc)


def sources():
    paths = offline_plan.sources()
    root = offline_plan.ROOT
    for name in ('src/method_execution.py','src/method_protocol.py','src/openai_client.py',
                 'src/benchmarks.py','src/mmlu_data.py','requirements-todycomm.txt',
                 'tests/fixtures/todycomm/minilm_v1.json'):
        paths[name] = offline_plan.digest(root/name)
    return paths


def versions():
    import importlib.metadata
    return offline_plan.versions() | {n:importlib.metadata.version(n) for n in ('openai','httpx','pyarrow')}


def _pricing(value):
    expected = {'input_nano_usd_per_token','cached_input_nano_usd_per_token','output_nano_usd_per_token',
                'checked_at','source'}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError('Supply current reviewed model rates, source, and timezone-aware checked_at.')
    for k in expected-{'checked_at','source'}:
        integer(value[k], k, 1)
    if value['cached_input_nano_usd_per_token'] > value['input_nano_usd_per_token']:
        raise ValueError('Cached rate exceeds input rate.')
    if not isinstance(value['source'], str) or not value['source'].startswith('https://'):
        raise ValueError('Rate verification source is required.')
    age = now()-timestamp(value['checked_at'])
    if not timedelta(0) <= age <= timedelta(days=7):
        raise ValueError('Rate verification is stale or in the future.')
    return value


def _base(kind, budget, pricing, encoder_root):
    integer(budget, 'budget_nano_usd', 1)
    cfg = load_profile()
    encoder_identity = verify_artifacts(encoder_root)
    # Numeric fixtures are checked again at execution before any provider exists.
    return dict(schema_version=2, kind=kind, profile=cfg, profile_identity=profile_identity(),
                encoder_root=str(Path(encoder_root).resolve()), encoder_identity=encoder_identity,
                budget_nano_usd=budget, pricing=_pricing(pricing), source_files=sources(),
                versions=versions(), official_parity=False, simulated=False)


def _finish(root, value, references=None):
    root = Path(root)
    if root.exists():
        raise ValueError('Live plan destination exists; prepare a fresh plan.')
    if references is not None:
        publish(root/'references.json',references)
        value['references_sha256'] = offline_plan.digest(root/'references.json')
    value['plan_id'] = fingerprint(value)
    publish(root/'manifest.json', value)
    return value


def prepare_training(root, pools_path, jobs, *, budget_nano_usd, pricing, encoder_root=DEFAULT_ROOT):
    """Jobs explicitly choose head, steps, batch size and all optimizer settings."""
    pools = audit_pools(pools_path)
    value = _base('training', budget_nano_usd, pricing, encoder_root)
    expected = {'head','steps','batch_size','seed','epsilon','gamma','learning_rate','evaluate_every'}
    if not jobs or len({j['head'] for j in jobs}) != len(jobs):
        raise ValueError('Specify unique training heads and explicit optimizer settings.')
    call_cap = 0
    for j in jobs:
        if set(j) != expected or j['head'] not in value['profile']['policy_heads']:
            raise ValueError('Invalid training job contract.')
        for k in ('steps','batch_size','evaluate_every'):
            integer(j[k], k, 1)
        integer(j['seed'], 'seed')
        from .schemas import finite
        finite(j['epsilon'], 'epsilon', .000001, .499999)
        finite(j['gamma'], 'gamma', 0, 1)
        finite(j['learning_rate'], 'learning_rate', 1e-12, 1)
        rows = [r for r in pools['records'] if value['profile']['support'][r['task']['benchmark']]['policy_head'] == j['head']]
        required_benchmarks = {name for name,support in value['profile']['support'].items() if support.get('policy_head')==j['head']}
        if any(not any(r['role']==role and r['task']['benchmark']==name for r in rows)
               for name in required_benchmarks for role in ('train','development')):
            raise ValueError('Training and development must cover every benchmark declared for a policy head.')
        dev = sum(r['role'] == 'development' for r in rows)
        if not dev or not any(r['role']=='train' for r in rows):
            raise ValueError('Every head requires frozen train/development membership.')
        evaluations = (j['steps']+j['evaluate_every']-1)//j['evaluate_every']
        call_cap += (j['steps']*j['batch_size'] + evaluations*dev)*24
    value.update(pools_path=str(Path(pools_path).resolve()), pools_sha256=pools['sha256'],
                 jobs=jobs, max_calls=call_cap)
    return _finish(root, value)


def trained_asset(root, head, encoder_identity):
    root = Path(root)
    binding = json.loads((root/'training.json').read_text())
    selection = json.loads((root/'selection.json').read_text())
    manifest = json.loads((root/'selected/manifest.json').read_text())
    cfg = load_profile()
    if manifest.get('provenance',{}).get('kind') != 'declared_trained' or binding.get('simulated') is not False:
        raise ValueError('Live execution requires a real trained checkpoint, never fixture training.')
    pools = audit_pools(binding['pools_path'])
    if (binding['profile_identity'] != profile_identity() or binding['head'] != head or
            binding['encoder_identity'] != encoder_identity or binding['model'] != cfg['model'] or
            binding['settings'] != cfg['settings'] or binding['input_dim'] not in
            {v.get('input_dim') for v in cfg['support'].values() if v.get('policy_head')==head} or
            binding['pools_sha256'] != pools['sha256'] or selection['training_binding'] != binding or
            selection['membership_sha256'] != pools['sha256'] or selection['audit_sha256'] != fingerprint(pools['audit']) or
            manifest['provenance'] != dict(kind='declared_trained', training_manifest_sha256=fingerprint(binding),
                exclusion_audit_sha256=fingerprint(pools['audit']), selection_manifest_sha256=fingerprint(selection))):
        raise ValueError('Trained checkpoint lacks compatible training/selection/exclusion evidence.')
    execution = json.loads((Path(binding['caller_root'])/'execution.json').read_text())
    if execution['simulated'] is not False or execution['config']['model'] != cfg['model']:
        raise ValueError('Training provider journal is not real exact-model evidence.')
    ledger = Ledger(binding['caller_root'], execution['identity'], execution['config'])
    state = ledger.inspect()
    if (state['unknown_usage_attempts'] or state['bound_violations'] or state['model_errors'] or
            not state['responses'] or any(a['status'] != 'response' for a in state['attempts'].values())):
        raise ValueError('Training accounting is incomplete or unsafe.')
    policy = load_checkpoint(root/'selected/manifest.json',encoder_identity=encoder_identity,input_dim=binding['input_dim'])
    # Verify the selected weights against the optimizer transaction, not merely
    # a claimed filename or copied manifest hash.
    from .training import _load_tensor
    checkpoint = _load_tensor(root/f"optimizer_{selection['selected_step']:06d}.pt")
    if checkpoint['binding'] != binding or any(not torch.equal(v, checkpoint['model'][k]) for k,v in policy.model.state_dict().items()):
        raise ValueError('Selected weights differ from the committed training transaction.')
    files = [root/'training.json',root/'selection.json',root/'selected/manifest.json',root/'selected/weights.pt']
    return dict(root=str(root.resolve()), head=head, identity=policy.identity, pools_sha256=pools['sha256'],
                provenance=manifest['provenance'], input_dim=binding['input_dim'], model=binding['model'],
                files={str(p.resolve()):offline_plan.digest(p) for p in files},
                training_accounting_root=binding['caller_root'],
                training_known_cost_nano_usd=state['known_cost_nano_usd'])


def prepare_evaluation(root, checkpoints, *, stage, budget_nano_usd, pricing,
                       encoder_root=DEFAULT_ROOT, smoke_review=None):
    if stage not in {'original_smoke','remaining_development','final_test'}:
        raise ValueError('Unknown controlled evaluation stage.')
    value = _base('evaluation', budget_nano_usd, pricing, encoder_root)
    cohort, tasks, ref_rows = offline_plan.cohort(offline_plan.DEFAULT_COHORT)
    original = [k for k in cohort['smoke_keys'] if next(t['benchmark'] for t in tasks if t['key']==k) in {'gsm8k','mmlu'}]
    selected = [t for t in tasks if t['key'] in original] if stage=='original_smoke' else [
        t for t in tasks if t['benchmark']!='humaneval' and t['key'] not in original]
    references = {k:r for k,r in ref_rows.items() if k in {t['key'] for t in selected}}
    if stage=='final_test':
        from .pools import final_tasks
        selected, references, evaluation_sources = final_tasks()
        value['evaluation_sources'] = evaluation_sources
    heads = {value['profile']['support'][t['benchmark']]['policy_head'] for t in selected}
    if set(checkpoints) != heads:
        raise ValueError('Supply exactly one compatible trained checkpoint per required policy head.')
    assets = {h:trained_asset(checkpoints[h],h,value['encoder_identity']) for h in sorted(heads)}
    if stage in {'remaining_development','final_test'}:
        if not smoke_review:
            raise ValueError('Remaining stage requires a separately reviewed original smoke.')
        _check_smoke_review(smoke_review)
    value.update(stage=stage, tasks=selected, cohort_plan_id=cohort['plan_id'],
                 cohort_manifest_sha256=offline_plan.digest(offline_plan.DEFAULT_COHORT/'manifest.json'),
                 checkpoints=assets, max_calls=len(selected)*24, smoke_review=smoke_review,
                 scope='protocol_final_test_supported_2206_humaneval_80_unsupported' if stage=='final_test' else
                       'historical_development_282_supported_250_not_final_test')
    return _finish(root,value,references)


def _check_smoke_review(review):
    if set(review) != {'run_root','journal_sha256','reviewed_by','accepted'} or review['accepted'] is not True or not review['reviewed_by']:
        raise ValueError('An explicit smoke review is required.')
    root = Path(review['run_root'])
    manifest = json.loads((root/'plan.json').read_text())
    if manifest.get('stage') != 'original_smoke' or offline_plan.digest(root/'calls.jsonl') != review['journal_sha256']:
        raise ValueError('Smoke review journal identity mismatch.')
    from .live_reporting import report
    result = report(root)
    if result['completed'] != 4 or result['unsafe'] or result['accounting']['physical_calls'] > 96:
        raise ValueError('Smoke must have four complete, safely accounted episodes before remaining-stage preparation.')


def check(path):
    value = json.loads((Path(path)/'manifest.json').read_text())
    if (value.get('plan_id') != fingerprint({k:v for k,v in value.items() if k!='plan_id'}) or
            value['source_files'] != sources() or value['versions'] != versions() or
            value['profile'] != load_profile() or value['profile_identity'] != profile_identity() or value['simulated'] is not False):
        raise ValueError('Live plan identity/code/profile changed; prepare a fresh plan.')
    _pricing(value['pricing'])
    if verify_artifacts(value['encoder_root']) != value['encoder_identity']:
        raise ValueError('Live encoder identity mismatch.')
    if value['kind'] == 'training':
        pools = audit_pools(value['pools_path'])
        if pools['sha256'] != value['pools_sha256']:
            raise ValueError('Frozen training membership changed.')
        expected_calls = 0
        if len({j['head'] for j in value['jobs']}) != len(value['jobs']):
            raise ValueError('Duplicate training job.')
        for job in value['jobs']:
            dev = sum(r['role']=='development' and value['profile']['support'][r['task']['benchmark']]['policy_head']==job['head']
                      for r in pools['records'])
            expected_calls += (job['steps']*job['batch_size'] +
                              ((job['steps']+job['evaluate_every']-1)//job['evaluate_every'])*dev)*24
        if value['max_calls'] != expected_calls:
            raise ValueError('Training attempt cap differs from frozen job bounds.')
    elif value['kind'] == 'evaluation':
        for head, asset in value['checkpoints'].items():
            if trained_asset(asset['root'],head,value['encoder_identity']) != asset:
                raise ValueError('Trained asset identity changed.')
        cohort, tasks, _ = offline_plan.cohort(offline_plan.DEFAULT_COHORT)
        if value['cohort_manifest_sha256'] != offline_plan.digest(offline_plan.DEFAULT_COHORT/'manifest.json'):
            raise ValueError('Historical cohort changed.')
        by_key = {t['key']:t for t in tasks}
        if value['stage']=='final_test':
            from .pools import final_tasks
            final_public, final_references, evaluation_sources = final_tasks()
            by_key = {t['key']:t for t in final_public}
            if evaluation_sources != value['evaluation_sources']:
                raise ValueError('Final-test source identities changed.')
        if any(by_key.get(t['key']) != t or t['benchmark']=='humaneval' for t in value['tasks']):
            raise ValueError('Public evaluation tasks differ from frozen cohort.')
        historical_by_key = {t['key']:t for t in tasks}
        original = [k for k in cohort['smoke_keys'] if historical_by_key[k]['benchmark'] in {'gsm8k','mmlu'}]
        expected_tasks = ([t for t in tasks if t['key'] in original] if value['stage']=='original_smoke' else
                          [t for t in tasks if t['benchmark']!='humaneval' and t['key'] not in original])
        if value['stage']=='final_test':
            expected_tasks = final_public
        if (value['stage'] not in {'original_smoke','remaining_development','final_test'} or value['tasks'] != expected_tasks or
                value['max_calls'] != len(expected_tasks)*24 or
                set(value['checkpoints']) != {value['profile']['support'][t['benchmark']]['policy_head'] for t in expected_tasks}):
            raise ValueError('Stage task membership or attempt bounds differ from the original smoke/remaining cohort.')
        references_path = Path(path)/'references.json'
        references = json.loads(references_path.read_text())
        if (offline_plan.digest(references_path) != value['references_sha256'] or
                references != (final_references if value['stage']=='final_test' else
                               {k:r for k,r in offline_plan.cohort(offline_plan.DEFAULT_COHORT)[2].items()
                                if k in {t['key'] for t in expected_tasks}})):
            raise ValueError('Offline scoring references differ from the frozen source.')
        if value['stage'] in {'remaining_development','final_test'}:
            _check_smoke_review(value['smoke_review'])
    else:
        raise ValueError('Unknown live plan kind.')
    return value


def authorize(plan_path, receipt_path, run_root, *, expires_at, attested_model_access_and_funds=False):
    value = check(plan_path)
    expiry = timestamp(expires_at)
    if attested_model_access_and_funds is not True or not now() < expiry <= now()+timedelta(hours=24):
        raise ValueError('Authorization requires explicit model-access/funds attestation and expiry within 24 hours.')
    receipt = dict(schema_version=1, plan_id=value['plan_id'], run_root=str(Path(run_root).resolve()),
                   budget_nano_usd=value['budget_nano_usd'], max_calls=value['max_calls'],
                   issued_at=now().isoformat(), expires_at=expires_at, attested_model_access_and_funds=True)
    receipt['sha256'] = fingerprint(receipt)
    if Path(receipt_path).exists():
        raise ValueError('Authorization receipt already exists.')
    publish(receipt_path, receipt)
    return receipt


def validate_receipt(value, receipt, root):
    if (receipt.get('sha256') != fingerprint({k:v for k,v in receipt.items() if k!='sha256'}) or
            receipt.get('plan_id') != value['plan_id'] or receipt.get('run_root') != str(Path(root).resolve()) or
            receipt.get('budget_nano_usd') != value['budget_nano_usd'] or receipt.get('max_calls') != value['max_calls'] or
            receipt.get('attested_model_access_and_funds') is not True or
            not timestamp(receipt['issued_at']) <= now() < timestamp(receipt['expires_at']) or
            timestamp(receipt['expires_at'])-timestamp(receipt['issued_at']) > timedelta(hours=24)):
        raise ValueError('Missing, expired or mismatched live authorization receipt.')


def caller_config(value):
    return dict(model=value['profile']['model'], max_output_tokens=2048,
                minimum_request_interval_seconds=5., context_token_limit=128000,
                budget_nano_usd=value['budget_nano_usd'], pricing={k:v for k,v in value['pricing'].items() if k not in {'source','checked_at'}})


def validate_training_session(caller, pools, head, binding):
    value = json.loads((caller.root/'plan.json').read_text())
    receipt = caller.receipt
    validate_receipt(value,receipt,caller.root)
    if (value['kind'] != 'training' or value['plan_id'] != caller.ledger.identity or
            value['pools_sha256'] != pools['sha256'] or caller.ledger.config != caller_config(value) or
            binding['encoder_identity'] != value['encoder_identity'] or binding['settings'] != value['profile']['settings']):
        raise ValueError('Training session differs from authorized plan.')
    job = next((j for j in value['jobs'] if j['head']==head),None)
    if job is None or any(binding[k] != v for k,v in job.items()):
        raise ValueError('Training optimizer settings differ from authorized plan.')


def run_authorized(plan_path, receipt_path, root):
    # Every asset and the receipt are checked BEFORE environment/key/provider access.
    value = check(plan_path)
    receipt = json.loads(Path(receipt_path).read_text())
    validate_receipt(value,receipt,root)
    check_regression(value['encoder_root'])
    from .encoder import MiniLMEncoder
    from .backend import OpenAIBackend
    from .training import train
    with writer(root):
        root = Path(root)
        publish(root/'plan.json',value)
        if value['kind']=='evaluation':
            publish(root/'references.json',json.loads((Path(plan_path)/'references.json').read_text()))
        authorization = root/'authorization.json'
        if not authorization.exists():
            publish(authorization,receipt)
        # Renewal preserves every prior receipt and the original expenditure.
        publish(root/'authorizations'/(receipt['sha256']+'.json'),receipt)
        caller = Caller(root,value['plan_id'],caller_config(value),max_calls=value['max_calls'],simulated=False)
        caller.receipt = receipt
        caller.authorization_check = lambda: validate_receipt(value,receipt,root)
        state = caller.ledger.inspect()
        if state['unknown_usage_attempts'] or state['bound_violations'] or state['model_errors'] or any(
                a['status'] != 'response' for a in state['attempts'].values()):
            raise ValueError('Unsafe/ambiguous dispatch evidence blocks provider construction.')
        encoder = MiniLMEncoder(value['encoder_root'])
        # No provider is constructed when all requested episodes/jobs already finished.
        backend = None
        try:
            complete = (all((root/'training'/j['head']/'selected/manifest.json').exists() and
                           (root/'training'/j['head']/f"optimizer_{j['steps']:06d}.pt").exists() for j in value['jobs'])
                        if value['kind']=='training' else
                        all((root/'results'/(fingerprint(t['key'])+'.json')).exists() for t in value['tasks']))
            if not complete:
                raw_backend = OpenAIBackend(api_key=os.environ.get('OPENAI_API_KEY'))
                class AuthorizedBackend:
                    simulated = False
                    model = raw_backend.model
                    last_response = None
                    def generate_request(self, req):
                        # Pacing happens in the ledger; recheck expiry afterwards.
                        validate_receipt(value,receipt,root)
                        try:
                            return raw_backend.generate_request(req)
                        finally:
                            self.last_response = raw_backend.last_response
                    def close(self):
                        raw_backend.close()
                backend = AuthorizedBackend()
            settings = Settings(**value['profile']['settings'])
            if value['kind']=='training':
                results = [train(root/'training'/j['head'],value['pools_path'],encoder=encoder,
                                 backend=backend,caller=caller,settings=settings,**j) for j in value['jobs']]
                return dict(plan_id=value['plan_id'],training=results)
            policies = {h:load_checkpoint(Path(a['root'])/'selected/manifest.json',encoder_identity=encoder.identity,
                        input_dim=next(s['input_dim'] for s in value['profile']['support'].values() if s.get('policy_head')==h))
                        for h,a in value['checkpoints'].items()}
            for task in value['tasks']:
                validate_receipt(value,receipt,root)
                head = value['profile']['support'][task['benchmark']]['policy_head']
                result = run_episode(Task.from_dict(task),backend,policies[head],encoder,caller,settings=settings)
                publish(root/'results'/(fingerprint(task['key'])+'.json'),result)
            from .live_reporting import report
            return report(root)
        finally:
            if backend is not None:
                backend.close()
