"""Final-test plan for the frozen 2,286 questions.

The first two test items of each benchmark are the smoke stage and count toward
the cohort. The remaining stage cannot select those keys. Preparing this plan
does not authorize the remaining 2,274 questions.
"""
from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path

import yaml

from ... import final_cohort, final_test_sample
from ...arithmetic_data import object_hash, question_group
from ...code_evaluator import ContainerEvaluator, preflight
from ...method_execution import Ledger, writer
from . import all_six, live, pools_v2
from .code_scoring import score_episode
from .encoder import DEFAULT_ROOT, MiniLMEncoder, check_regression, verify_artifacts
from .pacing import RollingBudget, load_policy
from .plan import ROOT, digest
from .policy import load_checkpoint
from .profile import ALL_SIX_PATH, load_profile
from .recovery import publish, run_episode
from .schemas import BENCHMARKS, Task, Settings, fingerprint

CONFIG = ROOT/'configs/todycomm/final_test.yaml'
PROFILE = 'todycomm_final_test_2286_v1'
PUBLIC_FIELDS = ('key','benchmark','question','answer_format','option_labels')


def configuration(path=CONFIG):
    value = yaml.safe_load(Path(path).read_text())
    rates = dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75, output_nano_usd_per_token=600,
                 source='https://developers.openai.com/api/docs/models/gpt-4o-mini')
    expected = dict(schema_version=1, profile=PROFILE, cohort_config='configs/final_test_cohort.yaml',
                    trained_run='results/todycomm/all_six_goal_20261201_f2a88d86/training_run',
                    smoke_policy='first_two_per_benchmark_count_toward_2286', humaneval_scoring_split='test',
                    smoke_budget_nano_usd=5_000_000_000, max_smoke_calls=288, calls_per_episode_cap=24,
                    remaining_questions=2274, remaining_authorized=False, pricing=rates)
    if value != expected:
        raise ValueError('Use the frozen TodyComm final-test configuration.')
    return value


def public_task(row):
    task = {key: row[key] for key in PUBLIC_FIELDS}
    Task.from_dict(task)
    return task


def smoke_keys(public):
    """First two frozen-order items of each benchmark. These count toward 2,286."""
    chosen = []
    seen = Counter()
    for row in public:
        if seen[row['benchmark']] < 2:
            chosen.append(row['key'])
            seen[row['benchmark']] += 1
    if seen != Counter({name: 2 for name in BENCHMARKS}) or len(chosen) != 12:
        raise ValueError('Final-test smoke must be the first two items of each benchmark.')
    return chosen


def stage_tasks(public, keys, stage):
    if stage not in {'smoke','poster','remaining'}:
        raise ValueError('Final-test execution has a smoke stage and a remaining stage.')
    if stage == 'poster':
        from ...poster_subset import restrict
        selected = [public_task(row) for row in restrict(public)]
        if len(selected) != 120:
            raise ValueError('TodyComm poster scope escaped the locked 120 questions.')
        return selected
    smoke = set(keys)
    selected = [public_task(row) for row in public if (row['key'] in smoke) == (stage == 'smoke')]
    if stage == 'smoke' and [row['key'] for row in selected] != list(keys):
        raise ValueError('Smoke stage drifted from the frozen first-two keys.')
    if stage == 'remaining' and (len(selected) != len(public)-len(smoke) or any(row['key'] in smoke for row in selected)):
        raise ValueError('Remaining stage cannot rerun smoke items.')
    if stage == 'remaining' and len(public) == 2286 and len(selected) != 2274:
        raise ValueError('Remaining stage must be the other 2,274 final-test questions.')
    return selected


def trained_heads(training_root):
    """Bind the completed training audit and selected weight files.

    A continuation epoch rejects today's sources on purpose. That guard protects
    the paid training journal. Finished heads are checked from the retained audit,
    selection record, and weight hash instead of reopening that epoch.
    """
    root = Path(training_root)
    audit = json.loads((root/'training_audit.json').read_text())
    controller = load_profile(ALL_SIX_PATH)
    if (audit.get('real_training') is not True or audit.get('question_exclusion_verified') is not True or
            audit.get('official_parity') is not False or set(audit.get('assets', {})) != set(controller['policy_heads'])):
        raise ValueError('Completed all-six training audit is missing or incomplete.')
    for head, asset in audit['assets'].items():
        manifest_path = Path(asset['manifest_path'])
        manifest = json.loads(manifest_path.read_text())
        selection = json.loads((root/'training'/head/'selection.json').read_text())
        if (selection['selected_step'] != asset['selected_step'] or manifest['weights_sha256'] != asset['identity'] or
                manifest['input_dim'] != asset['input_dim'] or manifest['feature_schema'] != asset['feature_schema'] or
                manifest['provenance']['kind'] != 'declared_trained'):
            raise ValueError('Selected checkpoint does not match the completed training audit.')
        policy = load_checkpoint(manifest_path, encoder_identity=manifest['encoder_identity'], input_dim=asset['input_dim'],
                                feature_schema=asset['feature_schema'])
        if policy.identity != asset['identity']:
            raise ValueError('Selected weights differ from the completed training audit.')
    return audit


def _exclusion(training_root, public):
    manifest = json.loads((Path(training_root)/'plan.json').read_text())
    pools = pools_v2.check(manifest['pools_path'], allow_relocated_profile=True)
    test_groups = {question_group(row['question']) for row in public}
    test_keys = {row['key'] for row in public}
    overlap = [row['task']['key'] for row in pools['records']
               if row['task']['key'] in test_keys or question_group(row['task']['question']) in test_groups]
    if overlap:
        raise ValueError('Trained questions overlap the final test.')
    return pools['sha256']


def sample_budget_nano_usd(smoke_budget):
    """Locked 12-question smoke ceiling scaled to the 580, rounded down to nano-USD."""
    if type(smoke_budget) is not int or smoke_budget < 1:
        raise ValueError('Smoke ceiling must be a positive nano-USD integer.')
    return smoke_budget * 580 // 12


def sample_tasks(public, keys):
    by_key = {row['key']: row for row in public}
    if len(keys) != 580 or len(set(keys)) != 580 or any(key not in by_key for key in keys):
        raise ValueError('TodyComm sample stage is not the locked 580 questions.')
    return [public_task(by_key[key]) for key in keys]


def _caller_config(value, budget_nano_usd=None):
    budget = value['smoke_budget_nano_usd'] if budget_nano_usd is None else budget_nano_usd
    return dict(model=value['controller']['model'], max_output_tokens=2048, minimum_request_interval_seconds=0.12,
                context_token_limit=128000, budget_nano_usd=budget,
                pricing={k: v for k, v in value['pricing'].items() if k not in {'source','checked_at'}})


def prepare(path, *, training_root=None, checked_at, encoder_root=DEFAULT_ROOT, sample=False):
    cfg = configuration()
    path = Path(path)
    if path.exists():
        raise ValueError('Final-test plan exists; choose a fresh destination.')
    training_root = Path(training_root or (ROOT/cfg['trained_run']))
    audit = trained_heads(training_root)
    heads = set(load_profile(ALL_SIX_PATH)['policy_heads'])
    if set(audit['assets']) != heads:
        raise ValueError('Final testing requires the four trained heads.')
    cohort_dir = path/'cohort'
    identity = final_cohort.prepare(ROOT/cfg['cohort_config'], cohort_dir)
    manifest, public, _references = final_cohort.check(cohort_dir)
    if identity['cohort_id'] != manifest['cohort_id'] or len(public) != 2286:
        raise ValueError('Prepared final cohort does not match its membership lock.')
    pools_sha = _exclusion(training_root, public)
    keys = [] if sample else smoke_keys(public)
    if not sample and len(stage_tasks(public, keys, 'remaining')) != 2274:
        raise ValueError('Smoke exclusion did not leave 2,274 questions.')
    chosen = final_test_sample.select(public) if sample else None
    pricing = live._pricing(dict(cfg['pricing'], checked_at=checked_at))
    environment = preflight(all_six.evaluator_configuration())
    value = dict(schema_version=1, profile=PROFILE, kind='final_test', evaluation_split='test',
                 study=final_test_sample.STUDY if sample else 'final_test_2286_v1', simulated=False, official_parity=False,
                 cohort_dir=str(cohort_dir.resolve()), cohort_id=manifest['cohort_id'],
                 cohort_manifest_sha256=digest(cohort_dir/'manifest.json'), smoke_keys=keys,
                 remaining_questions=0 if sample else 2274, remaining_authorized=False, max_smoke_calls=288,
                 calls_per_episode_cap=24, smoke_budget_nano_usd=cfg['smoke_budget_nano_usd'],
                 humaneval_scoring_split='test', training_root=str(training_root.resolve()),
                 training_pools_sha256=pools_sha, training_audit_sha256=fingerprint(audit), assets=audit['assets'],
                 controller=load_profile(ALL_SIX_PATH), encoder_root=str(Path(encoder_root).resolve()),
                 encoder_identity=verify_artifacts(encoder_root), pricing=pricing, evaluator=environment['settings'],
                 evaluator_source_sha256=environment['evaluator_source_sha256'], evaluator_image=environment['image_id'],
                 source_files=all_six.source_files(), versions=live.versions(), scheduling=load_policy(),
                 interruption_probe='first_committed_response_before_cursor_snapshot')
    if sample:
        value['selected_count'] = 580
        value['counts'] = dict(final_test_sample.COUNTS)
        value['selected_keys'] = [row['key'] for row in chosen]
        value['nominal_calls'] = 580 * value['calls_per_episode_cap']
        value['sample_budget_nano_usd'] = sample_budget_nano_usd(cfg['smoke_budget_nano_usd'])
        value['sample_authorized'] = False
    value['plan_id'] = fingerprint(value)
    publish(path/'manifest.json', value)
    return value


def check(path, *, current=True):
    path = Path(path)
    value = json.loads((path/'manifest.json').read_text())
    cfg = configuration()
    if (value.get('schema_version') != 1 or value.get('profile') != PROFILE or value.get('kind') != 'final_test' or
            value.get('plan_id') != fingerprint({k: v for k, v in value.items() if k != 'plan_id'}) or
            value.get('remaining_authorized') is not False or value.get('max_smoke_calls') != 288 or
            value.get('smoke_budget_nano_usd') != cfg['smoke_budget_nano_usd'] or
            value.get('humaneval_scoring_split') != 'test' or value.get('controller') != load_profile(ALL_SIX_PATH)):
        raise ValueError('Invalid TodyComm final-test plan.')
    live._pricing(value['pricing'])
    if current and (value['source_files'] != all_six.source_files() or value['versions'] != live.versions()):
        raise ValueError('Code or packages changed; prepare a fresh final-test plan.')
    manifest, public, references = final_cohort.check(path/'cohort', current=current)
    sample = value.get('study') == final_test_sample.STUDY
    if (manifest['cohort_id'] != value['cohort_id'] or digest(path/'cohort'/'manifest.json') != value['cohort_manifest_sha256'] or
            Path(value['cohort_dir']).resolve() != (path/'cohort').resolve()):
        raise ValueError('Frozen final-test membership or smoke keys changed.')
    if sample:
        chosen = final_test_sample.select(public)
        if (value.get('selected_keys') != [row['key'] for row in chosen] or value.get('selected_count') != 580 or
                value.get('counts') != dict(final_test_sample.COUNTS) or value.get('smoke_keys') != [] or
                value.get('remaining_questions') != 0 or                 value.get('nominal_calls') != 580 * value['calls_per_episode_cap'] or
                value.get('sample_budget_nano_usd') != sample_budget_nano_usd(cfg['smoke_budget_nano_usd']) or
                value.get('sample_authorized') is not False):
            raise ValueError('TodyComm sample plan does not match the locked 580-question test.')
    else:
        if smoke_keys(public) != value['smoke_keys']:
            raise ValueError('Frozen final-test membership or smoke keys changed.')
        stage_tasks(public, value['smoke_keys'], 'smoke')
        remaining = stage_tasks(public, value['smoke_keys'], 'remaining')
        if len(remaining) != 2274 or value.get('remaining_questions') != 2274:
            raise ValueError('Remaining final-test membership is not 2,274.')
    audit = trained_heads(value['training_root'])
    if fingerprint(audit) != value['training_audit_sha256'] or audit['assets'] != value['assets']:
        raise ValueError('Trained-head audit no longer matches this final-test plan.')
    if _exclusion(value['training_root'], public) != value['training_pools_sha256']:
        raise ValueError('Training membership changed relative to the final test.')
    return value, public, references


def authorize_smoke(plan_path, path, run_root, *, expires_at, funding_confirmed=False):
    value, _, _ = check(plan_path)
    if value.get('study') == final_test_sample.STUDY:
        raise ValueError('The 580-question TodyComm plan is not the 12-question smoke.')
    expiry = live.timestamp(expires_at)
    if not funding_confirmed or not live.now() < expiry <= live.now()+timedelta(hours=24):
        raise ValueError('The final-test smoke requires explicit funding and an expiry within 24 hours.')
    receipt = dict(schema_version=1, phase='final_test', stage='smoke', plan_id=value['plan_id'],
                   run_root=str(Path(run_root).resolve()), budget_nano_usd=value['smoke_budget_nano_usd'],
                   max_calls=value['max_smoke_calls'], funding_confirmed=True, remaining_authorized=False,
                   issued_at=live.now().isoformat(), expires_at=expires_at)
    receipt['sha256'] = fingerprint(receipt)
    if Path(path).exists():
        raise ValueError('Receipt exists; never overwrite authorization.')
    publish(path, receipt)
    return receipt


def authorize_poster(plan_path, path, run_root, *, expires_at, funding_confirmed=False):
    """Authorize the locked 120 poster questions at the smoke per-question budget."""
    value, public, _ = check(plan_path)
    if value.get('study') == final_test_sample.STUDY:
        raise ValueError('The 580-question TodyComm plan is not the poster subset.')
    stage_tasks(public, value['smoke_keys'], 'poster')
    expiry = live.timestamp(expires_at)
    if not funding_confirmed or not live.now() < expiry <= live.now()+timedelta(hours=24):
        raise ValueError('The poster subset requires explicit funding and an expiry within 24 hours.')
    receipt = dict(schema_version=1, phase='final_test', stage='poster', plan_id=value['plan_id'],
                   run_root=str(Path(run_root).resolve()), budget_nano_usd=value['smoke_budget_nano_usd']*10,
                   max_calls=2880, funding_confirmed=True, remaining_authorized=False,
                   issued_at=live.now().isoformat(), expires_at=expires_at)
    receipt['sha256'] = fingerprint(receipt)
    if Path(path).exists():
        raise ValueError('Receipt exists; never overwrite authorization.')
    publish(path, receipt)
    return receipt


def authorize_sample(plan_path, path, run_root, *, expires_at, funding_confirmed=False):
    """Authorize the locked 580 questions at the scaled smoke ceiling. This is a separate receipt."""
    value, public, _ = check(plan_path)
    if value.get('study') != final_test_sample.STUDY:
        raise ValueError('Sample authorization requires the 580-question TodyComm plan.')
    sample_tasks(public, value['selected_keys'])
    expiry = live.timestamp(expires_at)
    if not funding_confirmed or not live.now() < expiry <= live.now()+timedelta(hours=24):
        raise ValueError('The 580-question sample requires explicit funding and an expiry within 24 hours.')
    receipt = dict(schema_version=1, phase='final_test', stage='sample', plan_id=value['plan_id'],
                   run_root=str(Path(run_root).resolve()), budget_nano_usd=value['sample_budget_nano_usd'],
                   max_calls=value['nominal_calls'], funding_confirmed=True, remaining_authorized=False,
                   issued_at=live.now().isoformat(), expires_at=expires_at)
    receipt['sha256'] = fingerprint(receipt)
    if Path(path).exists():
        raise ValueError('Receipt exists; never overwrite authorization.')
    publish(path, receipt)
    return receipt


def _receipt(value, receipt, root):
    stage = receipt.get('stage')
    if stage == 'sample':
        expected_budget = value['sample_budget_nano_usd']
        expected_calls = value['nominal_calls']
    elif stage == 'smoke':
        expected_budget = value['smoke_budget_nano_usd']
        expected_calls = 288
    elif stage == 'poster':
        expected_budget = value['smoke_budget_nano_usd']*10
        expected_calls = 2880
    else:
        expected_budget = None
        expected_calls = None
    if (receipt.get('schema_version') != 1 or receipt.get('phase') != 'final_test' or stage not in {'smoke','poster','sample'} or
            receipt.get('remaining_authorized') is not False or
            receipt.get('sha256') != fingerprint({k: v for k, v in receipt.items() if k != 'sha256'}) or
            receipt.get('plan_id') != value['plan_id'] or receipt.get('run_root') != str(Path(root).resolve()) or
            receipt.get('budget_nano_usd') != expected_budget or receipt.get('max_calls') != expected_calls or
            receipt.get('funding_confirmed') is not True or
            not live.timestamp(receipt['issued_at']) <= live.now() < live.timestamp(receipt['expires_at'])):
        raise ValueError('Missing, expired, or mismatched final-test receipt.')


def failure_recovery(root):
    path = Path(root)/'failure_recovery.json'
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    expected = {'schema_version','plan_id','attempt','slot','request_sha256','failed_event_sha256',
                'retained_reservation_nano_usd','provider_error_category','committed_response_cap'}
    if (set(value) != expected or value['schema_version'] != 1 or value['provider_error_category'] != 'connection_or_timeout' or
            value['committed_response_cap'] != 288 or type(value['retained_reservation_nano_usd']) is not int):
        raise ValueError('Invalid smoke failure-recovery record.')
    return value


def prepare_failure_recovery(root):
    """Record the one stopped call. This does not dispatch or rewrite the journal."""
    root = Path(root)
    value = json.loads((root/'plan.json').read_text())
    execution = json.loads((root/'execution.json').read_text())
    state = Ledger(root, value['plan_id'], execution['config']).inspect()
    failed = [(attempt, row) for attempt, row in state['attempts'].items() if row['status'] != 'response']
    if (len(failed) != 1 or failed[0][1]['status'] != 'failed' or failed[0][1]['outcome'].get('usage') is not None or
            failed[0][1]['outcome'].get('provider_error_category') != 'connection_or_timeout' or
            state['unknown_usage_attempts'] != 1 or state['bound_violations'] or state['model_errors']):
        raise ValueError('Recovery requires exactly one connection-timeout with unknown usage.')
    attempt, row = failed[0]
    record = dict(schema_version=1, plan_id=value['plan_id'], attempt=attempt, slot=row['start']['slot'],
                  request_sha256=row['start']['request_sha256'], failed_event_sha256=row['outcome']['sha256'],
                  retained_reservation_nano_usd=row['start']['reservation'],
                  provider_error_category='connection_or_timeout', committed_response_cap=288)
    path = root/'failure_recovery.json'
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError('Failure-recovery record differs from the stopped call.')
    publish(path, record)
    return record


class RecoveryCaller(all_six.SmokeCaller):
    """The retained timeout occupies one attempt and is not a committed response."""

    def call(self, backend, prompt, *, context, max_output_tokens):
        slot = f"{context['task_key']}/round/{context['round']}/agent/{context['agent']}"
        state = self.ledger.inspect()
        if slot not in state['responses'] and len(state['attempts']) >= self.max_calls + 1:
            raise RuntimeError('Physical-attempt cap reached before dispatch.')
        previous = self.max_calls
        self.max_calls = previous + 1
        try:
            return super().call(backend, prompt, context=context, max_output_tokens=max_output_tokens)
        finally:
            self.max_calls = previous


class RecoveryLedger(Ledger):
    """Keep the unknown charge reserved and allow one exact replacement."""

    def __init__(self, root, identity, config, recovery):
        self.recovery = recovery
        self.acknowledged_failures = (recovery,)
        super().__init__(root, identity, config)

    def _check_failure(self, state):
        row = state['attempts'].get(self.recovery['attempt'])
        if (row is None or row['status'] != 'failed' or row['outcome'].get('usage') is not None or
                row['outcome']['sha256'] != self.recovery['failed_event_sha256'] or
                row['start']['slot'] != self.recovery['slot'] or
                row['start']['request_sha256'] != self.recovery['request_sha256'] or
                row['start']['reservation'] != self.recovery['retained_reservation_nano_usd'] or
                state['unknown_usage_attempts'] != 1 or state['blocking_unknown_usage_attempts'] != 1):
            raise ValueError('Retained smoke failure no longer matches its recovery record.')

    def inspect(self):
        state = super().inspect()
        self._check_failure(state)
        state['blocking_unknown_usage_attempts'] -= 1
        return state

    def call(self, slot, request, backend, *, restart=False, pacing=None):
        from dataclasses import asdict
        if slot == self.recovery['slot'] and object_hash(asdict(request)) != self.recovery['request_sha256']:
            raise ValueError('Replacement request differs from the failed smoke call.')
        parent = super().inspect()['latest'].get(slot)
        return super().call(slot, request, backend, restart=parent == self.recovery['attempt'], pacing=pacing)


def _account_ok(state, budget, recovery=None, attempt_limit=288):
    failed = [row for row in state['attempts'].values() if row['status'] != 'response']
    limit = attempt_limit if recovery is None else attempt_limit + 1
    if recovery is None and (failed or state['unknown_usage_attempts'] or state['blocking_unknown_usage_attempts']):
        raise ValueError('Unknown/ambiguous/failed dispatch blocks further execution.')
    if recovery is not None and (len(failed) != 1 or state['unknown_usage_attempts'] != 1 or
                                 state['blocking_unknown_usage_attempts'] != 0):
        raise ValueError('Smoke recovery no longer matches its one retained failure.')
    if (state['bound_violations'] or state['model_errors'] or len(state['attempts']) > limit or
            state['known_cost_nano_usd'] + state['reserved_exposure_nano_usd'] > budget):
        raise ValueError('Unknown/ambiguous/failed dispatch or exceeded bound blocks further execution.')


def run(plan_path, receipt_path, root, *, stage='smoke'):
    root = Path(root)
    recovery = failure_recovery(root)
    value, public, references = check(plan_path, current=recovery is None)
    if value.get('study') == final_test_sample.STUDY:
        if stage != 'sample':
            raise ValueError('The 580-question TodyComm plan runs with stage sample. Smoke, poster, and the remaining 2,274 are refused.')
        if recovery is not None:
            raise ValueError('Smoke failure recovery does not apply to the 580-question plan.')
        selected = sample_tasks(public, value['selected_keys'])
        budget = value['sample_budget_nano_usd']
        call_cap = value['nominal_calls']
        caller_cls = all_six.Caller
    else:
        selected = stage_tasks(public, value['smoke_keys'], stage)
        if any(row['key'] in value['smoke_keys'] for row in selected) and stage == 'remaining':
            raise ValueError('Smoke items cannot be rerun.')
        if stage == 'remaining':
            raise ValueError('The remaining 2,274 final-test questions are not authorized.')
        if stage not in {'smoke','poster'}:
            raise ValueError('Final-test execution requires the smoke stage or the locked poster subset.')
        budget = value['smoke_budget_nano_usd'] if stage == 'smoke' else value['smoke_budget_nano_usd']*10
        call_cap = 288 if stage == 'smoke' else 2880
        caller_cls = RecoveryCaller if recovery else (all_six.SmokeCaller if stage == 'smoke' else all_six.Caller)
    receipt = json.loads(Path(receipt_path).read_text())
    root = Path(root)
    _receipt(value, receipt, root)
    check_regression(value['encoder_root'])
    controller = value['controller']
    with writer(root):
        publish(root/'plan.json', value)
        publish(root/'authorizations'/(receipt['sha256']+'.json'), receipt)
        caller_budget = budget if stage == 'sample' else None
        caller = caller_cls(root, value['plan_id'], _caller_config(value, caller_budget), max_calls=call_cap, simulated=False)
        if recovery:
            caller.ledger = RecoveryLedger(root, value['plan_id'], _caller_config(value), recovery)
        caller.pacing = RollingBudget(value['scheduling'], value['plan_id'], guard=lambda: caller.authorization_check())
        caller.authorized_plan = value
        caller.receipt = receipt
        caller.authorization_check = lambda: _receipt(value, receipt, root)
        _account_ok(caller.ledger.inspect(), receipt['budget_nano_usd'], recovery, attempt_limit=call_cap)
        pending = [row for row in selected if not (root/'results'/(fingerprint(row['key'])+'.json')).exists() or
                   (row['answer_format'] == 'code' and not (root/'code_scores'/(fingerprint(row['key'])+'.json')).exists())]
        if not pending:
            return report(root)
        raw = None
        try:
            from dotenv import load_dotenv
            from .backend import OpenAIBackend
            load_dotenv(ROOT/'.env')
            raw = OpenAIBackend(api_key=os.environ.get('OPENAI_API_KEY'))
            class AuthorizedBackend:
                simulated = False
                model = controller['model']
                last_response = None
                def generate_request(self, request):
                    _receipt(value, receipt, root)
                    try:
                        return raw.generate_request(request)
                    finally:
                        self.last_response = raw.last_response
            encoder = MiniLMEncoder(value['encoder_root'])
            policies = all_six._load_policies(value)
            settings = Settings(**controller['settings'])
            evaluator = ContainerEvaluator(value['evaluator'])
            for row in selected:
                key = row['key']
                result_path = root/'results'/(fingerprint(key)+'.json')
                if not result_path.exists():
                    head = controller['support'][row['benchmark']]['policy_head']
                    kwargs = {'code_adaptation': controller['code_adaptation']} if row['answer_format'] == 'code' else {}
                    result = run_episode(Task.from_dict(row), AuthorizedBackend(), policies[head], encoder, caller,
                                        settings=settings, **kwargs)
                    publish(result_path, result)
                if row['answer_format'] == 'code' and not (root/'code_scores'/(fingerprint(key)+'.json')).exists():
                    scored = score_episode(root, key, references[key], value['evaluator'], evaluator=evaluator,
                                           ledger=caller.ledger, splits=('test',))
                    if scored['correct'] is None:
                        raise RuntimeError('Code scoring pending; generation preserved.')
            return report(root)
        except all_six.PlannedInterruption:
            return dict(status='interrupted_for_recovery_verification', run_root=str(root.resolve()),
                        accounting=all_six._accounting(caller.ledger.inspect()))
        finally:
            if raw is not None:
                raw.close()


def report(root):
    root = Path(root)
    value = json.loads((root/'plan.json').read_text())
    if value.get('kind') != 'final_test' or value.get('plan_id') != fingerprint({k: v for k, v in value.items() if k != 'plan_id'}):
        raise ValueError('Not a TodyComm final-test run.')
    _manifest, public, references = final_cohort.check(value['cohort_dir'], current=False)
    sample = value.get('study') == final_test_sample.STUDY
    selected = sample_tasks(public, value['selected_keys']) if sample else stage_tasks(public, value['smoke_keys'], 'smoke')
    budget = value['sample_budget_nano_usd'] if sample else value['smoke_budget_nano_usd']
    attempt_limit = value['nominal_calls'] if sample else 288
    execution = json.loads((root/'execution.json').read_text())
    recovery = failure_recovery(root)
    ledger = (RecoveryLedger(root, value['plan_id'], execution['config'], recovery) if recovery else
              Ledger(root, value['plan_id'], execution['config']))
    state = ledger.inspect()
    _account_ok(state, budget, recovery, attempt_limit=attempt_limit)
    outcomes = []
    for row in selected:
        path = root/'results'/(fingerprint(row['key'])+'.json')
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        if result['task'] != row:
            raise ValueError('Saved output task differs from the frozen final-test item.')
        if row['answer_format'] == 'code':
            score_path = root/'code_scores'/(fingerprint(row['key'])+'.json')
            if not score_path.exists():
                continue
            score = json.loads(score_path.read_text())
            correct = score['correct']
        else:
            from .aggregation import aggregate
            from .training import reward
            final = aggregate([item['answer'] for item in result['trace'][-1]['outputs']], result['final_potentials'],
                              tau=result['binding']['settings']['tau'], answer_format=row['answer_format'],
                              option_labels=row['option_labels'])
            if final != result['final']:
                raise ValueError('Final vote differs from the committed result.')
            correct = bool(reward(Task.from_dict(row), final['prediction'], references[row['key']]))
        outcomes.append(dict(key=row['key'], benchmark=row['benchmark'], correct=correct, logical_calls=result['logical_calls']))
    scope = 'final_test_sample_580_v1' if sample else 'final_test_2286_first_two_per_benchmark_not_the_historical_validation_twelve'
    return dict(plan_id=value['plan_id'], scope=scope,
                complete=len(outcomes) == (580 if sample else 12), outcomes=outcomes, accounting=all_six._accounting(state),
                remaining_questions=0 if sample else 2274, remaining_authorized=False, simulated=False, official_parity=False,
                scores_used_for_tuning=False)


def verify_resume(plan_path, root):
    root = Path(root)
    if json.loads((root/'plan.json').read_text()).get('study') == final_test_sample.STUDY:
        raise ValueError('The 12-question resume check does not apply to the 580-question plan.')
    before = report(root)
    if not before['complete']:
        raise ValueError('Smoke must be complete before the credential-free replay.')
    value = json.loads((root/'plan.json').read_text())
    marker = json.loads((root/'interruption_probe.json').read_text())
    events = digest(root/'calls.jsonl')
    execution = json.loads((root/'execution.json').read_text())
    response = Ledger(root, value['plan_id'], execution['config']).inspect()['responses'][marker['slot']]
    if response['sha256'] != marker['response_sha256'] or response['attempt'] != marker['attempt']:
        raise ValueError('The interrupted response was replaced or lost.')
    _, public, _references = check(plan_path, current=False)
    selected = stage_tasks(public, value['smoke_keys'], 'smoke')
    controller = value['controller']
    with writer(root):
        caller = all_six.Caller(root, value['plan_id'], execution['config'], max_calls=288, simulated=False)
        caller.authorization_check = lambda: (_ for _ in ()).throw(RuntimeError('Replay cannot dispatch.'))
        encoder = MiniLMEncoder(value['encoder_root'])
        policies = all_six._load_policies(value)
        settings = Settings(**controller['settings'])
        for row in selected:
            head = controller['support'][row['benchmark']]['policy_head']
            kwargs = {'code_adaptation': controller['code_adaptation']} if row['answer_format'] == 'code' else {}
            result = run_episode(Task.from_dict(row), None, policies[head], encoder, caller, settings=settings, **kwargs)
            if result != json.loads((root/'results'/(fingerprint(row['key'])+'.json')).read_text()):
                raise ValueError('Credential-free episode replay differs.')
    after = report(root)
    if before != after or events != digest(root/'calls.jsonl'):
        raise ValueError('Replay changed calls, expenditure, or outcomes.')
    result = dict(plan_id=value['plan_id'], journal_sha256=events, credential_free_replay=True,
                  no_duplicate_dispatch=True, interrupted_response_preserved=True,
                  physical_calls=after['accounting']['physical_calls'], known_cost_nano_usd=after['accounting']['known_cost_nano_usd'])
    publish(root/'resume_verification.json', result)
    return result


def review(root, *, reviewed_by):
    """Operational acceptance only. Scores do not change weights, prompts, or selections."""
    if not isinstance(reviewed_by, str) or not reviewed_by.strip():
        raise ValueError('An explicit reviewer identity is required.')
    root = Path(root)
    if json.loads((root/'plan.json').read_text()).get('study') == final_test_sample.STUDY:
        raise ValueError('The 12-question smoke review does not apply to the 580-question plan.')
    result = report(root)
    verification = json.loads((root/'resume_verification.json').read_text())
    if not result['complete'] or result['scores_used_for_tuning'] or not verification['credential_free_replay']:
        raise ValueError('Review requires a complete smoke and a credential-free resume check.')
    if digest(root/'calls.jsonl') != verification['journal_sha256']:
        raise ValueError('Smoke journal changed after resume verification.')
    decision = dict(run_root=str(root.resolve()), plan_id=result['plan_id'], journal_sha256=verification['journal_sha256'],
                    reviewed_by=reviewed_by, accepted=True, scope='operational_only_no_tuning',
                    remaining_authorized=False, scores_used_for_tuning=False)
    publish(root/'smoke_review.json', decision)
    return decision
