"""Explicit faster execution epoch over unchanged paid training evidence.

Preparation is keyless. An unknown-usage replacement needs an exact-slot local
operator receipt. The original failed event, full reservation, plan, execution
binding, snapshots, weights and all earlier journal bytes remain unchanged.
"""
from datetime import timedelta
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import time

from ...method_execution import Ledger, writer
from ...arithmetic_data import object_hash
from ...code_evaluator import preflight, ContainerEvaluator
from . import all_six, live, pools_v2
from .encoder import verify_artifacts, check_regression, MiniLMEncoder
from .pacing import load_policy, RollingBudget
from .plan import ROOT, digest
from .recovery import Caller, publish
from .schemas import fingerprint, Settings, integer
from .training import train
from .code_scoring import score_episode
from .cached_ledger import CachedAccountingLedger


def dispositions(value):
    return value.get('failure_dispositions', [value['failure']])


class StopRequested(RuntimeError):
    """Stop before a new reservation; already dispatched calls finish durably."""


def check_stop(value):
    if value.get('stop_file') and Path(value['stop_file']).exists():
        raise StopRequested('Operator stop requested between committed calls; paid evidence preserved.')


class StopAwareBudget(RollingBudget):
    def __init__(self,value,receipt):
        self.value,self.receipt=value,receipt
        super().__init__(value['scheduling'],value['plan_id'],sleep=self._sleep,guard=self._guard)
    def _guard(self):
        validate_receipt(self.value,self.receipt)
        check_stop(self.value)
    def _sleep(self,delay):
        deadline=time.monotonic()+delay
        while True:
            self._guard()
            left=deadline-time.monotonic()
            if left<=0: return
            time.sleep(min(.25,left))


@contextmanager
def _stop_signals(value):
    if not value.get('stop_file'):
        yield
        return
    old={}
    def request_stop(*_): Path(value['stop_file']).touch()
    try:
        for number in (signal.SIGINT,signal.SIGTERM):
            old[number]=signal.signal(number,request_stop)
        yield
    finally:
        for number,handler in old.items(): signal.signal(number,handler)


def _failures(state):
    rows=[(key,a) for key,a in state['attempts'].items() if a['status']!='response']
    if (not rows or any(a['status']!='failed' or a['outcome'].get('usage') is not None for _,a in rows)
            or state['unknown_usage_attempts']!=len(rows) or state['bound_violations'] or state['model_errors']):
        raise ValueError('Recovery requires stopped usage-unknown failures only; unresolved or invalid evidence blocks it.')
    return [dict(attempt=key,slot=a['start']['slot'],failed_event_sha256=a['outcome']['sha256'],
        request_sha256=a['start']['request_sha256'],retained_reservation_nano_usd=a['start']['reservation']) for key,a in rows]


def _preserved(value):
    import hashlib
    root=Path(value['origin_root'])
    for name,expected in value['preserved_files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid preserved artifact path.')
        p=root/relative
        if name=='calls.jsonl':
            with p.open('rb') as handle: actual=hashlib.sha256(handle.read(value['original_journal_bytes'])).hexdigest()
        else: actual=digest(p)
        if actual!=expected: raise ValueError('Preserved paid evidence changed: '+name)


def _registry(root):
    """Verify append-only epoch registrations using their own frozen sources."""
    root=Path(root).resolve()
    first=root/'continuation.json'
    files=([first] if first.exists() else [])+sorted((root/'execution_epochs').glob('epoch_*.json'))
    entries=[]
    for index,path in enumerate(files,1):
        if index>1 and path.name!=f'epoch_{index:06d}.json':
            raise ValueError('Execution epoch registry is not contiguous.')
        entry=json.loads(path.read_text())
        old=_read(entry['plan_path'])
        if (entry['plan_id']!=old['plan_id'] or old['origin_root']!=str(root)
                or entry['authorization_sha256']!=digest(entry['authorization_path'])):
            raise ValueError('Historical execution epoch binding changed.')
        frozen=Path(entry.get('source_root',str(Path(entry['plan_path']).resolve().parent/'execution_source')))
        for name,expected in old['source_files'].items():
            if digest(frozen/name)!=expected: raise ValueError('Historical execution source changed: '+name)
        validate_receipt(old,json.loads(Path(entry['authorization_path']).read_text()),dispatch=False)
        _preserved(old)
        if old['schema_version']==2:
            if old['epoch_index']!=index or old['prior_epoch']!=(entries[-1] if entries else None):
                raise ValueError('Execution epoch predecessor changed.')
        elif index!=1:
            raise ValueError('Legacy execution epoch is only valid as the first epoch.')
        entries.append(entry)
    return entries


def sources():
    return all_six.source_files() | {'configs/openai_rate_limits.json': digest(ROOT/'configs/openai_rate_limits.json')}


def _origin(root):
    root = Path(root)
    origin = json.loads((root/'plan.json').read_text())
    all_six._identity(origin, current=False)
    if origin['kind'] != 'training' or origin['simulated'] is not False:
        raise ValueError('Only real all-six training can be continued.')
    execution = json.loads((root/'execution.json').read_text())
    if (execution['identity'] != origin['plan_id'] or execution['simulated'] is not False
            or execution['config'] != live.caller_config(origin)
            or execution['max_calls'] != origin['max_calls']):
        raise ValueError('Original execution binding changed.')
    return origin, execution


def _validate_failure(state, expected=None):
    failed = [(key, a) for key, a in state['attempts'].items() if a['status'] != 'response']
    if (len(failed) != 1 or failed[0][1]['status'] != 'failed'
            or failed[0][1]['outcome'].get('usage') is not None
            or state['unknown_usage_attempts'] != 1 or state['bound_violations'] or state['model_errors']):
        raise ValueError('Recovery requires exactly one stopped, failed usage-unknown attempt.')
    attempt, row = failed[0]
    value = dict(attempt=attempt, slot=row['start']['slot'],
                 failed_event_sha256=row['outcome']['sha256'],
                 request_sha256=row['start']['request_sha256'],
                 retained_reservation_nano_usd=row['start']['reservation'])
    if expected is not None and value != expected:
        raise ValueError('Failed request differs from the exact recovery binding.')
    return value


def prepare(path, run_root, *, origin_source_root, origin_authorization):
    root, source, path = Path(run_root).resolve(), Path(origin_source_root).resolve(), Path(path)
    if path.exists():
        raise ValueError('Continuation exists; preserve it and its execution epoch.')
    if (root/'writer.lock').exists():
        raise ValueError('Training writer is locked; do not prepare a competing continuation.')
    origin, execution = _origin(root)
    for name, expected in origin['source_files'].items():
        if digest(source/name) != expected:
            raise ValueError('Original source capsule no longer matches its paid plan.')
    receipt_path = Path(origin_authorization).resolve()
    receipt = json.loads(receipt_path.read_text())
    all_six.validate_receipt(origin, receipt, root)
    pools = pools_v2.check(origin['pools_path'], allow_relocated_profile=True)
    if pools['sha256'] != origin['pools_sha256']:
        raise ValueError('Original training membership changed.')
    state = Ledger(root, origin['plan_id'], execution['config']).inspect()
    failures = _failures(state)
    history=_registry(root)
    prior=history[-1] if history else None
    inherited=dispositions(_read(prior['plan_path'])) if prior else []
    if failures[:-1]!=inherited:
        raise ValueError('A new epoch must acknowledge exactly one new failure beyond its verified predecessor.')
    failure=failures[-1]
    uncommitted={f['slot'] for f in failures if f['slot'] not in state['responses']}
    if uncommitted!={failure['slot']} or state['latest'][failure['slot']]!=failure['attempt']:
        raise ValueError('Recovery replacement is not the exact outstanding failed slot.')
    preflight(origin['evaluator'])
    if verify_artifacts(origin['encoder_root']) != origin['encoder_identity']:
        raise ValueError('Original encoder changed.')
    # Existing immutable artifact bytes, including partially completed episodes,
    # are bound to this epoch. New snapshots/checkpoints may be appended only.
    inventory = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*'))
                 if p.is_file() and p.name != 'writer.lock'}
    journal = root/'calls.jsonl'
    value = dict(schema_version=2, kind='todycomm_training_execution_continuation_v2',
        origin_root=str(root), origin_plan_id=origin['plan_id'],
        origin_source_root=str(source), origin_authorization=str(receipt_path),
        origin_authorization_sha256=digest(receipt_path),
        source_files=sources(), versions=live.versions(), scheduling=load_policy(),
        preserved_files=inventory, original_journal_bytes=journal.stat().st_size,
        original_journal_sha256=digest(journal), failure=failure,failure_dispositions=failures,
        epoch_index=len(history)+1,prior_epoch=prior,
        stop_file=str((path.resolve().parent/'stop_after_call').resolve()),
        accounting_implementation='incremental_verified_shared_ledger_v1',
        budget_nano_usd=origin['budget_nano_usd'], max_calls=origin['max_calls']+len(failures),
        original_accounting=all_six._accounting(state),
        state_migration='none_original_execution_and_recurrent_bindings_retained',
        retry_scope='one_explicit_replacement_of_exact_failed_attempt',
        simulated=False, official_parity=False)
    value['plan_id'] = fingerprint(value)
    publish(path/'manifest.json', value)
    return value


def _read(path):
    value = json.loads((Path(path)/'manifest.json').read_text())
    kinds={1:'todycomm_training_execution_continuation_v1',2:'todycomm_training_execution_continuation_v2'}
    if (value.get('schema_version') not in kinds or value.get('kind') != kinds[value['schema_version']]
            or value.get('simulated') is not False
            or value.get('plan_id') != fingerprint({k:v for k,v in value.items() if k != 'plan_id'})):
        raise ValueError('Invalid continuation plan identity.')
    if value['schema_version']==2:
        integer(value['epoch_index'],'execution epoch index',1)
        rows=dispositions(value)
        if (not isinstance(rows,list) or not rows or value['failure']!=rows[-1]
                or len({f['attempt'] for f in rows})!=len(rows)):
            raise ValueError('Invalid retained-failure disposition sequence.')
    return value


def summary(value):
    return {k:value[k] for k in ('plan_id','kind','origin_root','origin_plan_id','failure',
        'budget_nano_usd','max_calls','scheduling','state_migration')} | dict(
        preserved_file_count=len(value['preserved_files']),
        original_journal_sha256=value['original_journal_sha256'],
        retained_unknown_count=len(dispositions(value)),
        total_retained_reservation_nano_usd=sum(f['retained_reservation_nano_usd'] for f in dispositions(value)),
        epoch_index=value.get('epoch_index',1))


def check(path, *, assets=True):
    value = _read(path)
    if value['source_files'] != sources() or value['versions'] != live.versions() or value['scheduling'] != load_policy():
        raise ValueError('Continuation sources, packages or rate policy changed; preserve the old epoch.')
    root = Path(value['origin_root'])
    origin, execution = _origin(root)
    if (origin['plan_id'] != value['origin_plan_id'] or origin['budget_nano_usd'] != value['budget_nano_usd']
            or value['max_calls'] != origin['max_calls']+len(dispositions(value))
            or value['preserved_files']['calls.jsonl'] != value['original_journal_sha256']
            or digest(value['origin_authorization']) != value['origin_authorization_sha256']):
        raise ValueError('Continuation changed original identity, funding or one-call allowance.')
    for name, expected in origin['source_files'].items():
        if digest(Path(value['origin_source_root'])/name) != expected:
            raise ValueError('Original source capsule changed after continuation preparation.')
    _preserved(value)
    if value['schema_version']==2:
        history=_registry(root)
        index=value['epoch_index']
        if (not 1<=index<=len(history)+1 or value['prior_epoch']!=(history[index-2] if index>1 else None)
                or (index<=len(history) and history[index-1]['plan_id']!=value['plan_id'])
                or value['accounting_implementation']!='incremental_verified_shared_ledger_v1'):
            raise ValueError('Fresh execution epoch does not follow its preserved predecessor.')
    with (root/'calls.jsonl').open('rb') as handle:
        handle.seek(value['original_journal_bytes'])
        tail = handle.read().decode()
    for line in tail.splitlines():
        event = json.loads(line)
        if event['event'] == 'dispatched' and event.get('execution_epoch') != value['plan_id']:
            raise ValueError('A continued dispatch lacks its fresh execution-epoch identity.')
    state = Ledger(root, origin['plan_id'], execution['config']).inspect()
    if _failures(state)!=dispositions(value):
        raise ValueError('Unknown failures differ from the exact execution disposition list.')
    if assets:
        pools = pools_v2.check(origin['pools_path'], allow_relocated_profile=True)
        if pools['sha256'] != origin['pools_sha256']:
            raise ValueError('Frozen train/development membership changed.')
        if verify_artifacts(origin['encoder_root']) != origin['encoder_identity']:
            raise ValueError('Encoder changed.')
        preflight(origin['evaluator'])
        live._pricing(origin['pricing'])
    return value


def authorize(path, output, *, expires_at, confirm_funding=False, confirm_ambiguous_replacement=False):
    value = check(path)
    if not confirm_funding or not confirm_ambiguous_replacement:
        raise ValueError('Explicit funding and exact ambiguous-request replacement approval are required.')
    expiry = live.timestamp(expires_at)
    if not live.now() < expiry <= live.now()+timedelta(hours=168):
        raise ValueError('Continuation receipt expiry must be within seven days.')
    receipt = dict(schema_version=value['schema_version'], plan_id=value['plan_id'], origin_root=value['origin_root'],
        budget_nano_usd=value['budget_nano_usd'], max_calls=value['max_calls'],
        failure=value['failure'], retain_unknown_reservation=True, replace_exact_failed_slot=True,
        funding_confirmed=True, issued_at=live.now().isoformat(), expires_at=expires_at)
    if value['schema_version']==2: receipt['failure_dispositions']=dispositions(value)
    receipt['sha256'] = fingerprint(receipt)
    publish(output, receipt)
    return receipt


def validate_receipt(value, receipt, *, dispatch=True):
    if (receipt.get('sha256') != fingerprint({k:v for k,v in receipt.items() if k != 'sha256'})
            or receipt.get('schema_version') != value.get('schema_version',1) or receipt.get('plan_id') != value['plan_id']
            or receipt.get('origin_root') != value['origin_root']
            or receipt.get('budget_nano_usd') != value['budget_nano_usd']
            or receipt.get('max_calls') != value['max_calls'] or receipt.get('failure') != value['failure']
            or any(receipt.get(k) is not True for k in
                   ('retain_unknown_reservation','replace_exact_failed_slot','funding_confirmed'))):
        raise ValueError('Missing exact continuation funding/disposition receipt.')
    if value.get('schema_version')==2 and receipt.get('failure_dispositions')!=dispositions(value):
        raise ValueError('Continuation receipt omitted or changed a retained unknown charge.')
    issued, expiry = live.timestamp(receipt['issued_at']), live.timestamp(receipt['expires_at'])
    if not issued <= live.now() or not timedelta(0) < expiry-issued <= timedelta(hours=168):
        raise ValueError('Invalid continuation authorization timestamps.')
    if dispatch and not live.now() < expiry:
        raise ValueError('Continuation authorization expired before dispatch.')


class ContinuationLedger(CachedAccountingLedger):
    def __init__(self, root, origin, execution, value, receipt):
        validate_receipt(value, receipt, dispatch=False)
        self.epoch, self.receipt = value, receipt
        self.pacing = (StopAwareBudget(value,receipt) if value.get('schema_version')==2
                       else RollingBudget(value['scheduling'],value['plan_id']))
        super().__init__(root, origin['plan_id'], execution['config'])

    def inspect(self):
        state = dict(super().inspect())
        for failure in dispositions(self.epoch):
            row = state['attempts'].get(failure['attempt'])
            if (row is None or row['status'] != 'failed' or row['outcome']['sha256'] != failure['failed_event_sha256']
                or row['start']['slot'] != failure['slot'] or row['outcome'].get('usage') is not None
                or row['start']['reservation'] != failure['retained_reservation_nano_usd']):
                raise ValueError('Disposition does not match the unchanged failed request.')
        # The unknown charge remains unknown and held. Only this acknowledged
        # historical failure stops blocking this separately funded execution epoch.
        state['blocking_unknown_usage_attempts'] -= len(dispositions(self.epoch))
        return state

    def call(self, slot, request, backend, *, restart=False, pacing=None):
        validate_receipt(self.epoch, self.receipt)
        state = self.inspect()
        parent = state['latest'].get(slot)
        replace = parent == self.epoch['failure']['attempt'] and slot == self.epoch['failure']['slot']
        if replace:
            # The shared journal uses a different JSON convention from TodyComm
            # manifests. Match its exact dataclass request hash.
            from dataclasses import asdict
            if object_hash(asdict(request)) != self.epoch['failure']['request_sha256']:
                raise ValueError('Replacement request differs from the failed request.')
        return super().call(slot, request, backend, restart=replace, pacing=self.pacing)


def safe(state, value):
    failures=dispositions(value)
    allowed={f['attempt'] for f in failures}
    held=sum(f['retained_reservation_nano_usd'] for f in failures)
    if (state['blocking_unknown_usage_attempts'] or state['bound_violations'] or state['model_errors']
            or state['unknown_usage_attempts'] != len(failures)
            or any(a['status'] != 'response' and key not in allowed for key,a in state['attempts'].items())
            or len(state['attempts']) > value['max_calls']
            or state['reserved_exposure_nano_usd'] != held
            or state['known_cost_nano_usd']+state['reserved_exposure_nano_usd'] > value['budget_nano_usd']):
        raise ValueError('Unexpected ambiguity, failure, exposure or bound blocks continued execution.')


def context(root, *, assets=True):
    root = Path(root)
    entries=_registry(root)
    if not entries:
        return None
    entry=entries[-1]
    value = check(entry['plan_path'], assets=assets)
    receipt = json.loads(Path(entry['authorization_path']).read_text())
    validate_receipt(value, receipt, dispatch=False)
    if (entry['plan_id'] != value['plan_id'] or value['origin_root'] != str(root.resolve())
            or entry['authorization_sha256'] != digest(entry['authorization_path'])):
        raise ValueError('Continuation registry binding changed.')
    origin, execution = _origin(root)
    return value, ContinuationLedger(root, origin, execution, value, receipt)


def register(root,plan_path,authorization,value):
    root=Path(root)
    entry=dict(plan_path=str(Path(plan_path).resolve()),plan_id=value['plan_id'],
        authorization_path=str(Path(authorization).resolve()),authorization_sha256=digest(authorization))
    index=value.get('epoch_index',1)
    path=root/'continuation.json' if index==1 else root/'execution_epochs'/f'epoch_{index:06d}.json'
    publish(path,entry)
    return entry


def run(plan_path, authorization):
    value = check(plan_path)
    if 'execution_concurrency' in value:
        raise ValueError('Use the parallel scheduling runner for this execution profile.')
    receipt = json.loads(Path(authorization).read_text())
    validate_receipt(value, receipt)
    check_stop(value)
    root = Path(value['origin_root'])
    origin, execution = _origin(root)
    original_receipt = json.loads(Path(value['origin_authorization']).read_text())
    all_six.validate_receipt(origin, original_receipt, root)
    check_regression(origin['encoder_root'])
    with _stop_signals(value),writer(root):
        register(root,plan_path,authorization,value)
        caller = Caller(root, origin['plan_id'], execution['config'], max_calls=origin['max_calls'], simulated=False)
        caller.ledger = ContinuationLedger(root, origin, execution, value, receipt)
        caller.max_calls = value['max_calls']
        caller.authorized_plan, caller.receipt = origin, original_receipt
        def validate():
            validate_receipt(value, receipt)
            all_six.validate_receipt(origin, original_receipt, root)
        def validate_new_call():
            validate()
            check_stop(value)
        caller.authorization_check = validate_new_call
        safe(caller.ledger.inspect(), value)
        encoder = MiniLMEncoder(origin['encoder_root'])
        evaluator = ContainerEvaluator(origin['evaluator'])
        # All origin/state/source/image/encoder/funding gates precede credentials.
        from .backend import OpenAIBackend
        raw = OpenAIBackend(api_key=os.environ.get('OPENAI_API_KEY'))
        class Backend:
            simulated = False
            model = origin['profile']['model']
            last_response = None
            def generate_request(self, request):
                validate()
                try:
                    return raw.generate_request(request)
                finally:
                    self.last_response = raw.last_response
        backend = Backend()
        try:
            scorer = lambda path,key,ref,cfg: score_episode(path,key,ref,cfg,evaluator=evaluator,ledger=caller.ledger)
            for job in origin['jobs']:
                train(root/'training'/job['head'], origin['pools_path'], encoder=encoder, backend=backend,
                      caller=caller, settings=Settings(**origin['profile']['settings']),
                      evaluator_config=origin['evaluator'], code_scorer=scorer, **job)
            result = all_six.audit_training(root)
            publish(root/'training_audit.json', result)
            return result
        finally:
            raw.close()
