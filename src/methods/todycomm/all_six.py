"""Versioned real training and original 12-question smoke for all six benchmarks.

This workflow does not authorize the other 270 validation questions or final test.
Every preparation action is keyless. Actual dispatch needs a separate bounded,
expiring receipt; unknown or ambiguous charges never authorize regeneration.
"""
from collections import Counter
from datetime import timedelta
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml

from ...code_evaluator import ContainerEvaluator, preflight, evaluator_source_hash
from ...method_execution import writer, Ledger
from . import code, live, pools_v2
from .code_scoring import committed_episode, score_episode
from .encoder import DEFAULT_ROOT, verify_artifacts, check_regression, MiniLMEncoder
from .plan import ROOT, DEFAULT_COHORT, cohort, digest
from .profile import ALL_SIX_PATH, load_profile, identity as profile_identity
from .policy import PotentialNetwork, load_checkpoint
from .recovery import Caller, publish, run_episode, _load_states
from .schemas import Task, Settings, fingerprint, integer
from .training import train, _load_tensor, model_identity, reward

MAX_AUTHORIZATION_HOURS=168


def source_files():
    result=live.sources()
    for name in ('src/humaneval_data.py','src/code_support.py','src/code_evaluator.py','src/bounded_process.py',
                 'configs/humaneval.yaml','configs/humaneval_sources_v2.yaml'):
        result[name]=digest(ROOT/name)
    result['configs/openai_rate_limits.json']=digest(ROOT/'configs/openai_rate_limits.json')
    return result


def evaluator_configuration():
    return yaml.safe_load((ROOT/'configs/humaneval.yaml').read_text())['evaluator']


def jobs():
    expected=[dict(head=head,steps=20,batch_size=32,seed=888,epsilon=.1,gamma=1.,
                 learning_rate=1e-4,evaluate_every=10) for head in load_profile(ALL_SIX_PATH)['policy_heads']]
    value=yaml.safe_load((ROOT/'configs/todycomm/training_v2.yaml').read_text())
    if fingerprint(value['jobs'])!=fingerprint(expected):
        raise ValueError('Default optimizer lock changed; version the training design explicitly.')
    return value['jobs']


def call_cap(pools, requested_jobs):
    cfg=load_profile(ALL_SIX_PATH)
    caps={}
    expected={'head','steps','batch_size','seed','epsilon','gamma','learning_rate','evaluate_every'}
    if len({j['head'] for j in requested_jobs})!=len(requested_jobs) or {j['head'] for j in requested_jobs}!=set(cfg['policy_heads']):
        raise ValueError('All four compatible policy heads are required for all-six training.')
    from .schemas import finite
    for job in requested_jobs:
        if set(job)!=expected: raise ValueError('Every optimizer setting must be explicit.')
        for key in ('steps','batch_size','evaluate_every'): integer(job[key],key,1)
        integer(job['seed'],'seed')
        finite(job['epsilon'],'epsilon',.000001,.499999)
        finite(job['gamma'],'gamma',0,1)
        finite(job['learning_rate'],'learning_rate',1e-12,1)
        rows=[r for r in pools['records'] if cfg['support'][r['task']['benchmark']]['policy_head']==job['head']]
        development=[r for r in rows if r['role']=='development']
        training=[r for r in rows if r['role']=='train']
        required={n for n,s in cfg['support'].items() if s['policy_head']==job['head']}
        if any(not any(r['task']['benchmark']==n and r['role']==role for r in rows) for n in required for role in ('train','development')):
            raise ValueError('Each supported task family requires disjoint fitting and selection questions.')
        if job['steps']*job['batch_size']<len(training):
            raise ValueError('Training job would leave frozen fitting questions unused.')
        evaluations=(job['steps']+job['evaluate_every']-1)//job['evaluate_every']
        if evaluations<2: raise ValueError('Checkpoint selection requires at least two development evaluations.')
        caps[job['head']]=(job['steps']*job['batch_size']+evaluations*len(development))*24
    return caps


def _base(kind,budget,pricing,encoder_root):
    from .pacing import load_policy
    integer(budget,'budget_nano_usd',1)
    cfg=load_profile(ALL_SIX_PATH)
    environment=preflight(evaluator_configuration())
    return dict(schema_version=3,kind=kind,scope='todycomm_all_six_controlled_training_then_original_12_smoke',
                profile=cfg,profile_identity=fingerprint(cfg),encoder_root=str(Path(encoder_root).resolve()),
                encoder_identity=verify_artifacts(encoder_root),budget_nano_usd=budget,pricing=live._pricing(pricing),
                evaluator=environment['settings'],evaluator_source_sha256=environment['evaluator_source_sha256'],
                evaluator_image=environment['image_id'],source_files=source_files(),versions=live.versions(),
                simulated=False,official_parity=False,maximum_authorization_hours=MAX_AUTHORIZATION_HOURS,
                execution_profile='todycomm_account_paced_execution_v1',scheduling=load_policy())


def _finish(path,value):
    path=Path(path)
    if path.exists(): raise ValueError('Prepared stage exists; choose a fresh destination.')
    value['plan_id']=fingerprint(value)
    publish(path/'manifest.json',value)
    return value


def prepare_training(path,pools_path, *, budget_nano_usd,pricing,requested_jobs=None,encoder_root=DEFAULT_ROOT):
    pools=pools_v2.check(pools_path)
    requested_jobs=jobs() if requested_jobs is None else requested_jobs
    caps=call_cap(pools,requested_jobs)
    value=_base('training',budget_nano_usd,pricing,encoder_root)
    value.update(pools_path=str(Path(pools_path).resolve()),pools_sha256=pools['sha256'],jobs=requested_jobs,
                 maximum_calls_by_head=caps,max_calls=sum(caps.values()))
    return _finish(path,value)


class IncompleteEpisode(ValueError):
    pass


def _episode(root,key):
    directory=Path(root)/'episodes'/fingerprint(key)
    if not (directory/'state_0000.json').exists() and list(directory.glob('state_*.json')):
        raise ValueError('Episode initial state is missing; preserve the remaining snapshots.')
    first=json.loads((directory/'state_0000.json').read_text())
    states=_load_states(directory,first['binding'])
    if states[-1]['state']['phase']!='done': raise IncompleteEpisode('An episode is incomplete.')
    result=states[-1]['state']['result']
    if result['binding']!=first['binding'] or result['task']['key']!=key:
        raise ValueError('Episode/result binding mismatch.')
    return result


def audit_training(root, *, current=True):
    root=Path(root)
    from . import continuation
    resumed=continuation.context(root) if (root/'continuation.json').exists() else None
    manifest=json.loads((root/'plan.json').read_text())
    if manifest['schema_version']!=3 or manifest['kind']!='training' or manifest['simulated'] is not False:
        raise ValueError('Expected real all-six training evidence.')
    # A continuation binds fresh executable hashes separately while retaining
    # the original scientific/episode bindings and every historical journal byte.
    _identity(manifest,current=current and resumed is None)
    pools=(pools_v2.check(manifest['pools_path'],allow_relocated_profile=True) if resumed
           else pools_v2.check(manifest['pools_path']))
    if manifest['pools_sha256']!=pools['sha256']: raise ValueError('Training membership identity changed.')
    execution=json.loads((root/'execution.json').read_text())
    if execution['identity']!=manifest['plan_id'] or execution['simulated'] is not False or execution['config']!=live.caller_config(manifest):
        raise ValueError('Training execution/accounting binding differs from the approved plan.')
    state=(resumed[1] if resumed else Ledger(root,manifest['plan_id'],execution['config'])).inspect()
    if resumed: continuation.safe(state,resumed[0])
    else: _safe(state,manifest)
    expected_slots=set()
    assets={}
    cfg=manifest['profile']
    for job in manifest['jobs']:
        head=job['head']
        directory=root/'training'/head
        binding=json.loads((directory/'training.json').read_text())
        selection=json.loads((directory/'selection.json').read_text())
        checkpoint=json.loads((directory/'selected/manifest.json').read_text())
        rows=[r for r in pools['records'] if cfg['support'][r['task']['benchmark']]['policy_head']==head]
        fitting=[r for r in rows if r['role']=='train']
        development=[r for r in rows if r['role']=='development']
        expected_schema=cfg['support'][rows[0]['task']['benchmark']].get('feature_schema',cfg['feature_schema'])
        if (binding['schema_version']!=2 or binding['simulated'] is not False or binding['profile_identity']!=manifest['profile_identity'] or
                binding['pools_sha256']!=pools['sha256'] or binding['encoder_identity']!=manifest['encoder_identity'] or
                binding['model']!=cfg['model'] or binding['settings']!=cfg['settings'] or binding['feature_schema']!=expected_schema or
                any(binding[k]!=v for k,v in job.items()) or selection['training_binding']!=binding or
                selection['membership_sha256']!=pools['sha256'] or selection['audit_sha256']!=fingerprint(pools['audit'])):
            raise ValueError('Training/selection membership, settings or artifact binding mismatch.')
        if checkpoint['provenance']!=dict(kind='declared_trained',training_manifest_sha256=fingerprint(binding),
                exclusion_audit_sha256=fingerprint(pools['audit']),selection_manifest_sha256=fingerprint(selection)):
            raise ValueError('Training provenance is incomplete; fixture checkpoints cannot be promoted.')
        history=selection['history']
        if len(history)!=job['steps']: raise ValueError('Optimizer history is incomplete.')
        development_metrics=[]
        for step,event in enumerate(history):
            if event['step']!=step+1: raise ValueError('Optimizer step sequence differs from its frozen schedule.')
            groups=[('training_rewards',[fitting[(step*job['batch_size']+j)%len(fitting)] for j in range(job['batch_size'])])]
            should_evaluate=(step+1)%job['evaluate_every']==0 or step+1==job['steps']
            if should_evaluate: groups.append(('development_rewards',development))
            for phase,expected_rows in groups:
                audits=event[phase]
                if len(audits)!=len(expected_rows): raise ValueError('Reward history has missing/extra questions.')
                values={}
                for j,(row,audit) in enumerate(zip(expected_rows,audits)):
                    key=(f'training/{head}/{step}/{j}/' if phase=='training_rewards' else f'development/{head}/{step}/')+row['task']['key']
                    if audit['question_id']!=row['question_id'] or audit['episode_key']!=key:
                        raise ValueError('Reward collection differs from the frozen question schedule.')
                    result=_episode(root,key)
                    expected_public=dict(row['task'],key=key)
                    if (result['task']!=expected_public or result['binding']['execution_identity']!=manifest['plan_id'] or
                            result['binding']['encoder_identity']!=manifest['encoder_identity'] or result['simulated'] is not False or
                            fingerprint(result)!=audit['result_sha256']):
                        raise ValueError('Training rollout identity/provenance mismatch.')
                    slots=set(result['call_ids'])
                    evidence={s for s in state['responses'] if s.startswith(key+'/round/')}
                    if slots!=evidence or len(slots)!=result['logical_calls'] or expected_slots & slots:
                        raise ValueError('Training rollout lacks unique committed-call evidence.')
                    expected_slots.update(slots)
                    if row['task']['answer_format']=='code':
                        score=json.loads((root/'code_scores'/(fingerprint(key)+'.json')).read_text())
                        if (score['sha256']!=fingerprint({k:v for k,v in score.items() if k!='sha256'}) or
                                score['sha256']!=audit['score_sha256'] or score['binding']['result_sha256']!=fingerprint(result) or
                                score['binding']['task_id']!=row['reference'] or type(score['correct']) is not bool):
                            raise ValueError('Code reward lacks a committed isolated score.')
                        utility=float(score['correct'])
                    else:
                        utility=reward(Task.from_dict(row['task']),result['final']['prediction'],row['reference'])
                    if utility!=audit['reward']: raise ValueError('Training reward differs from independent offline scoring.')
                    values.setdefault(row['task']['benchmark'],[]).append(utility)
                if phase=='development_rewards':
                    metric=float(np.mean([np.mean(v) for v in values.values()]))
                    if metric!=event['development_mean_per_benchmark_accuracy']: raise ValueError('Development metric mismatch.')
                    development_metrics.append((metric,step+1))
        chosen=min(development_metrics,key=lambda pair:(-pair[0],pair[1]))[1]
        if chosen!=selection['selected_step']: raise ValueError('Checkpoint was not selected by the frozen development rule.')
        selected=_load_tensor(directory/f'optimizer_{chosen:06d}.pt')
        final=_load_tensor(directory/f"optimizer_{job['steps']:06d}.pt")
        if final['history']!=history or final['binding']!=binding or selected['binding']!=binding:
            raise ValueError('Optimizer recovery transactions differ from selection evidence.')
        dim=cfg['support'][rows[0]['task']['benchmark']]['input_dim']
        policy=load_checkpoint(directory/'selected/manifest.json',encoder_identity=manifest['encoder_identity'],input_dim=dim,feature_schema=expected_schema)
        if any(not torch.equal(v,selected['model'][k]) for k,v in policy.model.state_dict().items()):
            raise ValueError('Exported weights differ from the selected optimizer transaction.')
        with torch.random.fork_rng():
            torch.manual_seed(job['seed'])
            initial=PotentialNetwork(dim,128)
        changed=model_identity(initial)!=model_identity(policy.model)
        if not changed: raise ValueError('Selected policy still equals random initialization; trained evidence is insufficient.')
        assets[head]=dict(manifest_path=str((directory/'selected/manifest.json').resolve()),identity=policy.identity,
                          input_dim=dim,feature_schema=expected_schema,selected_step=chosen,weights_changed=True,
                          selection_sha256=fingerprint(selection),development_accuracy=history[chosen-1]['development_mean_per_benchmark_accuracy'])
    if expected_slots!=set(state['responses']): raise ValueError('Training contains unaccounted provider outputs.')
    result=dict(plan_id=manifest['plan_id'],pools_sha256=pools['sha256'],assets=assets,
                accounting=_accounting(state),real_training=True,official_parity=False,question_exclusion_verified=True)
    if resumed:
        result['execution_continuation']=dict(plan_id=resumed[0]['plan_id'],
            retained_unknown_usage=continuation.dispositions(resumed[0]),scheduling=resumed[0]['scheduling'])
        if 'execution_concurrency' in resumed[0]:
            result['execution_continuation']['execution_concurrency']=resumed[0]['execution_concurrency']
    return result


def prepare_smoke(path,training_root, *, budget_nano_usd,pricing,encoder_root=DEFAULT_ROOT):
    audit=audit_training(training_root)
    original,public,references=cohort(DEFAULT_COHORT)
    smoke=[t for t in public if t['key'] in original['smoke_keys']]
    if Counter(t['benchmark'] for t in smoke)!=Counter({n:2 for n in pools_v2.BENCHMARKS}):
        raise ValueError('Original smoke must contain exactly two questions per benchmark.')
    value=_base('smoke12',budget_nano_usd,pricing,encoder_root)
    value.update(training_root=str(Path(training_root).resolve()),training_audit_sha256=fingerprint(audit),
                 assets=audit['assets'],tasks=smoke,references={t['key']:references[t['key']] for t in smoke},
                 cohort_plan_id=original['plan_id'],cohort_manifest_sha256=digest(DEFAULT_COHORT/'manifest.json'),
                 max_calls=288,interruption_probe='first_committed_response_before_cursor_snapshot')
    return _finish(path,value)


def _identity(value, *, current=True):
    if (value.get('schema_version')!=3 or value.get('plan_id')!=fingerprint({k:v for k,v in value.items() if k!='plan_id'}) or
            value.get('profile')!=load_profile(ALL_SIX_PATH) or value.get('simulated') is not False or
            value['profile_identity']!=profile_identity(ALL_SIX_PATH)):
        raise ValueError('Invalid all-six immutable stage identity.')
    if 'execution_profile' in value or 'scheduling' in value:
        from .pacing import load_policy
        if (value.get('execution_profile')!='todycomm_account_paced_execution_v1'
                or value.get('scheduling')!=load_policy()):
            raise ValueError('Fresh execution rate-budget identity changed.')
    if current and (value['source_files']!=source_files() or value['versions']!=live.versions()):
        raise ValueError('Code or packages changed; prepare a fresh plan without rewriting historical hashes.')
    if value['evaluator_source_sha256']!=evaluator_source_hash(): raise ValueError('Evaluator source changed.')


def check(path):
    value=json.loads((Path(path)/'manifest.json').read_text())
    _identity(value)
    live._pricing(value['pricing'])
    if verify_artifacts(value['encoder_root'])!=value['encoder_identity']: raise ValueError('Encoder identity mismatch.')
    if value['kind']=='training':
        pools=pools_v2.check(value['pools_path'])
        caps=call_cap(pools,value['jobs'])
        if pools['sha256']!=value['pools_sha256'] or caps!=value['maximum_calls_by_head'] or sum(caps.values())!=value['max_calls']:
            raise ValueError('Training membership or call limits changed.')
    elif value['kind']=='smoke12':
        audit=audit_training(value['training_root'])
        original,tasks,refs=cohort(DEFAULT_COHORT)
        expected=[t for t in tasks if t['key'] in original['smoke_keys']]
        if (value['tasks']!=expected or value['max_calls']!=288 or value['assets']!=audit['assets'] or
                value['training_audit_sha256']!=fingerprint(audit) or value['references']!={t['key']:refs[t['key']] for t in expected}):
            raise ValueError('Smoke assets, public tasks, or offline references changed.')
    else: raise ValueError('Only funded training and the original 12 smoke questions are supported here.')
    return value


def authorize(plan_path,path,run_root, *, expires_at,funding_confirmed=False):
    value=check(plan_path)
    expiry=live.timestamp(expires_at)
    if not funding_confirmed or not live.now()<expiry<=live.now()+timedelta(hours=MAX_AUTHORIZATION_HOURS):
        raise ValueError('Explicit funding confirmation and an expiry within seven days are required.')
    receipt=dict(schema_version=3,plan_id=value['plan_id'],run_root=str(Path(run_root).resolve()),
                 budget_nano_usd=value['budget_nano_usd'],max_calls=value['max_calls'],funding_confirmed=True,
                 issued_at=live.now().isoformat(),expires_at=expires_at)
    receipt['sha256']=fingerprint(receipt)
    if Path(path).exists(): raise ValueError('Receipt exists; never overwrite authorization.')
    publish(path,receipt)
    return receipt


def validate_receipt(value,receipt,root):
    if (receipt.get('schema_version')!=3 or receipt.get('sha256')!=fingerprint({k:v for k,v in receipt.items() if k!='sha256'}) or
            receipt.get('plan_id')!=value['plan_id'] or receipt.get('run_root')!=str(Path(root).resolve()) or
            receipt.get('budget_nano_usd')!=value['budget_nano_usd'] or receipt.get('max_calls')!=value['max_calls'] or
            receipt.get('funding_confirmed') is not True or not live.timestamp(receipt['issued_at'])<=live.now()<live.timestamp(receipt['expires_at']) or
            live.timestamp(receipt['expires_at'])-live.timestamp(receipt['issued_at'])>timedelta(hours=MAX_AUTHORIZATION_HOURS)):
        raise ValueError('Missing, expired or mismatched all-six funding receipt.')


def validate_training_session(caller,pools,head,binding):
    value=caller.authorized_plan
    validate_receipt(value,caller.receipt,caller.root)
    job=next((j for j in value['jobs'] if j['head']==head),None)
    if (value['kind']!='training' or caller.ledger.identity!=value['plan_id'] or pools['sha256']!=value['pools_sha256'] or
            caller.ledger.config!=live.caller_config(value) or binding['profile_identity']!=value['profile_identity'] or
            binding['encoder_identity']!=value['encoder_identity'] or binding['settings']!=value['profile']['settings'] or
            job is None or any(binding[k]!=v for k,v in job.items())):
        raise ValueError('Training session differs from its funded all-six stage.')
    if head=='python' and (binding['evaluator']!=value['evaluator'] or binding['evaluator_source_sha256']!=value['evaluator_source_sha256']):
        raise ValueError('Code reward evaluator differs from funded training.')


def _safe(state,value):
    if (state['unknown_usage_attempts'] or state['bound_violations'] or state['model_errors'] or
            any(a['status']!='response' for a in state['attempts'].values()) or
            len(state['attempts'])>value['max_calls'] or state['known_cost_nano_usd']+state['reserved_exposure_nano_usd']>value['budget_nano_usd']):
        raise ValueError('Unknown/ambiguous/failed dispatch or exceeded bound blocks further execution.')


def _accounting(state):
    return {k:v for k,v in state.items() if k not in {'attempts','responses','latest'}}


class PlannedInterruption(RuntimeError):
    pass


class SmokeCaller(Caller):
    def call(self,*args,**kwargs):
        result=super().call(*args,**kwargs)
        marker=self.root/'interruption_probe.json'
        state=self.ledger.inspect()
        if not marker.exists() and state['physical_calls']==1:
            response=state['responses'][result[2]]
            publish(marker,dict(plan_id=self.ledger.identity,slot=result[2],attempt=response['attempt'],
                                response_sha256=response['sha256'],journal_sha256=digest(self.root/'calls.jsonl'),
                                physical_calls=1,known_cost_nano_usd=state['known_cost_nano_usd'],pid=os.getpid()))
            raise PlannedInterruption('First response committed; restart this exact stage to verify episode continuation.')
        return result


def _load_policies(value):
    return {h:load_checkpoint(a['manifest_path'],encoder_identity=value['encoder_identity'],input_dim=a['input_dim'],
                             feature_schema=a['feature_schema']) for h,a in value['assets'].items()}


def run(plan_path,receipt_path,root):
    value=check(plan_path)
    receipt=json.loads(Path(receipt_path).read_text())
    validate_receipt(value,receipt,root)
    check_regression(value['encoder_root'])
    root=Path(root)
    with writer(root):
        publish(root/'plan.json',value)
        publish(root/'authorizations'/(receipt['sha256']+'.json'),receipt)
        cls=SmokeCaller if value['kind']=='smoke12' else Caller
        caller=cls(root,value['plan_id'],live.caller_config(value),max_calls=value['max_calls'],simulated=False)
        if 'scheduling' in value:
            from .pacing import RollingBudget
            caller.pacing=RollingBudget(value['scheduling'],value['plan_id'],guard=lambda:caller.authorization_check())
        caller.authorized_plan=value
        caller.receipt=receipt
        caller.authorization_check=lambda:validate_receipt(value,receipt,root)
        _safe(caller.ledger.inspect(),value)
        complete=(all((root/'training'/j['head']/'selected/manifest.json').exists() for j in value['jobs'])
                  if value['kind']=='training' else all((root/'results'/(fingerprint(t['key'])+'.json')).exists() and
                      (t['answer_format']!='code' or (root/'code_scores'/(fingerprint(t['key'])+'.json')).exists()) for t in value['tasks']))
        if complete:
            return audit_training(root) if value['kind']=='training' else report_smoke(root)
        evaluator=ContainerEvaluator(value['evaluator'])
        encoder=MiniLMEncoder(value['encoder_root'])
        generation_needed=True
        if value['kind']=='smoke12':
            generation_needed=False
            for row in value['tasks']:
                try: _episode(root,row['key'])
                except (FileNotFoundError,IncompleteEpisode): generation_needed=True
        # All asset, membership, image, state, and receipt gates have passed.
        from .backend import OpenAIBackend
        raw=OpenAIBackend(api_key=os.environ.get('OPENAI_API_KEY')) if generation_needed else None
        class AuthorizedBackend:
            simulated=False
            model=value['profile']['model']
            last_response=None
            def generate_request(self,request):
                validate_receipt(value,receipt,root)
                try: return raw.generate_request(request)
                finally: self.last_response=raw.last_response
        backend=AuthorizedBackend() if raw is not None else None
        settings=Settings(**value['profile']['settings'])
        try:
            if value['kind']=='training':
                scorer=lambda path,key,ref,cfg:score_episode(path,key,ref,cfg,evaluator=evaluator,ledger=caller.ledger)
                for job in value['jobs']:
                    train(root/'training'/job['head'],value['pools_path'],encoder=encoder,backend=backend,caller=caller,
                          settings=settings,evaluator_config=value['evaluator'],code_scorer=scorer,**job)
                audit=audit_training(root)
                publish(root/'training_audit.json',audit)
                return audit
            policies=_load_policies(value)
            for row in value['tasks']:
                public=Task.from_dict(row)
                head=value['profile']['support'][public.benchmark]['policy_head']
                kwargs={'code_adaptation':value['profile']['code_adaptation']} if public.answer_format=='code' else {}
                result=run_episode(public,backend,policies[head],encoder,caller,settings=settings,**kwargs)
                publish(root/'results'/(fingerprint(public.key)+'.json'),result)
                if public.answer_format=='code':
                    scored=score_episode(root,public.key,value['references'][public.key],value['evaluator'],evaluator=evaluator,ledger=caller.ledger)
                    if scored['correct'] is None: raise RuntimeError('Code scoring pending; generation preserved.')
            return report_smoke(root)
        except PlannedInterruption:
            return dict(status='interrupted_for_recovery_verification',run_root=str(root.resolve()),
                        accounting=_accounting(caller.ledger.inspect()))
        finally:
            if raw is not None: raw.close()


def report_smoke(root):
    root=Path(root)
    value=json.loads((root/'plan.json').read_text())
    _identity(value,current=False)
    if value['kind']!='smoke12': raise ValueError('Not an all-six smoke stage.')
    original,tasks,refs=cohort(DEFAULT_COHORT)
    expected=[t for t in tasks if t['key'] in original['smoke_keys']]
    if value['tasks']!=expected or value['max_calls']!=288: raise ValueError('Smoke cohort changed.')
    execution=json.loads((root/'execution.json').read_text())
    if execution['identity']!=value['plan_id'] or execution['simulated'] is not False: raise ValueError('Smoke is not real plan-bound evidence.')
    state=Ledger(root,value['plan_id'],execution['config']).inspect()
    _safe(state,value)
    outcomes=[]
    for row in expected:
        path=root/'results'/(fingerprint(row['key'])+'.json')
        if not path.exists(): continue
        result=json.loads(path.read_text())
        if result!=_episode(root,row['key']) or result['task']!=row or result['simulated'] is not False:
            raise ValueError('Smoke output lacks its exact committed recurrent state.')
        head=value['profile']['support'][row['benchmark']]['policy_head']
        if result['binding']['policy_identity']!=value['assets'][head]['identity'] or result['binding']['encoder_identity']!=value['encoder_identity']:
            raise ValueError('Smoke policy/encoder differs from frozen training selection.')
        if row['answer_format']=='code':
            committed_episode(root,row['key'])
            score_path=root/'code_scores'/(fingerprint(row['key'])+'.json')
            if not score_path.exists(): continue
            score=json.loads(score_path.read_text())
            if score['sha256']!=fingerprint({k:v for k,v in score.items() if k!='sha256'}) or score['binding']['result_sha256']!=fingerprint(result):
                raise ValueError('Smoke code score identity mismatch.')
            correct=score['correct']
        else:
            from .aggregation import aggregate
            final=aggregate([o['answer'] for o in result['trace'][-1]['outputs']],result['final_potentials'],
                            tau=value['profile']['settings']['tau'],answer_format=row['answer_format'],option_labels=row['option_labels'])
            if final!=result['final']: raise ValueError('Smoke numeric/option final vote mismatch.')
            correct=bool(reward(Task.from_dict(row),final['prediction'],refs[row['key']]))
        slots={s for s in state['responses'] if s.startswith(row['key']+'/round/')}
        if slots!=set(result['call_ids']) or len(slots)!=result['logical_calls']: raise ValueError('Smoke calls do not reconcile.')
        outcomes.append(dict(key=row['key'],benchmark=row['benchmark'],correct=correct,status=result['final']['status'],logical_calls=result['logical_calls']))
    by_benchmark={n:dict(planned=2,completed=sum(r['benchmark']==n for r in outcomes),
                        correct=sum(r['benchmark']==n and r['correct'] is True for r in outcomes),
                        invalid=sum(r['benchmark']==n and r['status']!='answered' for r in outcomes)) for n in pools_v2.BENCHMARKS}
    return dict(plan_id=value['plan_id'],scope='original_12_of_historical_282_validation_not_final_test',
                complete=len(outcomes)==12,outcomes=outcomes,benchmarks=by_benchmark,accounting=_accounting(state),
                simulated=False,official_parity=False,checkpoint_assets=value['assets'])


def verify_resume(root):
    """Replay the completed smoke without credentials or constructing a provider."""
    root=Path(root)
    before=report_smoke(root)
    if not before['complete']: raise ValueError('Smoke must be complete before the full no-dispatch replay.')
    value=json.loads((root/'plan.json').read_text())
    marker=json.loads((root/'interruption_probe.json').read_text())
    events_hash=digest(root/'calls.jsonl')
    execution=json.loads((root/'execution.json').read_text())
    evidence=Ledger(root,value['plan_id'],execution['config']).inspect()
    response=evidence['responses'][marker['slot']]
    if marker['plan_id']!=value['plan_id'] or response['sha256']!=marker['response_sha256'] or response['attempt']!=marker['attempt']:
        raise ValueError('The interrupted response was replaced or lost.')
    with writer(root):
        caller=Caller(root,value['plan_id'],execution['config'],max_calls=value['max_calls'],simulated=False)
        encoder=MiniLMEncoder(value['encoder_root'])
        policies=_load_policies(value)
        for row in value['tasks']:
            head=value['profile']['support'][row['benchmark']]['policy_head']
            kwargs={'code_adaptation':value['profile']['code_adaptation']} if row['answer_format']=='code' else {}
            # Code runtime requires a valid authorized caller even on replay;
            # this callback cannot grant dispatch because backend is None.
            caller.authorization_check=lambda:(_ for _ in ()).throw(RuntimeError('Replay cannot dispatch.'))
            result=run_episode(Task.from_dict(row),None,policies[head],encoder,caller,settings=Settings(**value['profile']['settings']),**kwargs)
            if result!=json.loads((root/'results'/(fingerprint(row['key'])+'.json')).read_text()):
                raise ValueError('Credential-free episode replay differs.')
    after=report_smoke(root)
    if before!=after or events_hash!=digest(root/'calls.jsonl'): raise ValueError('Replay changed calls, expenditure or outcomes.')
    result=dict(plan_id=value['plan_id'],journal_sha256=events_hash,physical_calls_before=before['accounting']['physical_calls'],
                physical_calls_after=after['accounting']['physical_calls'],known_cost_nano_usd=after['accounting']['known_cost_nano_usd'],
                interrupted_response_preserved=True,credential_free_replay=True,no_duplicate_dispatch=True)
    publish(root/'resume_verification.json',result)
    return result
