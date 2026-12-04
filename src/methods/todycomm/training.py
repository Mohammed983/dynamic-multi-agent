"""Controlled REINFORCE workflow, independent of the legacy edge-MLP trainer.

The collector receives only public tasks. References are used after an episode
commits. Synthetic runs can exercise the entire optimizer/recovery/export path,
but can only export fixture provenance, never task-trained live evidence.
"""
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from ...evaluation import exact_match, option_exact_match
from .features import FEATURE_SCHEMA, FeatureSpec
from .policy import PotentialNetwork, RecurrentPolicy
from .profile import identity as profile_identity, load_profile
from .recovery import publish, run_episode
from .schemas import Task, fingerprint, integer, finite


def model_identity(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def sampled_vote(answers, values, selected, task):
    """Same softmax/abstention convention, with sampled final participation."""
    from .aggregation import aggregate
    if not selected:
        return dict(prediction=None, status='no_participants', selected=[], weights={}, votes={})
    # On this compact subset tau=1 includes every selected potential in [0,1]
    # except the impossible exact sigmoid endpoint combination (0,1).
    # Compute directly so boundary behavior never changes the sampled action.
    maximum = max(values[i] for i in selected)
    exps = {i: math.exp(values[i]-maximum) for i in selected}
    denom = math.fsum(exps.values())
    weights = {str(i): v/denom for i, v in exps.items()}
    valid = [aggregate([a], [.5], tau=.1, answer_format=task.answer_format,
                       option_labels=task.option_labels)['prediction'] for a in answers]
    votes = {a: math.fsum(weights[str(i)] for i in selected if valid[i] == a)
             for a in sorted({valid[i] for i in selected if valid[i] is not None})}
    winners = [a for a, v in votes.items() if v == max(votes.values())] if votes else []
    return dict(prediction=winners[0] if len(winners) == 1 else None,
                status='answered' if len(winners) == 1 else 'tie' if winners else 'no_valid_answers',
                selected=list(selected), weights=weights, votes=votes)


def freeze_pools(path, records, *, exclusion_records, source_identities):
    """Caller must supply explicit memberships and audited test/exposed-dev records.

    Every record has one original question identity, role, public task, reference.
    Exclusions use the same shape and test/development roles. Matching question
    text is also checked, preventing key aliases from bypassing role separation.
    No sampling, source downloads or inference occur here.
    """
    if not records or not exclusion_records or not source_identities:
        raise ValueError('Frozen pools require explicit evaluation/exposure exclusions and source identities.')
    by_id, by_text = {}, {}
    memberships = []
    for record in [*records, *exclusion_records]:
        if set(record) != {'question_id', 'role', 'task', 'reference'} or record['role'] not in {'train', 'development', 'test'}:
            raise ValueError('Invalid training membership record.')
        task = Task.from_dict(record['task'])
        task.require_supported()
        if not isinstance(record['question_id'], str) or not record['question_id']:
            raise ValueError('Original question identity is required.')
        if not isinstance(record['reference'], str) or not record['reference']:
            raise ValueError('Offline reward reference is required.')
        text = fingerprint(' '.join(task.question.split()))
        for lookup, key in ((by_id, record['question_id']), (by_text, text)):
            if key in lookup and lookup[key] != record['role']:
                raise ValueError('Train/development/test question leakage detected.')
            lookup[key] = record['role']
        memberships.append(dict(question_id=record['question_id'], role=record['role'],
                                public_sha256=fingerprint(asdict(task)), question_text_sha256=text))
    if (any(r['role'] not in {'train', 'development'} for r in records) or
            any(r['role'] == 'train' for r in exclusion_records) or
            {r['role'] for r in records} != {'train', 'development'} or
            len({r['question_id'] for r in records}) != len(records) or
            len({r['task']['key'] for r in records}) != len(records)):
        raise ValueError('Provide unique train/development pools; evaluation is exclusion-only.')
    artifact = dict(schema_version=1, profile_identity=profile_identity(), records=records,
                    exclusion_records=exclusion_records, source_identities=source_identities,
                    audit=dict(memberships=memberships, question_level_disjoint=True,
                               evaluation_excluded=True, references_runtime_visible=False))
    artifact['sha256'] = fingerprint(artifact)
    if Path(path).exists():
        raise ValueError('Training pools already exist; never rewrite memberships.')
    publish(path, artifact)
    return artifact


def check_pools(path):
    value = json.loads(Path(path).read_text())
    if value.get('schema_version')==2:
        from .pools_v2 import check
        return check(path,audit_sources=False)
    if value.get('sha256') != fingerprint({k: v for k, v in value.items() if k != 'sha256'}):
        raise ValueError('Training pool checksum mismatch.')
    if value['profile_identity'] != profile_identity():
        raise ValueError('Training pools belong to another controlled profile.')
    return value


def reward(task, prediction, reference):
    return float(exact_match(prediction, reference) if task.answer_format == 'numeric' else
                 option_exact_match(prediction, reference, option_labels=task.option_labels))


def policy_loss(model, episodes, rewards, *, epsilon, gamma):
    """Rebuild the on-policy recurrent graph with gradients; no stale/off-policy fit."""
    losses = []
    for episode, utility in zip(episodes, rewards):
        hidden = torch.zeros((len(episode['hidden']), model.hidden_dim))
        logs = []
        for decision in episode['decisions']:
            values, hidden = model(torch.tensor(decision['features']), hidden)
            if not np.allclose(values.detach().numpy(), decision['potentials'], atol=1e-6, rtol=1e-5):
                raise ValueError('Collected trajectory is not from the current on-policy checkpoint.')
            actions = torch.tensor(decision['actions'])
            p = epsilon + (1-2*epsilon)*values
            logs.append(torch.distributions.Bernoulli(p).log_prob(actions).sum())
        # Baseline zero; correctness reward in {0,1}; discounts fixed before collection.
        losses.append(-utility * sum(gamma**(len(logs)-1-i)*v for i, v in enumerate(logs)))
    return torch.stack(losses).mean()


def _save_tensor(path, value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    raw = buffer.getvalue()
    if Path(path).exists():
        raise ValueError('Optimizer checkpoint exists; preserve it.')
    # Exclusive data first, checksum manifest last; a partial write blocks resume.
    path = Path(path)
    with path.open('xb') as h:
        import os
        h.write(raw)
        h.flush()
        os.fsync(h.fileno())
    publish(path.with_suffix('.json'), dict(sha256=hashlib.sha256(raw).hexdigest()))


def _load_tensor(path):
    path = Path(path)
    expected = json.loads(path.with_suffix('.json').read_text())['sha256']
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Training recovery checkpoint checksum mismatch.')
    return torch.load(path, map_location='cpu', weights_only=True)


def train(root, pools_path, *, head, encoder, backend, caller, settings, steps,
          batch_size=32, seed=888, epsilon=.1, gamma=1., learning_rate=1e-4,
          evaluate_every=10, evaluator_config=None, code_scorer=None, rollout_workers=1):
    """Complete collection/reward/Adam/selection/export with deterministic recovery.

    Use under an exclusive writer. A real caller must be separately authorized;
    this function never reads credentials or constructs a provider. The aggregate
    training ledger retains all prior expenditure across optimizer restarts.
    """
    integer(rollout_workers, 'rollout_workers', 1)
    if rollout_workers > 3:
        raise ValueError('At most three concurrent rollout workers are supported.')
    if rollout_workers > 1 and not getattr(caller, 'concurrent_rollouts_authorized', False):
        raise ValueError('Concurrent collection requires a separately bound execution profile.')
    root = Path(root)
    if not (caller.root / 'writer.lock').exists():
        raise ValueError('Acquire the shared ledger writer for training.')
    pools = check_pools(pools_path)
    cfg = load_profile(pools['profile_path']) if pools['schema_version']==2 else load_profile()
    for name, value in (('steps', steps), ('batch_size', batch_size), ('evaluate_every', evaluate_every)):
        integer(value, name, 1)
    integer(seed, 'seed')
    finite(learning_rate, 'learning_rate', 0)
    finite(epsilon, 'epsilon', .000001, .499999)
    finite(gamma, 'gamma', 0, 1)
    if head not in cfg['policy_heads'] or settings.rounds < 2 or learning_rate == 0:
        raise ValueError('Invalid training profile/head.')
    rows = [r for r in pools['records'] if cfg['support'][r['task']['benchmark']]['policy_head'] == head]
    training, development = ([r for r in rows if r['role'] == role] for role in ('train', 'development'))
    if not training or not development:
        raise ValueError('Each head needs explicit disjoint training and development membership.')
    spec = FeatureSpec(training[0]['task']['answer_format'], training[0]['task']['option_labels'], encoder.dimension)
    binding = dict(schema_version=1, profile_identity=fingerprint(cfg), pools_sha256=pools['sha256'],
                   pools_path=str(Path(pools_path).resolve()), caller_root=str(caller.root.resolve()),
                   head=head, encoder_identity=encoder.identity, model=caller.ledger.config['model'],
                   simulated=caller.simulated, settings=asdict(settings), steps=steps, batch_size=batch_size,
                   seed=seed, epsilon=epsilon, gamma=gamma, learning_rate=learning_rate,
                   evaluate_every=evaluate_every, selection=cfg['policy_selection'],
                   input_dim=spec.dimension, hidden_dim=128)
    if pools['schema_version']==2:
        binding.update(schema_version=2,profile_path=pools['profile_path'],feature_schema=spec.schema)
    if head=='python':
        from ...code_evaluator import settings as evaluator_settings, evaluator_source_hash
        if evaluator_config is None: raise ValueError('Code training requires the isolated evaluator configuration.')
        binding.update(code_adaptation=cfg['code_adaptation'],evaluator=evaluator_settings(evaluator_config),
                       evaluator_source_sha256=evaluator_source_hash())
    publish(root / 'training.json', binding)
    if not caller.simulated:
        if pools['schema_version']==2:
            from .all_six import validate_training_session
        else:
            from .live import validate_training_session
        validate_training_session(caller, pools, head, binding)
    # Local CPU deterministic operations only, restore caller's global RNG settings.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = PotentialNetwork(spec.dimension, 128)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    start, history, best, best_step = 0, [], -1., None
    checkpoints = sorted(root.glob('optimizer_*.pt'))
    if checkpoints:
        for i, p in enumerate(checkpoints, 1):
            if p.name != f'optimizer_{i:06d}.pt':
                raise ValueError('Noncontiguous training recovery checkpoints.')
        saved = _load_tensor(checkpoints[-1])
        if saved['binding'] != binding:
            raise ValueError('Training settings/membership changed on recovery.')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, history, best, best_step = saved['step'], saved['history'], saved['best'], saved['best_step']
    def execute(public, policy, training_mode=False):
        kwargs={'code_adaptation':cfg['code_adaptation']} if public.answer_format=='code' else {}
        if training_mode: kwargs['training']=dict(seed=seed,epsilon=epsilon)
        return run_episode(public,backend,policy,encoder,caller,settings=settings,**kwargs)

    def score_result(row, public, result):
        if public.answer_format=='code':
            from .code_scoring import score_episode
            scored=(code_scorer(caller.root,public.key,row['reference'],evaluator_config) if code_scorer
                    else score_episode(caller.root,public.key,row['reference'],evaluator_config,ledger=caller.ledger))
            if scored['correct'] is None:
                raise RuntimeError('Isolated code reward is unknown; committed generation is preserved. Resume scoring only.')
            value=float(scored['correct'])
            score_hash=scored['sha256']
        else:
            value=reward(public,result['final']['prediction'],row['reference'])
            score_hash=None
        audit=dict(question_id=row['question_id'],episode_key=public.key,result_sha256=fingerprint(result),
                   reward=value,score_sha256=score_hash)
        return value,audit

    def collect(samples, policy, training_mode):
        from .parallel_execution import ordered_collect
        def one(item):
            row, public = item
            # Each thread owns its SDK state; initialization precedes admission.
            if hasattr(backend, 'current'):
                backend.current()
            try:
                episode = execute(public, policy, training_mode)
                value, audit = score_result(row, public, episode)
                return episode, value, audit
            except BaseException:
                getattr(caller.ledger, 'stop_new_calls', lambda: None)()
                raise
        return ordered_collect(samples, one, workers=rollout_workers,
            stop=getattr(caller.ledger, 'stop_new_calls', lambda: None),
            executor=getattr(caller, 'episode_executor', None))

    for step in range(start, steps):
        policy = RecurrentPolicy(model, identity=model_identity(model),feature_schema=spec.schema)
        samples = []
        for j in range(batch_size):
            row = training[(step*batch_size+j) % len(training)]
            task = replace(Task.from_dict(row['task']), key=f'training/{head}/{step}/{j}/'+row['task']['key'])
            samples.append((row, task))
        collected = collect(samples, policy, True)
        episodes = [entry[0] for entry in collected]
        rewards = [entry[1] for entry in collected]
        reward_audits = [entry[2] for entry in collected]
        loss = policy_loss(model, episodes, rewards, epsilon=epsilon, gamma=gamma)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss.')
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
        optimizer.step()
        event = dict(step=step+1, loss=float(loss.detach()), mean_training_reward=float(np.mean(rewards)))
        if pools['schema_version']==2: event['training_rewards']=reward_audits
        if (step+1) % evaluate_every == 0 or step+1 == steps:
            provenance=dict(kind='training_candidate',optimizer_step=step+1,selection_pending=True) if head=='python' else None
            policy = RecurrentPolicy(model, identity=model_identity(model),feature_schema=spec.schema,provenance=provenance)
            by_benchmark = {}
            development_audits=[]
            samples = [(row, replace(Task.from_dict(row['task']),
                key=f'development/{head}/{step}/'+row['task']['key'])) for row in development]
            for (row, task), (episode, value, audit) in zip(samples, collect(samples, policy, False)):
                by_benchmark.setdefault(task.benchmark, []).append(value)
                development_audits.append(audit)
            score = float(np.mean([np.mean(v) for v in by_benchmark.values()]))
            event['development_mean_per_benchmark_accuracy'] = score
            if pools['schema_version']==2: event['development_rewards']=development_audits
            if score > best:
                best, best_step = score, step+1
        history.append(event)
        _save_tensor(root / f'optimizer_{step+1:06d}.pt', dict(binding=binding, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), step=step+1, history=history, best=best, best_step=best_step))
    selected = _load_tensor(root / f'optimizer_{best_step:06d}.pt')
    selection = dict(training_binding=binding, selected_step=best_step, history=history,
                     membership_sha256=pools['sha256'], audit_sha256=fingerprint(pools['audit']))
    publish(root / 'selection.json', selection)
    export = root / 'selected'
    export.mkdir(exist_ok=True)
    weights = export / 'weights.pt'
    if not weights.exists():
        _save_tensor(weights, selected['model'])
    exported = _load_tensor(weights)
    if set(exported) != set(selected['model']) or any(not torch.equal(exported[k], selected['model'][k]) for k in exported):
        raise ValueError('Exported weights differ from selected optimizer checkpoint.')
    if not caller.simulated:
        # Stronger live acceptance also requires plan-bound pool/source audits;
        # this manifest alone cannot promote an arbitrary declared checkpoint.
        provenance = dict(kind='declared_trained', training_manifest_sha256=fingerprint(binding),
                          exclusion_audit_sha256=fingerprint(pools['audit']),
                          selection_manifest_sha256=fingerprint(selection))
    else:
        provenance = dict(kind='fixture', trained=False)
    manifest = dict(schema_version=1, feature_schema=spec.schema, encoder_identity=encoder.identity,
                    input_dim=spec.dimension, hidden_dim=128, weights_file='weights.pt',
                    weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), provenance=provenance)
    publish(export / 'manifest.json', manifest)
    return dict(training=binding, selection=selection, checkpoint=str(export / 'manifest.json'),
                benchmark_evidence=False, training_provider_outputs=not caller.simulated,
                accounting=caller.ledger.inspect()['known_cost_nano_usd'])
