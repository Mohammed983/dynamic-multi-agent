"""New episode-state format over the shared call ledger; no schema-1 migration.

Calls commit before snapshots. A crash between these writes reuses the exact
ledger response; it never sends the request again. A crash after dispatch but
before a response remains ambiguous and blocks all new calls.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch

from ...evaluation import extract_for_format
from ...method_execution import Ledger
from .aggregation import aggregate
from .contracts import legacy_completion, request
from .features import FeatureBuilder, FeatureSpec
from .graph import construct, screen
from .policy import sample_participation
from .prompts import render
from .schemas import Output, Task, canonical, fingerprint, integer


def publish(path, value):
    """Durable exclusive immutable artifact; leftovers are never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (canonical(value) + '\n').encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError('Immutable recovery artifact differs; preserve evidence.')
        return
    with path.open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Caller:
    """Pacing and reservations belong to the durable shared ledger, across restarts."""
    def __init__(self, root, identity, config, *, max_calls, simulated):
        self.root = Path(root)
        self.simulated = simulated
        integer(max_calls, 'max_calls', 1)
        self.max_calls = max_calls
        binding = dict(schema_version=2, identity=identity, config=config, max_calls=max_calls,
                       simulated=simulated, migration='no_import_of_schema_1_synthetic_journals')
        if (self.root / 'events.jsonl').exists():
            raise ValueError('Offline schema-1 journal cannot be resumed as live evidence.')
        if not (self.root / 'writer.lock').exists():
            raise ValueError('Acquire the exclusive shared writer before constructing a caller.')
        publish(self.root / 'execution.json', binding)
        self.ledger = Ledger(self.root, identity, config)

    def call(self, backend, prompt, *, context, max_output_tokens):
        slot = f"{context['task_key']}/round/{context['round']}/agent/{context['agent']}"
        state = self.ledger.inspect()
        if slot not in state['responses']:
            if hasattr(self, 'authorization_check'):
                self.authorization_check()
            if len(state['attempts']) >= self.max_calls:
                raise RuntimeError('Physical-attempt cap reached before dispatch.')
            if backend is None or getattr(backend, 'simulated', None) is not self.simulated:
                raise ValueError('Backend evidence class differs from the immutable execution binding.')
        if max_output_tokens != self.ledger.config['max_output_tokens']:
            raise ValueError('Output cap differs from plan.')
        pacing = {'pacing':self.pacing} if getattr(self,'pacing',None) is not None else {}
        result = self.ledger.call(slot, request(prompt), backend, **pacing)
        completion, metadata = legacy_completion(result)
        return completion, metadata, slot


def _load_states(root, binding):
    states, previous = [], None
    for path in sorted(Path(root).glob('state_*.json')):
        row = json.loads(path.read_text())
        unsigned = {k: v for k, v in row.items() if k != 'sha256'}
        if (row.get('sha256') != fingerprint(unsigned) or row.get('binding') != binding or
                row.get('previous') != previous or path.name != f'state_{len(states):04d}.json'):
            raise ValueError('Episode snapshot identity/chain mismatch.')
        previous = row['sha256']
        states.append(row)
    return states


def run_episode(task, backend, policy, encoder, caller, *, settings, roles=None, mask=None,
                training=None, code_adaptation=None):
    """Recover every step including hidden tensors and partially completed DAGs.

    training={seed, epsilon} samples only node participation. Graphs stay the
    potential-ranked constrained DAG; no random sparse graph is introduced.
    """
    if type(task) is not Task:
        raise ValueError('Runtime accepts only a strict public Task, never reference records.')
    task.require_supported(allow_code=code_adaptation is not None)
    if task.answer_format == 'code':
        from . import code
        if code_adaptation != code.identity():
            raise ValueError('HumanEval requires the exact explicit code adaptation identity.')
        if getattr(policy, 'feature_schema', None) != code.FEATURE_SCHEMA:
            raise ValueError('HumanEval requires a separate code-schema policy, not a numeric checkpoint of the same size.')
        provenance=getattr(policy,'provenance',{})
        candidate_development=(provenance.get('kind')=='training_candidate' and
            getattr(caller,'authorized_plan',{}).get('kind')=='training' and
            type(provenance.get('optimizer_step')) is int and provenance['optimizer_step']>0 and
            task.key.startswith(f"development/python/{provenance['optimizer_step']-1}/"))
        if not caller.simulated and (not hasattr(caller, 'authorization_check') or
                (training is None and provenance.get('kind') != 'declared_trained' and not candidate_development)):
            raise ValueError('Real code dispatch requires authorized execution and a task-trained code policy.')
    elif code_adaptation is not None:
        raise ValueError('Code adaptation cannot be attached to numeric/option episodes.')
    roles = tuple(roles or ['Solve independently and check the reasoning you receive.'] * settings.agents)
    if len(roles) != settings.agents or any(not isinstance(r, str) or not r.strip() for r in roles):
        raise ValueError('Provide one role per agent.')
    mask = None if mask is None else tuple(tuple(e) for e in mask)
    construct([.5] * settings.agents, range(settings.agents), in_degree=settings.in_degree,
              out_degree=settings.out_degree, mask=mask)
    if training is not None:
        if set(training) != {'seed', 'epsilon'}:
            raise ValueError('Invalid training sampling settings.')
        integer(training['seed'], 'training seed')
        if type(training['epsilon']) not in (int, float) or not 0 < training['epsilon'] < .5:
            raise ValueError('Training epsilon must be strictly between zero and one half.')
    binding = dict(schema_version=2, task=asdict(task), policy_identity=policy.identity,
                   encoder_identity=encoder.identity, settings=asdict(settings), roles=list(roles),
                   mask=None if mask is None else [list(e) for e in mask], training=training,
                   execution_identity=caller.ledger.identity, simulated=caller.simulated)
    if task.answer_format == 'code':
        binding['code_adaptation'] = code_adaptation
        binding['feature_schema'] = code.FEATURE_SCHEMA
        binding['prompt_version'] = code.PROMPT_VERSION
    root = caller.root / 'episodes' / fingerprint(task.key)
    root.mkdir(parents=True, exist_ok=True)
    states = _load_states(root, binding)
    builder = FeatureBuilder(FeatureSpec(task.answer_format, task.option_labels, encoder.dimension), encoder)
    if states:
        state = states[-1]['state']
    else:
        state = dict(round=1, phase='choose', hidden=policy.initial_state(settings.agents).tolist(),
                     previous=[], initial=[], prior_edges=[], prior_potentials=[.5] * settings.agents,
                     trace=[], call_ids=[], decisions=[], current={}, cursor=0)

    def save():
        row = dict(binding=binding, previous=states[-1]['sha256'] if states else None, state=state)
        row['sha256'] = fingerprint(row)
        publish(root / f'state_{len(states):04d}.json', row)
        # Deep-detach so a later mutation cannot rewrite the in-memory chain.
        states.append(json.loads(canonical(row)))

    if not states:
        save()
    if state['phase'] == 'done':
        return state['result']
    while state['round'] <= settings.rounds + 1:
        r = state['round']
        if state['phase'] == 'choose':
            if r == 1:
                values, active, features, actions = [.5] * settings.agents, tuple(range(settings.agents)), None, None
            else:
                features = builder.build(tuple(Output(**o) for o in state['previous']),
                                         tuple(Output(**o) for o in state['initial']),
                                         state['prior_edges'], state['prior_potentials'], completed_round=r-1)
                values, hidden = policy.step(features, torch.tensor(state['hidden'], dtype=torch.float32))
                state['hidden'] = hidden.tolist()
                actions = None
                if training:
                    seed = int(fingerprint(dict(seed=training['seed'], key=task.key, round=r))[:15], 16)
                    generator = torch.Generator().manual_seed(seed)
                    sampled, _ = sample_participation(torch.tensor(values), training['epsilon'], generator)
                    actions = sampled.tolist()
                    active = tuple(i for i, a in enumerate(actions) if a)
                else:
                    active = screen(values, settings.tau)
                features = features.tolist()
            # A final decision uses sampled participation during training too.
            state['decision'] = asdict(construct(values, active, in_degree=0 if r in (1, settings.rounds+1) else settings.in_degree,
                                                 out_degree=0 if r in (1, settings.rounds+1) else settings.out_degree,
                                                 mask=() if r in (1, settings.rounds+1) else mask))
            state['potentials'], state['features'], state['actions'] = list(values), features, actions
            if r > 1:
                state['decisions'].append(dict(features=features, potentials=list(values), actions=actions))
            state['current'], state['cursor'], state['phase'] = {}, 0, 'vote' if r > settings.rounds else 'calls'
            save()
        if state['phase'] == 'vote':
            if task.answer_format == 'code':
                final = code.select(task, [o['answer'] for o in state['previous']], state['potentials'],
                                    tau=settings.tau, selected=state['decision']['active'])
            elif training:
                # Force the sampled final subset via a dedicated adapter; all
                # excluded/invalid answers abstain. Empty participation abstains.
                from .training import sampled_vote
                final = sampled_vote([o['answer'] for o in state['previous']], state['potentials'],
                                     state['decision']['active'], task)
            else:
                final = aggregate([o['answer'] for o in state['previous']], state['potentials'], tau=settings.tau,
                                  answer_format=task.answer_format, option_labels=task.option_labels)
            result = dict(schema_version=2, binding=binding, task=asdict(task), trace=state['trace'],
                          final=final, final_potentials=state['potentials'], decisions=state['decisions'],
                          hidden=state['hidden'], call_ids=state['call_ids'], logical_calls=len(state['call_ids']),
                          stop_reason='fixed_horizon', simulated=caller.simulated, official_parity=False)
            result = json.loads(canonical(result))
            state['result'], state['phase'] = result, 'done'
            save()
            return result
        decision = state['decision']
        for index in range(state['cursor'], len(decision['order'])):
            agent = decision['order'][index]
            parents = sorted(i for i, j in decision['edges'] if j == agent)
            incoming = tuple(Output(**state['current'][str(i)]) for i in parents)
            own = Output(**state['previous'][agent]) if state['previous'] else None
            prompt = render(task, agent, r, roles[agent], own, incoming, roles)
            if len(prompt.encode()) > settings.max_prompt_bytes:
                raise ValueError('Prompt byte cap exceeded; no truncation or dispatch.')
            completion, metadata, call_id = caller.call(backend, prompt, context=dict(
                task_key=task.key, benchmark=task.benchmark, agent=agent, round=r),
                max_output_tokens=settings.max_output_tokens)
            answer = None
            if not metadata['refusal'] and metadata['finish_reason'] == 'stop':
                answer = (code.extract(task, completion.text) if task.answer_format == 'code' else
                          extract_for_format(completion.text, task.answer_format, option_labels=task.option_labels))
            state['current'][str(agent)] = asdict(Output(agent, r, completion.text, answer))
            state['call_ids'].append(call_id)
            state['cursor'] = index+1
            save()
        previous = [state['current'].get(str(i), state['previous'][i] if state['previous'] else None)
                    for i in range(settings.agents)]
        state['trace'].append(dict(round=r, decision=decision, potentials=state['potentials'],
                                   features=state['features'], outputs=previous,
                                   retained_agents=[i for i in range(settings.agents) if str(i) not in state['current']]))
        state['previous'] = previous
        if r == 1:
            state['initial'] = previous
        state['prior_edges'], state['prior_potentials'] = decision['edges'], state['potentials']
        state['round'], state['phase'] = r+1, 'choose'
        save()
    raise RuntimeError('Invalid episode continuation state.')
