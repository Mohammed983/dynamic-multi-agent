"""Same-round DAG execution, frozen per-round decisions, and final recurrent vote.

This public runtime is offline-only until evidence/checkpoint/live-run gates are
implemented. It cannot initialize a provider or accept a legacy snapshot.
"""
from dataclasses import asdict

from ...evaluation import extract_for_format
from . import IMPLEMENTATION, SEMANTICS
from .aggregation import aggregate
from .features import FeatureBuilder, FeatureSpec, FEATURE_SCHEMA
from .graph import construct, potentials, screen
from .prompts import PROMPT_VERSION, render
from .schemas import Output, Settings, Task, fingerprint


def run_offline_episode(task: Task, backend, policy, encoder, journal, *, settings=None, roles=None, mask=None):
    if type(task) is not Task:
        raise ValueError('Runtime accepts only a strict public Task, never benchmark reference records.')
    task.require_supported()
    if getattr(backend, 'simulated', None) is not True:
        raise ValueError('Live evaluation is blocked; use an explicit offline fixture backend.')
    settings = settings or Settings()
    roles = tuple(roles) if roles is not None else ('Solve independently and check the reasoning you receive.',) * settings.agents
    if len(roles) != settings.agents or any(not isinstance(r, str) or not r.strip() for r in roles):
        raise ValueError('One nonempty role instruction per agent is required.')
    # Validate a supplied mask even for a one-round run, before any generation.
    checked_mask = None if mask is None else tuple(tuple(e) for e in mask)
    construct([.5] * settings.agents, range(settings.agents), in_degree=settings.in_degree,
              out_degree=settings.out_degree, mask=checked_mask)
    spec = FeatureSpec(task.answer_format, task.option_labels, encoder.dimension)
    features = FeatureBuilder(spec, encoder)
    hidden = policy.initial_state(settings.agents)
    previous, initial = (), ()
    prior_edges, prior_potentials = (), (.5,) * settings.agents
    trace, ids = [], []
    for round_number in range(1, settings.rounds + 1):
        node_features = None
        if round_number == 1:
            values = (.5,) * settings.agents
            decision = construct(values, range(settings.agents), in_degree=0, out_degree=0, mask=())
        else:
            node_features = features.build(previous, initial, prior_edges, prior_potentials,
                                           completed_round=round_number - 1)
            values, hidden = policy.step(node_features, hidden)
            values = potentials(values)
            if len(values) != settings.agents:
                raise ValueError('Policy returned the wrong number of node potentials.')
            decision = construct(values, screen(values, settings.tau), in_degree=settings.in_degree,
                                 out_degree=settings.out_degree, mask=checked_mask)
        current, messages = {}, {}
        for agent in decision.order:
            parents = sorted(i for i, j in decision.edges if j == agent)
            incoming = tuple(current[i] for i in parents)
            prompt = render(task, agent, round_number, roles[agent],
                            previous[agent] if previous else None, incoming, roles)
            if len(prompt.encode('utf-8')) > settings.max_prompt_bytes:
                raise ValueError('Context bound exceeded; prompts are never silently truncated.')
            context = dict(task_key=task.key, benchmark=task.benchmark, answer_format=task.answer_format,
                           option_labels=task.option_labels, agent=agent, round=round_number, phase='reasoning',
                           parents=[dict(agent=m.agent, round=m.round, output_sha256=fingerprint(asdict(m))) for m in incoming])
            completion, metadata, call_id = journal.call(backend, prompt, context=context,
                                                        max_output_tokens=settings.max_output_tokens)
            ids.append(call_id)
            if not isinstance(completion.text, str):
                raise ValueError('Completion text must be a string.')
            answer = None if metadata.get('refusal') or metadata.get('finish_reason') != 'stop' else extract_for_format(
                completion.text, task.answer_format, option_labels=task.option_labels)
            current[agent] = Output(agent, round_number, completion.text, answer)
            messages[str(agent)] = context['parents']
        previous = tuple(current[i] if i in current else previous[i] for i in range(settings.agents))
        if round_number == 1:
            initial = previous
        trace.append(dict(round=round_number, decision=asdict(decision), potentials=list(values),
                          feature_values=None if node_features is None else node_features.tolist(),
                          messages=messages, outputs=[asdict(r) for r in previous],
                          retained_agents=[i for i in range(settings.agents) if i not in current]))
        prior_edges, prior_potentials = decision.edges, values
    final_features = features.build(previous, initial, prior_edges, prior_potentials, completed_round=settings.rounds)
    final_values, hidden = policy.step(final_features, hidden)
    final = aggregate([r.answer for r in previous], final_values, tau=settings.tau,
                      answer_format=task.answer_format, option_labels=task.option_labels)
    result = dict(schema_version=1, implementation=IMPLEMENTATION, semantics=SEMANTICS,
                  simulated=True, official_parity=False, task=asdict(task), settings=asdict(settings),
                  prompt_version=PROMPT_VERSION, feature_schema=FEATURE_SCHEMA,
                  encoder_identity=encoder.identity, policy_identity=policy.identity, roles=list(roles),
                  trace=trace, final_features=final_features.tolist(), final_potentials=list(final_values),
                  final=final, stop_reason='fixed_horizon', logical_calls=len(ids),
                  policy_updates=settings.rounds, physical_api_attempts=0)
    journal.commit(result, ids)
    return result
