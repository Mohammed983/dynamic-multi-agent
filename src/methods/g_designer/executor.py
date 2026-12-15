"""Current-round DAG executor with durable graph and message replay."""
from .journal import InvalidGeneration
from .official_graph import role_edges, sample_graphs
from .prompts import Prompts


def execute(item, policy, source, model, encoder, journal, backend, *, tools=None,
            temporal_logits=None, phase='evaluation', training_graph=None):
    """Public item only: labels/tests are never passed to graph or prompt builders."""
    import hashlib
    import torch
    if set(item) != {'key', 'question', 'benchmark'}:
        raise ValueError('Runtime accepts only public key/question/benchmark fields.')
    if phase == 'evaluation' and (model.training or any(m.training for m in model.modules())):
        raise ValueError('Evaluation requires a frozen eval-mode model.')
    if training_graph is not None and phase != 'training':
        raise ValueError('Graph overrides are training-only differentiable rollouts.')
    prompts = Prompts(source, item['benchmark'], policy)
    prefix = item['key']
    profiles = torch.stack([encoder.encode(prompts.data['ROLE_DESCRIPTION'][r]) for r in prompts.roles])
    edges = role_edges(prompts.roles, prompts.data['ROLE_CONNECTION'])

    def construct():
        if training_graph is not None:
            return training_graph
        with torch.no_grad():
            logits = model(profiles, encoder.encode(item['question']), edges)
            # Question-local randomness makes ordering/resume independent of other items.
            seed = int.from_bytes(hashlib.sha256(f'{policy.graph_seed}:{prefix}'.encode()).digest()[:8], 'big')
            generator = torch.Generator().manual_seed(seed)
            rounds, likelihood = sample_graphs(logits, policy, generator=generator, temporal_logits=temporal_logits)
            return dict(logits=logits.tolist(), rounds=rounds, log_probability=float(likelihood))

    graph = journal.memo(prefix+'/graph', dict(item=item, policy=policy.identity(), training_graph=training_graph), construct, phase=phase)
    previous, trace = {}, []
    operation = [0]

    def tool_call(kind, code, examples):
        if tools is None:
            raise RuntimeError('Required isolated public tool unavailable.')
        operation[0] += 1
        key = f'{prefix}/tool/{operation[0]}'
        payload = dict(kind=kind, code=code, public_examples=examples)
        return journal.memo(key, payload, lambda: tools(kind, code, examples), phase=phase, operation='tool')

    try:
        decision = ''
        for round_graph in graph['rounds']:
            current = {}
            number = round_graph['round']
            for i in round_graph['order']:
                spatial = {str(a): current[a] for a, b in round_graph['spatial'] if b == i}
                temporal = {str(a): previous[a] for a, b in round_graph['temporal'] if b == i}
                messages, reuse = prompts.messages(item['question'], i, spatial, temporal, tools=tool_call)
                key = f'{prefix}/round/{number}/agent/{i}'
                output = reuse if reuse is not None else journal.call(key, messages, backend, phase=phase)
                if prompts.roles[i] == 'Programming Expert' and prompts.data['domain'] == 'gsm8k':
                    result = tool_call('arithmetic', output.lstrip('```python\n').rstrip('\n```'), [])
                    output += f"\nthe answer is {result['answer']}"
                current[i] = dict(role=prompts.roles[i], output=output)
                trace.append(dict(round=number, agent=i, spatial_sources=list(spatial),
                                  temporal_sources=list(temporal), reused=reuse is not None,
                                  output=output))
            previous = current
            # Algorithm 1 aggregates this round's agent outputs. The summary is the
            # scored answer after the last round and is not an input to the next round.
            spatial = {str(i): current[i] for i in range(policy.agents)}
            messages, _ = prompts.messages(item['question'], 0, spatial, {}, decision=True, tools=tool_call)
            decision = journal.call(f'{prefix}/round/{number}/summary', messages, backend, phase=phase)
        return dict(key=prefix, benchmark=item['benchmark'], text=decision, invalid=False,
                    graph=graph, trace=trace, aggregation='per_round_decision', track=policy.track)
    except InvalidGeneration as exc:
        return dict(key=prefix, benchmark=item['benchmark'], text='', invalid=True,
                    reason=str(exc), graph=graph, trace=trace, track=policy.track)
