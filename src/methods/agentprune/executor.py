"""Current-round spatial DAG execution with immutable previous-round memory."""
import hashlib
import torch
from .prompts import render, role_names


def seed_for(seed, identity):
    return int.from_bytes(hashlib.sha256(f'{seed}:{identity}'.encode()).digest()[:8], 'big') % (2**63-1)


def execute(graph, item, generate, *, identity, training=False, dense=False):
    # Deliberately consume only public fields; references are never passed to generate.
    benchmark, question = item['benchmark'], item['question']
    roles = role_names(benchmark, graph.config.agents)
    rng = torch.Generator().manual_seed(seed_for(graph.config.seed, identity))
    previous, traces = {}, []
    log_probability = torch.tensor(0., requires_grad=training)
    for round_index in range(graph.config.rounds(benchmark)):
        spatial, temporal, logp = graph.realize(round_index, rng, training=training, dense=dense)
        log_probability = log_probability + logp
        current, calls = {}, []
        for node in graph.order(spatial):
            inbox = [dict(agent=i, role=roles[i], output=current[i]) for i, j in spatial if j == node]
            memory = [dict(agent=i, role=roles[i], output=previous[i]) for i, j in temporal if j == node]
            prompt = render(benchmark, question, roles[node], inbox, memory, answer_contract=graph.config.answer_contract)
            call_id = f'{identity}/round/{round_index}/agent/{node}'
            current[node] = generate(call_id, prompt)
            calls.append(dict(call_id=call_id, agent=node, spatial=inbox, temporal=memory,
                              output_sha256=hashlib.sha256(current[node].encode()).hexdigest()))
        traces.append(dict(round=round_index, spatial=spatial, temporal=temporal, calls=calls))
        previous = current
    final_peers = [dict(agent=i, role=roles[i], output=previous[i]) for i in range(graph.config.agents)]
    final_prompt = render(benchmark, question, 'Final decision maker', final_peers, [], final=True, answer_contract=graph.config.answer_contract)
    answer = generate(f'{identity}/aggregate', final_prompt)
    return dict(answer=answer, trace=traces, aggregation=final_peers), log_probability
