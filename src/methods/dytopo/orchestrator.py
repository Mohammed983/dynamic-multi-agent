"""Barrier-based DyTopo with replayable stages and no reference/test inputs."""
from copy import deepcopy
from dataclasses import asdict

from ...arithmetic_data import object_hash
from ...method_protocol import StageRequest, TaskView
from . import prompts
from .adapters import select_final
from .routing import global_order, relevance, route, select_graph
from .schemas import ProtocolError, decode, roles


def run_task(task: TaskView, caller, encoder, *, rounds=10, threshold=0.3,
             max_in_degree=3, early_stop=True, checkpoint=None):
    if type(rounds) is not int or not 1 <= rounds <= 10 or type(early_stop) is not bool:
        raise ValueError('Invalid round/stop configuration.')
    names = roles(task)
    memories = [[] for _ in names]
    goal, trace = prompts.INITIAL_GOAL, []
    for t in range(rounds):
        outputs = []
        before = deepcopy(memories)
        try:
            for i, name in enumerate(names):
                system, user = prompts.worker(task, name, goal, before[i], t)
                request = StageRequest(task.key, t, 'worker', name, system, user)
                outputs.append(decode(caller.call(request), answer=name in {'Solver', 'Developer'}))
            texts = [o['query'] for o in outputs] + [o['key'] for o in outputs]
            # A durable caller may cache local work as well as paid stage responses.
            compute = lambda: encoder.encode(texts).tolist()
            try:
                vectors = (caller.local(task.key, t, 'embeddings', dict(texts=texts), compute)
                           if hasattr(caller, 'local') else compute())
                scores = relevance(vectors, len(names))
            except (ValueError, TypeError) as exc:
                raise ProtocolError('invalid_descriptor_embeddings') from exc
            graph = select_graph(scores, threshold, max_in_degree)
            order = global_order(graph)
            inboxes, updated = route(graph, outputs, before, t)
            system, user = prompts.manager(task, goal, outputs, order, t)
            decision = decode(caller.call(StageRequest(task.key, t, 'manager', 'Manager', system, user)),
                              manager=True)
        except ProtocolError as exc:
            return dict(task=asdict(task), profile='paper_grounded_adaptation', prediction=None,
                        status='invalid_protocol', stop_reason=str(exc), rounds=len(trace), trace=trace,
                        failed_round=t)
        record = dict(round=t, goal=goal, worker_roles=list(names), outputs=outputs,
                      embeddings=vectors, relevance=scores.tolist(),
                      edges=[dict(sender=j, recipient=i, score=graph[j][i]['score']) for j, i in sorted(graph.edges)],
                      global_order=order, inboxes=inboxes, memory_before_sha256=object_hash(before),
                      memory_after_sha256=object_hash(updated), memories=updated, manager=decision,
                      deliveries_consumed=(t + 1 < rounds and not (early_stop and decision['is_complete'])))
        # Atomic commit contains the complete round, including the manager decision.
        if checkpoint:
            checkpoint(task.key, t, record)
        trace.append(record)
        memories = updated
        if early_stop and decision['is_complete']:
            break
        goal = decision['next_goal'] or goal
    final = select_final(task, outputs, names)
    return dict(task=asdict(task), profile='paper_grounded_adaptation', **final,
                stop_reason='manager_complete' if early_stop and decision['is_complete'] else 'round_cap',
                rounds=len(trace), trace=trace, selected_round=trace[-1]['round'])
