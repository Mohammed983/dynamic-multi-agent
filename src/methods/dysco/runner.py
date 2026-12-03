"""Synchronous DySCo stage barriers; public tasks only, no evaluators or labels."""
from dataclasses import asdict

from ...method_protocol import TaskView, validate_completion
from . import VARIANT
from . import parsing, prompts
from .policy import State, aggregate, select, stopped, update_trust

SUPPORTED = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu')


def execute(task, policy, call, *, checkpoint=None):
    if not isinstance(task, TaskView):
        raise ValueError('DySCo accepts only the public TaskView boundary.')
    expected = 'option' if task.benchmark in {'aqua_rat', 'mmlu'} else 'numeric'
    if task.benchmark not in SUPPORTED:
        return dict(variant=VARIANT, key=task.key, status='unsupported_method', prediction=None,
                    completed_rounds=0, trace=[], reason='No faithful code aggregation/verifier mapping.')
    if task.answer_format != expected or task.option_labels != ('ABCD' if task.benchmark == 'mmlu' else 'ABCDE'):
        raise ValueError('Incompatible benchmark format/labels.')

    def ask(round_number, stage, agent, request):
        slot = f'{task.key}/round/{round_number}/{stage}/{agent}'
        result = validate_completion(call(slot, request))
        if result.refusal or result.finish_reason != 'stop':
            raise parsing.ProtocolError('refused_filtered_or_truncated_response')
        return result.text

    states = []
    for agent in range(policy.agents):
        values = parsing.solve(ask(0, 'solve', agent, prompts.solve(task)), task)
        states.append(State(agent, *values, 1 / policy.agents))
    states = tuple(states)
    vote = aggregate(states)
    trace = [dict(round=0, states=[asdict(s) for s in states], edges=[], vote=vote, stop=False)]
    if checkpoint:
        checkpoint(task.key, 0, trace[-1])
    reason = 'max_rounds'
    for round_number in range(1, policy.rounds + 1):
        old = states  # Every selection and targeted critique uses this immutable batch.
        edges, candidates = select(old, policy)
        messages = []
        for sender, receiver in edges:
            text = ask(round_number, 'critique', f'{sender}/to/{receiver}',
                       prompts.critique(task, old[sender], old[receiver]))
            parsed = parsing.critique(text)
            messages.append(dict(sender=sender, receiver=receiver, trust=old[sender].trust,
                                 answer=old[sender].answer, critique=text, parsed=parsed))
        revised, revisions = [], []
        for previous in old:
            inbox = [dict(neighbor_id=m['sender'], trust=m['trust'], answer=m['answer'], critique=m['critique'])
                     for m in messages if m['receiver'] == previous.agent]
            text = ask(round_number, 'revise', previous.agent, prompts.revise(task, previous, inbox))
            answer, reasoning, confidence, adopted = parsing.revise(
                text, task, previous, [m['neighbor_id'] for m in inbox])
            revised.append(State(previous.agent, answer, reasoning, confidence, previous.trust))
            revisions.append(dict(agent=previous.agent, neighbors=[m['neighbor_id'] for m in inbox],
                                  adopted_feedback=adopted))
        # Verifiers see one completed revised state, never peers, trust, confidence or references.
        verifier = [parsing.verifier(ask(round_number, 'verify', s.agent, prompts.verifier(task, s)))
                    for s in revised]
        states, agreement = update_trust(old, tuple(revised), verifier, policy)
        vote = aggregate(states)
        halt = stopped(vote, policy)
        trace.append(dict(round=round_number, previous_states=[asdict(s) for s in old],
                          candidates=candidates, edges=[list(e) for e in edges], messages=messages,
                          revisions=revisions, verifier_scores=verifier, agreement=agreement,
                          states=[asdict(s) for s in states], vote=vote, stop=halt))
        if checkpoint:
            checkpoint(task.key, round_number, trace[-1])
        if halt:
            reason = 'entropy_below_threshold'
            break
    return dict(variant=VARIANT, key=task.key, status='completed' if vote['prediction'] is not None else 'unresolved',
                prediction=vote['prediction'], completed_rounds=round_number, stop_reason=reason, trace=trace)
