"""Synchronous DySCo stage barriers; public tasks only, no evaluators or labels."""
from dataclasses import asdict

from ...method_protocol import TaskView, validate_completion
from . import VARIANT
from . import parsing, prompts
from .policy import State, aggregate, select, stopped, update_trust

SUPPORTED = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu')


def execute(task, policy, call, *, checkpoint=None, code_contract=None):
    if not isinstance(task, TaskView):
        raise ValueError('DySCo accepts only the public TaskView boundary.')
    code = None
    if code_contract is not None:
        from .code import CodeAdapter, CONTRACT
        if code_contract != CONTRACT:
            raise ValueError('Unknown HumanEval contract.')
        if task.benchmark == 'humaneval':
            code = CodeAdapter(task)
    expected = 'code' if code else 'option' if task.benchmark in {'aqua_rat', 'mmlu'} else 'numeric'
    if task.benchmark not in SUPPORTED and code is None:
        return dict(variant=VARIANT, key=task.key, status='unsupported_method', prediction=None,
                    completed_rounds=0, trace=[], reason='No faithful code aggregation/verifier mapping.')
    if task.answer_format != expected or task.option_labels != ('ABCD' if task.benchmark == 'mmlu' else 'ABCDE'):
        raise ValueError('Incompatible benchmark format/labels.')

    response_hashes = {}
    def ask(round_number, stage, agent, request):
        slot = f'{task.key}/round/{round_number}/{stage}/{agent}'
        result = validate_completion(call(slot, request))
        if result.refusal or result.finish_reason != 'stop':
            raise parsing.ProtocolError('refused_filtered_or_truncated_response')
        if code:
            from ...arithmetic_data import object_hash
            response_hashes[slot] = object_hash(asdict(result))
        return result.text

    parser = code if code else parsing
    identity = code.identity if code else lambda s: s.answer
    states = []
    for agent in range(policy.agents):
        values = parser.solve(ask(0, 'solve', agent, code.solve_prompt(task) if code else prompts.solve(task)), task)
        states.append(State(agent, *values, 1 / policy.agents))
    states = tuple(states)
    vote = aggregate(states, identity=identity)
    trace = [dict(round=0, states=[asdict(s) for s in states], edges=[], vote=vote, stop=False)]
    if checkpoint:
        checkpoint(task.key, 0, trace[-1])
    reason = 'max_rounds'
    for round_number in range(1, policy.rounds + 1):
        old = states  # Every selection and targeted critique uses this immutable batch.
        edges, candidates = select(old, policy, identity=identity)
        messages = []
        for sender, receiver in edges:
            text = ask(round_number, 'critique', f'{sender}/to/{receiver}',
                       (code.critique_prompt if code else prompts.critique)(task, old[sender], old[receiver]))
            parsed = parsing.critique(text)
            messages.append(dict(sender=sender, receiver=receiver, trust=old[sender].trust,
                                 answer=old[sender].answer, critique=text, parsed=parsed))
        revised, revisions = [], []
        for previous in old:
            inbox = [dict(neighbor_id=m['sender'], trust=m['trust'], answer=m['answer'], critique=m['critique'])
                     for m in messages if m['receiver'] == previous.agent]
            text = ask(round_number, 'revise', previous.agent, (code.revise_prompt if code else prompts.revise)(task, previous, inbox))
            answer, reasoning, confidence, adopted = parser.revise(
                text, task, previous, [m['neighbor_id'] for m in inbox])
            revised.append(State(previous.agent, answer, reasoning, confidence, previous.trust))
            revisions.append(dict(agent=previous.agent, neighbors=[m['neighbor_id'] for m in inbox],
                                  adopted_feedback=adopted))
        # Verifiers see one completed revised state, never peers, trust, confidence or references.
        verifier = [parsing.verifier(ask(round_number, 'verify', s.agent, (code.verifier_prompt if code else prompts.verifier)(task, s)))
                    for s in revised]
        states, agreement = update_trust(old, tuple(revised), verifier, policy, identity=identity)
        vote = aggregate(states, identity=identity)
        halt = stopped(vote, policy)
        trace.append(dict(round=round_number, previous_states=[asdict(s) for s in old],
                          candidates=candidates, edges=[list(e) for e in edges], messages=messages,
                          revisions=revisions, verifier_scores=verifier, agreement=agreement,
                          states=[asdict(s) for s in states], vote=vote, stop=halt))
        if code:
            trace[-1]['code_records'] = list(code.records)
        if checkpoint:
            checkpoint(task.key, round_number, trace[-1])
        if halt:
            reason = 'entropy_below_threshold'
            break
    selection = None
    if code:
        winning_key = vote['prediction']
        if winning_key is not None:
            from ...arithmetic_data import object_hash
            import hashlib
            representative = min((s for s in states if code.identity(s)==winning_key),
                                 key=lambda s:(-s.trust*s.confidence,s.agent))
            source_slot = f'{task.key}/round/{round_number}/revise/{representative.agent}'
            selection = dict(winning_key=winning_key,agent=representative.agent,round=round_number,
                source_slot=source_slot,completion_sha256=response_hashes[source_slot],
                continuation_sha256=hashlib.sha256(representative.answer.encode()).hexdigest())
        vote = dict(vote)
        vote['prediction'] = code.representative(states, vote['prediction'])
    result = dict(variant=VARIANT, key=task.key, status='completed' if vote['prediction'] is not None else 'unresolved',
                prediction=vote['prediction'], completed_rounds=round_number, stop_reason=reason, trace=trace)

    if code:
        result['code_selection'] = selection
    return result
