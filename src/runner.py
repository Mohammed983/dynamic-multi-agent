"""Synchronous reasoning engine. Reference answers are deliberately absent from this API."""
from dataclasses import asdict
from time import perf_counter
from copy import deepcopy
import uuid
import json
from .agents import Agent
from .communication import route_messages
from .controllers.base import Controller
from .features import FEATURE_VERSION, FeatureExtractor
from .llm_client import LLMBackend
from .evaluation import vote_for_format, validate_option_labels
from .roles import ReasoningRole
from .topology import make_topology, validate_graph


def run_question(question: str, backend: LLMBackend, count: int = 4, rounds: int = 2,
                 topology: str = 'fully_connected', sparse_edges: tuple = (),
                 controller: Controller | None = None, allow_self_loops: bool = False, *,
                 roles: tuple[ReasoningRole, ...] | None = None, answer_format: str = 'numeric',
                 prompt_style: str = 'default', option_labels: str = 'ABCDE',
                 on_round_complete=None, backend_settings=None, snapshot_metadata=None) -> dict:
    """Fresh synchronized reasoning, optionally capturing each completed round."""
    return _run_question(question, backend, count, rounds, topology, sparse_edges,
                         controller, allow_self_loops, roles=roles, answer_format=answer_format,
                         prompt_style=prompt_style, option_labels=option_labels,
                         on_round_complete=on_round_complete, backend_settings=backend_settings,
                         snapshot_metadata=snapshot_metadata)


def _run_question(question: str, backend: LLMBackend, count: int = 4, rounds: int = 2,
                 topology: str = 'fully_connected', sparse_edges: tuple = (),
                 controller: Controller | None = None, allow_self_loops: bool = False, *,
                 roles: tuple[ReasoningRole, ...] | None = None, answer_format: str = 'numeric',
                 prompt_style: str = 'default', option_labels: str = 'ABCDE',
                 on_round_complete=None, backend_settings=None, snapshot_metadata=None,
                 _restored=None) -> dict:
    """Round 1 independent; every later round reads only a completed snapshot.

    Inference is sequential, but communication uses a round barrier. Reported
    wall time is actual sequential execution, not hypothetical parallel latency.
    """
    if rounds < 1:
        raise ValueError('At least one reasoning round is required.')
    validate_option_labels(option_labels)
    if answer_format not in {'numeric', 'option', 'code'}:
        raise ValueError('Answer format must be numeric, option, or code.')
    if answer_format == 'code':
        from .code_support import CODE_FEATURE_SEMANTICS, parse_continuation, synthesis_prompt
        if roles is not None:
            raise ValueError('Code agents use the same instruction, without role overrides.')
        if controller is not None and hasattr(controller, 'provenance') and controller.provenance.get('feature_semantics') != CODE_FEATURE_SEMANTICS:
            raise ValueError('Code controllers require python_ast_v1 checkpoint semantics.')
    elif controller is not None and getattr(controller, 'provenance', {}).get('feature_semantics') == 'python_ast_v1':
        raise ValueError('Code controller cannot be used for numeric/option tasks.')
    if prompt_style not in {'default', 'concise_option_v2'} or (prompt_style != 'default' and answer_format != 'option'):
        raise ValueError('Invalid prompt style or incompatible answer format.')
    if roles is not None and (len(roles) != count or any(not isinstance(r, ReasoningRole) for r in roles)):
        raise ValueError('Provide exactly one valid role per agent.')
    if (topology == 'dynamic') != (controller is not None):
        raise ValueError('Dynamic topology requires a controller; static graphs cannot use one.')
    descriptor = None
    policy = None
    if on_round_complete is not None or _restored is not None:
        from .snapshots import backend_descriptor, controller_descriptor
        descriptor = backend_descriptor(backend, backend_settings)
        policy = controller_descriptor(controller)
    start = perf_counter()
    agents = [Agent(i, backend, role=roles[i] if roles else None, answer_format=answer_format,
                    prompt_style=prompt_style, option_labels=option_labels) for i in range(count)]
    graph = make_topology(topology, count, sparse_edges, allow_self_loops)
    history, records = [], []
    extractor = FeatureExtractor()
    previous = {}
    completed = 0
    if _restored is not None:
        completed = _restored['completed_round']
        from .agents import Response
        for agent, saved in zip(agents, _restored['agents']):
            agent.history = [Response(**r) for r in saved['history']]
        history = [tuple(a.history[n] for a in agents) for n in range(completed)]
        records = deepcopy(_restored['trace'])
        previous = {r.agent_id: r for r in history[-1]}
    configured_edges = sorted(graph.edges())
    for round_number in range(completed + 1, rounds + 1):
        candidates = None
        if round_number == 1:
            inboxes = {i: () for i in range(count)}
            edges = []
        else:
            if controller is not None:
                candidates = extractor.extract(tuple(history), allow_self_loops, answer_format=answer_format, option_labels=option_labels)
                graph = controller.select(candidates, count)
                validate_graph(graph, count, allow_self_loops)
            inboxes = route_messages(graph, previous, allow_self_loops)
            edges = sorted(graph.edges())
        responses = tuple(agent.reason(question, round_number, inboxes[agent.agent_id]) for agent in agents)
        history.append(responses)
        previous = {r.agent_id: r for r in responses}
        records.append({'round': round_number, 'edges': edges, 'active_edges': len(edges),
                        'messages': {str(i): [asdict(m) for m in inboxes[i]] for i in inboxes},
                        'responses': [asdict(r) for r in responses],
                        'candidate_features': None if candidates is None else {
                            'edges': candidates.edges, 'names': list(extractor.names),
                            'feature_version': FEATURE_VERSION,
                            'values': candidates.values.tolist()}})
        if on_round_complete is not None:
            from .snapshots import capture_snapshot
            on_round_complete(capture_snapshot(
                question=question, agents=agents, trace=records, backend_settings=descriptor,
                topology=topology, configured_edges=configured_edges,
                allow_self_loops=allow_self_loops, controller=policy, metadata=snapshot_metadata))
    all_responses = [r for row in history for r in row]
    input_tokens = sum(r.input_tokens for r in all_responses)
    output_tokens = sum(r.output_tokens for r in all_responses)
    synthesis = None
    if answer_format == 'code':
        prompt = synthesis_prompt(question, history[-1])
        completion = backend.generate(prompt)
        parsed = parse_continuation(question, completion.text)
        synthesis = {'prompt': prompt, 'text': completion.text, 'code_result': asdict(parsed),
                     'input_tokens': completion.input_tokens, 'output_tokens': completion.output_tokens,
                     'latency': completion.latency}
        input_tokens += completion.input_tokens
        output_tokens += completion.output_tokens
        prediction = parsed.continuation
        for record in records:
            for response in record['responses']:
                response['code_result'] = asdict(parse_continuation(question, response['text']))
            if record['candidate_features'] is not None:
                record['candidate_features']['feature_semantics'] = CODE_FEATURE_SEMANTICS
    else:
        prediction = vote_for_format((r.answer for r in history[-1]), answer_format, option_labels=option_labels)
    result = {'question': question, 'model': backend.model, 'simulated': backend.simulated,
            'token_usage_kind': 'whitespace_estimate' if backend.simulated else 'provider_reported',
            'agents': count, 'rounds': rounds, 'topology': topology, 'trace': records,
            'final_answers': [r.answer for r in history[-1]],
            'prediction': prediction,
            'input_tokens': input_tokens, 'output_tokens': output_tokens,
            'total_tokens': input_tokens + output_tokens, 'latency': perf_counter() - start,
            'agent_inference_latency': sum(r.latency for r in all_responses)}
    if synthesis is not None:
        result.update(synthesis=synthesis, feature_semantics=CODE_FEATURE_SEMANTICS,
                      final_program=question + prediction if parsed.syntax_status == 'valid' else None,
                      reasoning_input_tokens=input_tokens - synthesis['input_tokens'],
                      reasoning_output_tokens=output_tokens - synthesis['output_tokens'],
                      synthesis_inference_latency=synthesis['latency'])
    if roles is not None:
        result['agent_roles'] = [asdict(role) for role in roles]
    if answer_format != 'numeric':
        result['answer_format'] = answer_format
        if answer_format == 'option':
            result['option_labels'] = option_labels
    if prompt_style != 'default':
        result['prompt_style'] = prompt_style
    return result


def continue_question(state, backend: LLMBackend, additional_rounds: int, *,
                      topology=None, sparse_edges=None, controller=None,
                      on_round_complete=None, backend_settings=None) -> dict:
    """Branch from restored state; inherited settings cannot be silently overridden."""
    from .snapshots import RestoredState, restore_snapshot, backend_descriptor, controller_descriptor
    if type(additional_rounds) is not int or additional_rounds < 1:
        raise ValueError('additional_rounds must be a positive integer.')
    restored = restore_snapshot(state.snapshot if isinstance(state, RestoredState) else state)
    data = restored.snapshot.to_dict()
    saved = data['state']
    if getattr(backend, 'snapshot_continuation_supported', True) is False:
        raise ValueError('Backend journal requires whole-question execution; use a separate continuation backend.')
    descriptor = backend_descriptor(backend, backend_settings)
    if json.dumps(descriptor['reasoning'], sort_keys=True) != json.dumps(saved['backend'], sort_keys=True):
        raise ValueError('Continuation backend reasoning settings mismatch.')
    selected_topology = saved['topology'] if topology is None else topology
    if sparse_edges is not None and selected_topology != 'static_sparse':
        raise ValueError('Explicit sparse_edges require static_sparse topology.')
    edges = tuple(saved['configured_edges'] if sparse_edges is None else sparse_edges)
    policy = controller_descriptor(controller)
    if selected_topology == 'dynamic' and controller is None:
        raise ValueError('Dynamic continuation requires an explicit stateless controller.')
    if selected_topology != 'dynamic' and controller is not None:
        raise ValueError('Static continuation cannot use a controller.')
    if topology is None and policy != saved['controller']:
        raise ValueError('Controller identity mismatch; select topology explicitly to branch policy.')
    roles = tuple(ReasoningRole(**a['role']) for a in saved['agents']) if saved['agents'][0]['role'] else None
    run_id = str(uuid.uuid4())
    result = _run_question(
        saved['question'], backend, len(saved['agents']), saved['completed_round'] + additional_rounds,
        selected_topology, edges, controller, saved['allow_self_loops'], roles=roles,
        answer_format=saved['answer_format'], prompt_style=saved['prompt_style'],
        option_labels=saved['option_labels'], on_round_complete=on_round_complete,
        backend_settings=descriptor, snapshot_metadata={**data['provenance']['metadata'],
                                                       'parent_snapshot_id': restored.snapshot.snapshot_id,
                                                       'run_id': run_id}, _restored=saved)
    inherited = {key: sum(r[key] for a in saved['agents'] for r in a['history'])
                 for key in ('input_tokens', 'output_tokens')}
    new = {key: result[key] - inherited[key] for key in inherited}
    for usage in (inherited, new):
        usage['total_tokens'] = usage['input_tokens'] + usage['output_tokens']
    result.update(parent_snapshot_id=restored.snapshot.snapshot_id, run_id=run_id,
                  inherited_usage=inherited, continuation_usage=new,
                  combined_usage={key: result[key] for key in inherited},
                  continuation_operational=descriptor['operational'],
                  continuation_policy={'topology': selected_topology,
                                       'configured_edges': sorted([list(e) for e in make_topology(
                                           selected_topology, len(saved['agents']), edges,
                                           saved['allow_self_loops']).edges()]), 'controller': policy})
    return result
