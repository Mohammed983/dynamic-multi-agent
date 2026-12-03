from dataclasses import replace
import json
from pathlib import Path
import pytest

from src.method_protocol import TaskView, MethodCompletion
from src.methods.dysco import prompts, parsing
from src.methods.dysco.execution import Caller, artifact, inspect_ledger
from src.methods.dysco.policy import Policy
from src.methods.dysco.runner import execute
from src.methods.dysco.study import ConsensusFixture


def policy(**kw):
    return replace(Policy(6, 3, 2, .3, .2, .25, .15, .1, .5, .5, .3, 2048), **kw)


def plan(**kw):
    return dict(plan_id='fixture-dysco-identity', budget_nano_usd=10**9, context_token_limit=128000,
                generation=dict(model='gpt-4o-mini-2024-07-18', max_output_tokens=2048, temperature=1,
                    timeout=60, minimum_request_interval_seconds=5,
                    pricing=dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75,
                                 output_nano_usd_per_token=600)), **kw)


TASK = TaskView('gsm8k/q', 'gsm8k', 'What is three plus three?', 'numeric', 'ABCDE')


@pytest.mark.parametrize('benchmark,fmt,labels', [('gsm8k','numeric','ABCDE'),('multi_arith','numeric','ABCDE'),
    ('svamp','numeric','ABCDE'), ('aqua_rat','option','ABCDE'), ('mmlu','option','ABCD')])
def test_offline_pipeline_all_supported_and_independent_start(tmp_path, benchmark, fmt, labels):
    task = replace(TASK, benchmark=benchmark, answer_format=fmt, option_labels=labels)
    backend = ConsensusFixture()
    caller = Caller(tmp_path, plan(), lambda: backend, simulated=True, call_limit=78)
    value = execute(task, policy(), caller.call, checkpoint=caller.checkpoint)
    assert value['completed_rounds'] == 1 and value['stop_reason'] == 'entropy_below_threshold'
    assert value['prediction'] == ('A' if fmt == 'option' else '6')
    ledger, state = inspect_ledger(tmp_path, plan(), simulated=True)
    assert state['physical_calls'] == 30  # 6 solve + 12 targeted critiques + 6 revise + 6 judges.
    assert len(value['trace'][1]['messages']) == 12
    assert value['trace'][0]['edges'] == [] and not value['trace'][0]['stop']
    assert all(s['trust'] == 1/6 for s in value['trace'][0]['states'])
    assert execute(task, policy(), caller.call, checkpoint=caller.checkpoint) == value
    assert caller.ledger.inspect()['physical_calls'] == 30
    assert state['known_cost_nano_usd'] > 0


def test_trace_has_no_unselected_peer_or_new_state_exposure():
    seen = []
    fixture = ConsensusFixture()
    def call(slot, request):
        seen.append((slot, request.messages[0]['content']))
        return fixture.generate_request(request)
    result = execute(TASK, policy(), call)
    revised = result['trace'][1]
    assert all(set(r['neighbors']) == {s for s,r2 in revised['edges'] if r2 == r['agent']}
               for r in revised['revisions'])
    stages = [slot.split('/round/')[1].split('/')[1] for slot,_ in seen]
    assert stages == ['solve']*6+['critique']*12+['revise']*6+['verify']*6
    assert all('Synthetic fixture reasoning.' in text and 'Fixture unchanged.' not in text
               for slot,text in seen if '/critique/' in slot)
    assert all('Fixture unchanged.' in text and 'Confidence:' not in text and 'trust' not in text.lower()
               for slot,text in seen if '/verify/' in slot)
    assert all('reference' not in text.lower() for slot,text in seen if '/solve/' in slot)


def test_max_rounds_and_no_initial_stop():
    value = execute(TASK, policy(entropy_threshold=0),
                    lambda s,r: ConsensusFixture().generate_request(r))
    assert value['completed_rounds'] == 3 and value['stop_reason'] == 'max_rounds'
    assert len(value['trace']) == 4


def test_public_task_boundary_and_unsupported_no_calls():
    with pytest.raises(ValueError, match='TaskView'):
        execute(dict(key='x', reference='CANARY'), policy(), lambda *a: pytest.fail('call'))
    value = execute(replace(TASK, benchmark='humaneval', answer_format='code'), policy(),
                    lambda *a: pytest.fail('Unsupported benchmark dispatched'))
    assert value['status'] == 'unsupported_method' and value['completed_rounds'] == 0


def test_partial_round_resumes_without_repeating_committed_calls(tmp_path):
    fixture = ConsensusFixture()
    class Interrupt:
        def __init__(self):
            self.count = 0
        def generate_request(self, request):
            self.count += 1
            if self.count == 9:
                raise KeyboardInterrupt()
            return fixture.generate_request(request)
    first = Caller(tmp_path, plan(), Interrupt, simulated=True, call_limit=78)
    with pytest.raises(KeyboardInterrupt):
        execute(TASK, policy(), first.call)
    _, state = inspect_ledger(tmp_path, plan(), simulated=True)
    assert state['physical_calls'] == 9 and len(state['responses']) == 8
    assert len(state['unresolved_slots']) == 1
    with pytest.raises(RuntimeError, match='ambiguous'):
        execute(TASK, policy(), Caller(tmp_path, plan(), lambda: pytest.fail('dispatch'),
                simulated=True, call_limit=78).call)


def test_known_failure_explicit_retry_and_accounting(tmp_path):
    class KnownFailure:
        last_response = None
        def generate_request(self, request):
            self.last_response = dict(usage=dict(input_tokens=10, output_tokens=2, total_tokens=12, cached_input_tokens=4))
            raise RuntimeError('secret text must not be journaled')
    first = Caller(tmp_path, plan(), KnownFailure, simulated=True, call_limit=78)
    request = prompts.solve(TASK)
    with pytest.raises(RuntimeError, match='request failed'):
        first.call('slot', request)
    assert 'secret text' not in (tmp_path/'calls.jsonl').read_text()
    _, state = inspect_ledger(tmp_path, plan(), simulated=True)
    assert state['known_cost_nano_usd'] == 2400
    with pytest.raises(RuntimeError, match='restart-slot'):
        Caller(tmp_path, plan(), ConsensusFixture, simulated=True, call_limit=78).call('slot',request)
    second = Caller(tmp_path, plan(), ConsensusFixture, simulated=True, call_limit=78, restart_slots=['slot'])
    second.call('slot',request)
    after = second.ledger.inspect()
    assert after['physical_calls'] == 2 and len(after['responses']) == 1
    assert after['known_cost_nano_usd'] > state['known_cost_nano_usd']
    assert list(after['attempts'].values())[1]['start']['parent'] == list(after['attempts'])[0]


def test_recover_known_failure_inside_critique_batch(tmp_path):
    class FailsNinth(ConsensusFixture):
        def __init__(self):
            super().__init__()
            self.count = 0
        def generate_request(self, request):
            self.count += 1
            if self.count == 9:
                self.last_response = dict(usage=dict(input_tokens=5,output_tokens=1,total_tokens=6,cached_input_tokens=0))
                raise RuntimeError('Known usage failure')
            return super().generate_request(request)
    first = Caller(tmp_path, plan(), FailsNinth, simulated=True, call_limit=78)
    with pytest.raises(RuntimeError): execute(TASK, policy(), first.call, checkpoint=first.checkpoint)
    _, state = inspect_ledger(tmp_path, plan(), simulated=True)
    assert len(state['responses']) == 8
    second = Caller(tmp_path, plan(), ConsensusFixture, simulated=True, call_limit=78,
                    restart_slots=state['failed_slots'])
    outcome = execute(TASK, policy(), second.call, checkpoint=second.checkpoint)
    assert outcome['status'] == 'completed'
    assert second.ledger.inspect()['physical_calls'] == 31
    assert len(second.ledger.inspect()['responses']) == 30
    assert len(second.used_restarts) == 1


def test_deadline_and_refused_or_truncated_content(tmp_path):
    caller = Caller(tmp_path, plan(), lambda: pytest.fail('provider construction after deadline'),
                    simulated=True, call_limit=78, deadline=0)
    with pytest.raises(RuntimeError, match='deadline'): caller.call('slot', prompts.solve(TASK))
    assert not (tmp_path/'calls.jsonl').exists()
    from src.methods.dysco.parsing import ProtocolError
    for change in ({'refusal':True}, {'finish_reason':'length'}, {'finish_reason':'content_filter'}):
        result = replace(ConsensusFixture().generate_request(prompts.solve(TASK)), **change)
        with pytest.raises(ProtocolError, match='refused_filtered_or_truncated'):
            execute(TASK, policy(), lambda *a: result)


@pytest.mark.parametrize('change', ['usage', 'model', 'tokens'])
def test_bad_usage_or_model_blocks_other_slots(tmp_path, change):
    result = ConsensusFixture().generate_request(prompts.solve(TASK))
    if change == 'usage':
        result = replace(result, usage=None)
    elif change == 'model':
        result = replace(result, model='wrong-model')
    else:
        result = replace(result, usage=dict(input_tokens=10,output_tokens=9999,total_tokens=10009,cached_input_tokens=0))
    class Wrong:
        def generate_request(self, request): return result
    caller = Caller(tmp_path, plan(), Wrong, simulated=True, call_limit=78)
    with pytest.raises(RuntimeError): caller.call('slot', prompts.solve(TASK))
    assert 'slot' in caller.ledger.inspect()['responses']
    other = Caller(tmp_path, plan(), lambda: pytest.fail('more generation'), simulated=True, call_limit=78)
    with pytest.raises(RuntimeError): other.call('different', prompts.solve(TASK))


def test_physical_call_cap_context_budget_and_changed_prompt(tmp_path):
    caller = Caller(tmp_path, plan(), ConsensusFixture, simulated=True, call_limit=1)
    request = prompts.solve(TASK)
    caller.call('slot', request)
    with pytest.raises(RuntimeError, match='ceiling'): caller.call('other', request)
    with pytest.raises(ValueError, match='prompt differs'):
        caller.call('slot', prompts.solve(replace(TASK, question='different')))
    small = plan()
    small['budget_nano_usd'] = 1
    with pytest.raises(RuntimeError, match='budget'):
        Caller(tmp_path/'small', small, ConsensusFixture, simulated=True, call_limit=78).call('slot', request)
    assert not (tmp_path/'small'/'calls.jsonl').exists()
    bounded = plan(); bounded['context_token_limit'] = 2100
    with pytest.raises(RuntimeError, match='context'):
        Caller(tmp_path/'context', bounded, ConsensusFixture, simulated=True, call_limit=78).call('slot', request)


def test_corrupt_journal_and_checkpoint_rejected(tmp_path):
    caller = Caller(tmp_path, plan(), ConsensusFixture, simulated=True, call_limit=78)
    caller.call('slot', prompts.solve(TASK))
    with (tmp_path/'calls.jsonl').open('a') as f: f.write('{')
    with pytest.raises(ValueError): inspect_ledger(tmp_path, plan(), simulated=True)
    artifact(tmp_path, 'rounds', ['x',1], 'id', {'value':1})
    with pytest.raises(ValueError, match='replay differs'):
        artifact(tmp_path,'rounds',['x',1],'id', {'value':2})


def test_observed_keep_mismatch_remains_invalid_and_committed_on_replay(tmp_path):
    observed = json.loads((Path(__file__).parent/'fixtures/dysco_revision_keep_mismatch.json').read_text())
    class Observed(ConsensusFixture):
        def generate_request(self, request):
            result = super().generate_request(request)
            text = request.messages[0]['content']
            if 'Decision: <' in text:
                return replace(result, text=observed['revision'])
            if 'Final Answer: <' in text:
                return replace(result, text=observed['previous_solve'])
            return result
    caller = Caller(tmp_path, plan(), Observed, simulated=True, call_limit=78)
    with pytest.raises(parsing.ProtocolError, match='inconsistent_revision_decision'):
        execute(TASK, policy(), caller.call, checkpoint=caller.checkpoint)
    _, before = inspect_ledger(tmp_path, plan(), simulated=True)
    slot = TASK.key+'/round/1/revise/0'
    assert before['physical_calls'] == 19
    assert before['responses'][slot]['completion']['text'] == observed['revision']
    replay = Caller(tmp_path, plan(), lambda: pytest.fail('Invalid response caused regeneration'),
                    simulated=True, call_limit=78)
    with pytest.raises(parsing.ProtocolError, match='inconsistent_revision_decision'):
        execute(TASK, policy(), replay.call, checkpoint=replay.checkpoint)
    assert replay.ledger.inspect()['physical_calls'] == before['physical_calls']


def test_revision_contract_uses_answer_field_even_when_reasoning_disagrees():
    from src.methods.dysco.policy import State
    observed = json.loads((Path(__file__).parent/'fixtures/dysco_revision_keep_mismatch.json').read_text())
    answer, reasoning, confidence = parsing.solve(observed['previous_solve'], TASK)
    assert answer == '80' and '$98' in reasoning
    previous = State(0, answer, reasoning, confidence, 1/6)
    request = prompts.revise(TASK, previous, [])
    text = request.messages[0]['content']
    assert 'Your Previous Answer:\n80\n' in text
    assert 'The stored answer you must compare against is "80".' in text
    assert 'For ANY different answer, write Decision: revise.' in text
    assert 'not with a value in Your Previous Reasoning' in text
    assert 'changing the answer to match the\nreasoning is still revise' in text
    assert request.messages[0]['role'] == 'user'
    # Changing the decision is an explicit protocol correction, never a parser repair.
    corrected = observed['revision'].replace('Decision: keep', 'Decision: revise', 1)
    assert parsing.revise(corrected, TASK, previous, [1, 4]) == (
        '98', parsing.fields(corrected, ('Decision','New Final Answer','Revision Reason',
                                        'Adopted Feedback','New Confidence'))['Revision Reason'], .9, [])
    unchanged = observed['revision'].replace('New Final Answer: 98', 'New Final Answer: 80.0', 1)
    assert parsing.revise(unchanged, TASK, previous, [1, 4])[0] == '80'


def test_v2_observed_mismatch_stays_invalid_with_v3_prompt():
    from src.methods.dysco.policy import State
    observed = json.loads((Path(__file__).parent/'fixtures/dysco_revision_keep_mismatch_v2.json').read_text())
    answer, reasoning, confidence = parsing.solve(observed['previous_solve'], TASK)
    previous = State(0,answer,reasoning,confidence,1/6)
    assert answer == '682' and '638' in reasoning
    assert 'The stored answer you must compare against is "682".' in prompts.revise(TASK,previous,[]).messages[0]['content']
    with pytest.raises(parsing.ProtocolError,match='inconsistent_revision_decision'):
        parsing.revise(observed['revision'],TASK,previous,[2,3])
    corrected = observed['revision'].replace('Decision: keep','Decision: revise',1)
    assert parsing.revise(corrected,TASK,previous,[2,3])[0] == '638'


def test_observed_capitalized_agreement_preserves_meaning_and_limits():
    observed = json.loads((Path(__file__).parent/'fixtures/dysco_critique_capitalization.json').read_text())['critique']
    assert parsing.critique(observed)['Agreement'] == 'disagree'
    for label in ('disagree','DISAGREE','DiSaGrEe'):
        assert parsing.critique(observed.replace('Disagree',label,1))['Agreement'] == 'disagree'
    with pytest.raises(parsing.ProtocolError,match='invalid_agreement'):
        parsing.critique(observed.replace('Disagree','mostly disagree',1))
    with pytest.raises(parsing.ProtocolError,match='missing_duplicate_or_reordered_fields'):
        parsing.critique(observed.replace('Agreement:','agreement:',1))
    with pytest.raises(parsing.ProtocolError,match='120_words'):
        parsing.critique(observed+' word'*121)


def test_decision_casefold_does_not_repair_changed_keep_or_answer():
    from src.methods.dysco.policy import State
    observed = json.loads((Path(__file__).parent/'fixtures/dysco_revision_keep_mismatch_v2.json').read_text())
    previous = State(0,*parsing.solve(observed['previous_solve'],TASK),1/6)
    changed_keep = observed['revision'].replace('Decision: keep','Decision: KEEP',1)
    with pytest.raises(parsing.ProtocolError,match='inconsistent_revision_decision'):
        parsing.revise(changed_keep,TASK,previous,[2,3])
    assert parsing.revise(changed_keep.replace('New Final Answer: 638','New Final Answer: 682'),TASK,previous,[2,3])[0] == '682'
    assert parsing.revise(changed_keep.replace('Decision: KEEP','Decision: REVISE'),TASK,previous,[2,3])[0] == '638'
