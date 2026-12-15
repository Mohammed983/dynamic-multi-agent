"""Offline output-contract regressions; synthetic tasks only, no model/evaluator."""
import json
from dataclasses import replace
import pytest
from src.method_protocol import TaskView, MethodCompletion
from src.methods.dysco import prompts, parsing
from src.methods.dysco.code import CodeAdapter, CONTRACT, PREVIOUS_CONTRACT, envelope
from src.methods.dysco.policy import Policy, State
from src.methods.dysco.runner import execute


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import socket
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    def forbidden(*a, **kw):
        pytest.fail('Network access forbidden in offline contract checks')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)


@pytest.mark.parametrize('benchmark', ['gsm8k','aqua_rat','multi_arith','svamp','mmlu','humaneval'])
def test_six_benchmark_reasoning_first_stages_and_replay(benchmark):
    code = benchmark == 'humaneval'
    option = benchmark in ('aqua_rat', 'mmlu')
    task = TaskView(benchmark+'/toy', benchmark,
        'def increment(x):\n    """Add one."""\n' if code else 'What is one plus one? A: 2 B: 3',
        'code' if code else 'option' if option else 'numeric', 'ABCD' if benchmark=='mmlu' else 'ABCDE')
    answer = '    return x + 1\n' if code else 'A' if option else '2'
    saved = {}
    def call(slot, request):
        prompt = request.messages[0]['content']
        if '/solve/' in slot:
            if code:
                assert '"reasoning", "answer", "confidence", in that order' in prompt
                text = json.dumps(dict(reasoning='Add one.',answer=answer,confidence=.8))
            else:
                assert prompt.index('Key Reasoning:') < prompt.index('Final Answer:')
                text = f'Key Reasoning: One plus one is two.\nFinal Answer: {answer}\nConfidence: 0.8'
        elif '/revise/' in slot:
            if code:
                assert '"reasoning", "decision", "answer"' in prompt
                # A matching repeated function and an outer JSON fence are formatting only.
                row = dict(reasoning='Add one.',decision='keep',answer=task.question+answer,adopted_feedback=[],confidence=.8)
                text = '```json\n'+json.dumps(row)+'\n```'
            else:
                fields = prompt.rsplit('Return exactly these fields in order:',1)[1]
                assert fields.index('Revision Reason:') < fields.index('New Final Answer:')
                text = f'Revision Reason: One plus one is two.\nDecision: keep\nNew Final Answer: {answer}\nAdopted Feedback: None\nNew Confidence: 0.8'
        elif '/critique/' in slot:
            text = 'Agreement: agree\nKey Reason: Correct.\nPossible Issue: None\nSuggested Revision: None'
        else:
            text = 'Score: 0.8\nRationale: Correct.'
        completion = MethodCompletion(text,None,None,None,'stop',False,None,0.)
        saved[slot] = request, completion
        return completion
    policy = Policy(6,3,2,.3,.2,.25,.15,.1,.5,.5,.3,2048)
    result = execute(task,policy,call,code_contract=CONTRACT if code else None)
    assert result['prediction'] == answer and len(saved) == 30
    def replay(slot,request):
        old,completion = saved[slot]
        assert old == request
        return completion
    assert execute(task,policy,replay,code_contract=CONTRACT if code else None) == result
    if code:
        assert any(r['envelope_normalized'] and r['scaffold_removed'] for r in result['trace'][-1]['code_records'])
        with pytest.raises(ValueError,match='Unknown HumanEval contract'):
            execute(task,policy,None,code_contract=PREVIOUS_CONTRACT)


TASK = TaskView('humaneval/toy','humaneval','def increment(x):\n    """Add one."""\n','code','ABCDE')

@pytest.mark.parametrize('body',[
    'def wrong(x):\n    return x + 1\n',
    'def increment(x, y):\n    return x + y\n',
    'import os\ndef increment(x):\n    return x + 1\n',
    'def increment(x):\n    return x + 1\nprint(1)\n',
    '@decorator\ndef increment(x):\n    return x + 1\n',
    'def increment(x): return x + 1\n',
])
def test_ambiguous_programs_are_not_repaired(body):
    with pytest.raises(parsing.ProtocolError):
        CodeAdapter(TASK).solve(json.dumps(dict(reasoning='r',answer=body,confidence=.8)),TASK)


@pytest.mark.parametrize('text',[
    'Intro\n```json\n{}\n```', '```json\n{}\n```\nprose',
    '```json\n{}\n```\n```json\n{}\n```',
    '```json\n{"answer":"x","answer":"y","reasoning":"r","confidence":0.8}\n```',
])
def test_fences_do_not_hide_ambiguity_or_duplicate_keys(text):
    with pytest.raises(parsing.ProtocolError): envelope(text)


def test_reasoning_numbers_never_replace_explicit_answer():
    task = TaskView('gsm8k/toy','gsm8k','toy','numeric','ABCDE')
    assert parsing.solve('Key Reasoning: 999 and 42\nFinal Answer: 2\nConfidence: 0.8',task)[0]=='2'
    with pytest.raises(parsing.ProtocolError):
        parsing.solve('Key Reasoning: 2\nFinal Answer: unknown\nConfidence: 0.8',task)
