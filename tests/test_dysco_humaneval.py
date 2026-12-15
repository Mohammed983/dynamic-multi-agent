import json
from dataclasses import replace
import pytest
from src.method_protocol import TaskView, MethodCompletion
from src.methods.dysco.code import CONTRACT, CodeAdapter, envelope
from src.methods.dysco.parsing import ProtocolError
from src.methods.dysco.policy import State, aggregate
from src.methods.dysco.plan import configuration
from src.methods.dysco.runner import execute
from src.arithmetic_data import ROOT

TASK=TaskView('humaneval/toy','humaneval','def increment(x):\n    """Add one."""\n','code','ABCDE')

@pytest.mark.parametrize('bad',[
    '{"answer":"x","answer":"y","reasoning":"r","confidence":0.8}',
    json.dumps(dict(answer='    return x\n',reasoning='r',confidence=True)),
    json.dumps(dict(answer='    return x\n',reasoning='r',confidence=2)),
    json.dumps(dict(answer='    return x\n',reasoning='r',confidence=.8,extra=1)),
])
def test_strict_envelope(bad):
    with pytest.raises(ProtocolError): envelope(bad)


def test_ast_group_and_weighted_representative():
    adapter=CodeAdapter(TASK)
    answers=[]
    for body in ('    return 16\n','    return 0x10\n','    return 17\n'):
        answers.append(adapter.solve(json.dumps(dict(answer=body,reasoning='r',confidence=.8)),TASK)[0])
    states=tuple(State(i,a,'r',.8,[0,.8,.2][i]) for i,a in enumerate(answers))
    assert adapter.identity(states[0])==adapter.identity(states[1])
    vote=aggregate(states,identity=adapter.identity)
    assert adapter.representative(states,vote['prediction'])==answers[1]


def test_code_stage_replay_and_legacy_unsupported():
    policy=configuration(ROOT/'configs/dysco.yaml')[2]
    saved={}
    def call(slot,request):
        if '/solve/' in slot or '/revise/' in slot:
            row=dict(answer='    return x + 1\n',reasoning='Add one.',confidence=.8)
            if '/revise/' in slot: row.update(decision='keep',adopted_feedback=[])
            text=json.dumps(row)
        elif '/critique/' in slot:
            text='Agreement: agree\nKey Reason: Correct.\nPossible Issue: None\nSuggested Revision: None'
        else: text='Score: 0.8\nRationale: Consistent.'
        completion=MethodCompletion(text,None,None,None,'stop',False,None,0.)
        saved[slot]=(request,completion)
        return completion
    result=execute(TASK,policy,call,code_contract=CONTRACT)
    assert result['prediction']=='    return x + 1\n' and len(saved)==30
    def replay(slot,request):
        old,completion=saved[slot]
        assert old==request
        return completion
    assert execute(TASK,policy,replay,code_contract=CONTRACT)==result
    assert execute(TASK,policy,None)['status']=='unsupported_method'
    assert result['trace'][-1]['code_records']

@pytest.mark.parametrize('ids',[[True],[1,1],[9],['1']])
def test_revision_rejects_invalid_feedback(ids):
    text=json.dumps(dict(answer='    return x\n',reasoning='r',confidence=.8,
        decision='revise',adopted_feedback=ids))
    with pytest.raises(ProtocolError): envelope(text,True,[1])


def test_changed_keep_is_diagnostic_not_substitution():
    adapter=CodeAdapter(TASK)
    before=adapter.solve(json.dumps(dict(answer='    return x\n',reasoning='r',confidence=.8)),TASK)
    previous=State(0,*before,1/6)
    after=adapter.revise(json.dumps(dict(answer='    return x + 1\n',reasoning='r',confidence=.8,
        decision='keep',adopted_feedback=[])),TASK,previous,[])
    assert after[0]!=previous.answer
    assert adapter.records[-1]['decision_mismatch']


def test_unweighted_agreement_ties_and_zero_mass():
    from src.methods.dysco.policy import agreement
    states=tuple(State(i,str(i),'r',0.,1/6) for i in range(6))
    assert agreement(states)==[0.]*6
    assert aggregate(states)['prediction'] is None


def test_syntax_failure_and_surrogate_are_terminal_protocol_errors():
    adapter=CodeAdapter(TASK)
    for answer in ('    return (','\ud800'):
        with pytest.raises(ProtocolError):
            adapter.solve(json.dumps(dict(answer=answer,reasoning='r',confidence=.8)),TASK)


def test_shared_extraction_realignment_is_explicit():
    adapter=CodeAdapter(TASK)
    text=json.dumps(dict(answer='```python\n        return x + 1\n```',reasoning='r',confidence=.8))
    result=adapter.solve(text,TASK)
    assert result[0]=='    return x + 1'
    assert adapter.records[-1]['decoded']!=result[0]

@pytest.fixture(scope='module')
def code_final_plan(tmp_path_factory):
    from src.methods.dysco import final
    root=tmp_path_factory.mktemp('dysco-code-final')/'plan'
    final.prepare(ROOT/'configs/dysco_final_fast.yaml',root,sample=True,humaneval=True)
    return root


def test_final_sample_contract_counts_and_scope(code_final_plan):
    from src.methods.dysco import final
    m,items,_=final.check(code_final_plan)
    assert len(items)==580 and m['supported_count']==580 and m['unsupported_keys']==[]
    assert m['maximum_calls']==45240 and m['minimum_complete_calls']==17400
    assert len([i for i in items if i['benchmark']=='humaneval'])==80
    assert m['scheduling']['reserved_tokens_per_minute']==200000


def test_final_code_simulation_and_cached_resume(code_final_plan,tmp_path,monkeypatch):
    from src.methods.dysco import final
    from src.methods.dysco.code import CodeFixture
    import src.humaneval_data as data
    import src.code_evaluator as evaluators
    def forbidden(*args,**kwargs):pytest.fail('Fixture/cached resume resolved private tests or constructed evaluator')
    monkeypatch.setattr(data,'evaluator_tasks',forbidden)
    monkeypatch.setattr(evaluators,'ContainerEvaluator',forbidden)
    m,items,_=final.check(code_final_plan)
    keys=[next(i['key'] for i in items if i['benchmark']==b) for b in ('gsm8k','humaneval')]
    root=tmp_path/'fixture'
    report=final.run(code_final_plan,root,fixture_factory=CodeFixture,fixture_keys=keys)
    assert report['simulated_dispatches']==60 and report['physical_api_calls']==0
    assert report['benchmarks']['humaneval']['scored']==1
    assert not report['final_test_acceptance']
    assert final.verify_resume(root,fixture=True)['no_new_generation']
    assert final.score(root)['simulated_dispatches']==60
