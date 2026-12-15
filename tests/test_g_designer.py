"""Offline graph, prompt, provenance, execution and accounting checks."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.methods.g_designer import CONTROLLED
from src.methods.g_designer import checkpoint, study
from src.methods.g_designer.executor import execute
from src.methods.g_designer.journal import Journal, InvalidGeneration
from src.methods.g_designer.official_graph import build_model, role_edges, sample_graphs
from src.methods.g_designer.policy import Policy, ROLES
from src.methods.g_designer.prompts import Prompts, public_examples
from src.methods.g_designer.training import optimizer, step, validate_training, question_hash
from src.methods.g_designer.upstream import Source
from src.openai_client import MODEL, OpenAILLM

PRICE = dict(input_nano_usd_per_token=150, cached_input_nano_usd_per_token=75, output_nano_usd_per_token=600)


class Assets:
    """Synthetic prompt assets, not a replacement for the real upstream bundle."""
    def templates(self, benchmark):
        domain = {'svamp': 'gsm8k', 'multi_arith': 'gsm8k', 'aqua_rat': 'mmlu'}.get(benchmark, benchmark)
        roles = ROLES[domain]
        return dict(domain=domain, ROLE_DESCRIPTION={r: f'Fixture role: {r}' for r in roles},
                    ROLE_CONNECTION=list(zip(roles, roles[1:])), FEW_SHOT_DATA={r: '' for r in roles},
                    get_decision_role='Fixture decision', get_decision_constraint='Fixture final answer',
                    get_decision_few_shot='')

    def numeric_hint_parser(self):
        return lambda text: '6'


class Encoder:
    def encode(self, text):
        generator = torch.Generator().manual_seed(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
        return torch.randn(384, generator=generator)


class Backend:
    model = MODEL
    def __init__(self, *, usage=True, finish='stop', failure=False):
        self.calls, self.last_response = [], None
        self.usage, self.finish, self.failure = usage, finish, failure

    def generate_messages(self, messages):
        self.calls.append(deepcopy(messages))
        if self.failure:
            raise TimeoutError('Synthetic provider timeout')
        self.last_response = dict(returned_model=MODEL, finish_reason=self.finish, refusal=False,
                                  usage=dict(input_tokens=10, output_tokens=5, total_tokens=15, cached_input_tokens=4) if self.usage else None)
        return SimpleNamespace(text='#### 6')


def ledger(tmp_path, **kwargs):
    return Journal(tmp_path, 'fixture', budget=100000000, pricing=PRICE, minimum_interval=0, **kwargs)


def test_policy_names_and_benchmark_support():
    with pytest.raises(ValueError, match='Paper reproduction is blocked'):
        Policy(track='g_designer_paper')
    with pytest.raises(ValueError):
        Policy(agents=True)
    assert Policy().support()['aqua_rat'] == 'controlled-extension'
    assert Policy().support()['gsm8k'] == 'official-code'
    with pytest.raises(ValueError, match='unsupported'):
        Policy(extensions=False).roles('svamp')


def test_sampler_same_round_temporal_orientation_and_cycle_filter():
    p = Policy(agents=3, rounds=2)
    rounds, logp = sample_graphs(torch.zeros(9), p, draws=[0.0]*100)
    assert rounds[0]['spatial'] == [[0, 1], [0, 2], [1, 2]]
    assert rounds[0]['temporal'] == []
    assert rounds[1]['temporal'] == [[0, 1], [0, 2], [1, 2]]
    assert rounds[0]['order'] == [0, 1, 2]
    assert sum(d['reason'] == 'cycle' for d in rounds[0]['decisions']) == 3
    assert sum(d['reason'] == 'masked' for d in rounds[0]['decisions']) == 3
    assert logp.item() == pytest.approx(6*torch.log(torch.tensor(.5)).item())
    p = Policy(agents=2, rounds=2, optimized_temporal=True)
    rounds, _ = sample_graphs(torch.zeros(4), p, draws=[0.0]*100)
    assert [0, 0] in rounds[1]['temporal'] and [1, 0] in rounds[1]['temporal']


def test_log_likelihood_includes_absence_and_skips_masks():
    p = Policy(agents=2, rounds=1)
    rounds, logp = sample_graphs(torch.tensor([0., 1., -1., 0.]), p, draws=[.99, .99])
    assert rounds[0]['spatial'] == []
    assert logp.item() == pytest.approx(torch.nn.functional.logsigmoid(torch.tensor(-1.)).item()+
                                       torch.nn.functional.logsigmoid(torch.tensor(1.)).item())
    with pytest.raises(ValueError):
        sample_graphs(torch.tensor([float('nan')]*4), p)


def test_gcn_query_conditioning_and_degenerate_guard():
    torch.manual_seed(10)
    model = build_model().eval()
    profiles = torch.randn(3, 384)
    edges = role_edges(('a','b','c'), [('a','b'),('b','c')])
    a = model(profiles, torch.randn(384), edges)
    b = model(profiles, torch.randn(384), edges)
    assert a.shape == (9,) and not torch.equal(a, b)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    with pytest.raises(ValueError, match='degenerate'):
        model(profiles, torch.randn(384), edges)


def test_executor_routes_current_round_and_replays_without_requests(tmp_path):
    torch.manual_seed(10)
    model, backend = build_model().eval(), Backend()
    p = Policy(agents=2, rounds=2)
    item = dict(key='mmlu/fixture', question='A public question?', benchmark='mmlu')
    log = ledger(tmp_path)
    result = execute(item, p, Assets(), model, Encoder(), log, backend)
    assert len(backend.calls) == 6 and not result['invalid']
    assert result['aggregation'] == 'per_round_decision'
    assert len(result['trace']) == 4
    assert log.accounting()['evaluation']['known_cost_nano_usd'] == 6*4200
    again = execute(item, p, Assets(), model, Encoder(), ledger(tmp_path), backend)
    assert again == result and len(backend.calls) == 6
    model.train()
    with pytest.raises(ValueError, match='eval-mode'):
        execute(item, p, Assets(), model, Encoder(), log, backend)
    with pytest.raises(ValueError, match='public'):
        execute(item | {'reference':'A'}, p, Assets(), model, Encoder(), log, backend)


def test_prompt_reuse_and_public_tools_are_explicit():
    p = Policy(agents=4)
    prompt = Prompts(Assets(), 'humaneval', p)
    peers = {'0':dict(role='Programming Expert',output='```python\ndef f():\n    return 6\n```')}
    with pytest.raises(RuntimeError, match='tool is required'):
        prompt.messages('def f():\n    """>>> f()\n    6\n    """', 1, peers, {})
    messages, reused = prompt.messages('>>> f()\n6', 1, peers, {}, tools=lambda *a: dict(passed=True,feedback='ok'))
    assert messages is None and reused == peers['0']['output']
    assert public_examples('>>> f()\n6') == ['assert f() == 6']
    messages, _ = prompt.messages('def f():', 0, {}, {}, decision=True)
    assert 'body continuation' in messages[0]['content']
    aqua = Prompts(Assets(), 'aqua_rat', p).messages('A B C D E?', 0, {}, {}, decision=True)[0]
    assert 'A, B, C, D, E' in aqua[0]['content']


def test_unknown_usage_preserves_answer_and_reservation(tmp_path):
    backend = Backend(usage=False)
    log = ledger(tmp_path)
    with pytest.raises(RuntimeError, match='usage is unknown'):
        log.call('a', [{'role':'user','content':'question'}], backend)
    assert log.ends['a']['text'] == '#### 6'
    assert log.accounting()['evaluation']['unresolved_reservation_nano_usd'] > 0
    with pytest.raises(RuntimeError, match='blocks new'):
        log.call('b', [{'role':'user','content':'another'}], backend)
    assert len(backend.calls) == 1


def test_failure_and_pending_dispatch_never_retry(tmp_path):
    backend = Backend(failure=True)
    messages = [{'role':'system','content':'question'}]
    with pytest.raises(RuntimeError, match='attempt preserved'):
        ledger(tmp_path).call('a', messages, backend)
    with pytest.raises(RuntimeError, match='no automatic retry'):
        ledger(tmp_path).call('a', messages, backend)
    assert len(backend.calls) == 1


def test_completed_truncation_is_invalid_and_never_regenerated(tmp_path):
    backend = Backend(finish='length')
    for _ in range(2):
        with pytest.raises(InvalidGeneration):
            ledger(tmp_path).call('a', [{'role':'user','content':'question'}], backend)
    assert len(backend.calls) == 1


def test_budget_phase_accounting_and_journal_corruption(tmp_path):
    backend = Backend()
    log = ledger(tmp_path)
    for phase in ('preparation','training','evaluation'):
        log.call(phase, [{'role':'user','content':'q'}], backend, phase=phase)
    assert all(p['physical_api_calls'] == 1 for p in log.accounting().values())
    assert all(p['known_cost_nano_usd'] == 4200 for p in log.accounting().values())
    with pytest.raises(ValueError, match='changed'):
        log.call('evaluation', [{'role':'user','content':'changed'}], backend)
    rows = (tmp_path/'events.jsonl').read_text().splitlines()
    rows[0] = rows[0].replace('"reservation":', '"reservation": 0, "other":')
    (tmp_path/'events.jsonl').write_text('\n'.join(rows)+'\n')
    with pytest.raises(ValueError, match='Corrupt'):
        ledger(tmp_path)


def test_budget_and_attempt_bound_before_dispatch(tmp_path):
    backend = Backend()
    log = Journal(tmp_path/'low', 'fixture', budget=1, pricing=PRICE, minimum_interval=0)
    with pytest.raises(RuntimeError, match='Budget'):
        log.call('a', [{'role':'user','content':'q'}], backend)
    assert not backend.calls and not log.starts
    log = ledger(tmp_path/'bounded', max_calls=1)
    log.call('a', [{'role':'user','content':'q'}], backend)
    with pytest.raises(RuntimeError, match='API-call bound'):
        log.call('b', [{'role':'user','content':'q'}], backend)


def provenance():
    from src.methods.g_designer import UPSTREAM_COMMIT
    return dict(host_commit='a'*40, upstream_commit=UPSTREAM_COMMIT, policy=Policy().identity(),
                training_manifest_sha256='b'*64, training_keys=['train/1'], training_question_hashes=[question_hash('train')],
                steps=1, optimizer_parameters=['gcn'], embedding=dict(model='sentence-transformers/all-MiniLM-L6-v2',
                revision='c'*40, files={'config.json':'d'*64}), source_files={'file.py':'e'*64},
                training_ledger_sha256='f'*64, trained=True,
                environment=dict(python='fixture',torch='fixture',numpy='fixture',embedding_packages={},device='cpu'),
                training_configuration=dict(iterations=1,batch_size=1,learning_rate=.1,pricing=PRICE,model=MODEL,
                                            reward_evaluator_sha256='a'*64,tool_image='sha256:'+'b'*64,tool_source_sha256='c'*64))


def test_checkpoint_complete_state_reload_and_tamper(tmp_path):
    model = build_model()
    from src.arithmetic_data import object_hash
    p = provenance()
    training = tmp_path/'training'
    training.mkdir()
    row = dict(key='train/1', question='train', benchmark='mmlu', split='train', reference='A')
    (training/'rows.jsonl').write_text(json.dumps(row)+'\n')
    (training/'manifest.json').write_text(json.dumps(dict(rows_sha256=study.sha(training/'rows.jsonl'))))
    event = dict(phase='training', sequence=0, previous=None, event='artifact', key='training/update/0')
    event['sha256'] = object_hash(event)
    (training/'events.jsonl').write_text(json.dumps(event)+'\n')
    p['training_manifest_sha256'] = study.sha(training/'manifest.json')
    p['training_ledger_sha256'] = study.sha(training/'events.jsonl')
    manifest = checkpoint.save(tmp_path/'checkpoint', model, p, optimizer=optimizer(model),
                               training_plan=training, training_journal=training/'events.jsonl')
    restored, checked, state = checkpoint.load(tmp_path/'checkpoint')
    assert checked['checkpoint_id'] == manifest['checkpoint_id'] and not restored.training
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])
    assert state['optimizer'] is not None
    with (tmp_path/'checkpoint/state.pt').open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError, match='bytes'):
        checkpoint.load(tmp_path/'checkpoint')


def test_untrained_checkpoints_and_leakage_rejected(tmp_path):
    p = provenance() | dict(trained=False,steps=0)
    checkpoint.save(tmp_path/'checkpoint', build_model(), p)
    with pytest.raises(ValueError, match='trained checkpoint'):
        checkpoint.load(tmp_path/'checkpoint')
    train = [dict(key='train/1', question=' SOME question ', benchmark='mmlu',split='train',reference='A')]
    with pytest.raises(ValueError, match='leakage'):
        validate_training(train, [dict(key='val/1',question='some QUESTION')])
    keys, hashes = validate_training(train, [dict(key='val/2',question='another')])
    assert keys == ['train/1'] and len(hashes) == 1


def test_training_updates_only_gcn_and_evaluation_rejects_step():
    model = build_model()
    opt = optimizer(model)
    before = {k:v.clone() for k,v in model.mlp.state_dict().items()}
    p = model.gcn(torch.randn(2,768), torch.tensor([[0],[1]]))
    loss = step(model, opt, [p[0].sum()], [1])
    assert isinstance(loss,float)
    assert all(torch.equal(v, before[k]) for k,v in model.mlp.state_dict().items())
    model.eval()
    with pytest.raises(ValueError, match='training mode'):
        step(model,opt,[p[0].sum()],[1])


def test_structured_backend_preserves_roles_and_legacy_string(monkeypatch):
    import openai
    seen=[]
    def create(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(model=MODEL, choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content='A',refusal=None))],
                               usage=SimpleNamespace(prompt_tokens=3,completion_tokens=1,total_tokens=4))
    monkeypatch.setattr(openai,'OpenAI',lambda **kw:SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    backend=OpenAILLM(api_key='secret-test-key')
    messages=[dict(role='system',content='role'),dict(role='user',content='question')]
    backend.generate_messages(messages)
    backend.generate('legacy')
    assert seen[0]['messages']==messages and seen[1]['messages']==[dict(role='user',content='legacy')]
    with pytest.raises(ValueError):
        backend.generate_messages([dict(role='tool',content='bad')])
    with pytest.raises(RuntimeError,match='credential_in_prompt'):
        backend.generate_messages([dict(role='system',content='secret-test-key')])


def test_tool_replay_and_interrupted_tool_do_not_execute_twice(tmp_path):
    log = ledger(tmp_path)
    calls=[]
    payload=dict(kind='arithmetic',code='fixture',public_examples=[])
    assert log.memo('tool/1',payload,lambda:calls.append(1) or {'answer':6},operation='tool') == {'answer':6}
    assert ledger(tmp_path).memo('tool/1',payload,lambda:pytest.fail('Reexecuted committed tool'),operation='tool') == {'answer':6}
    assert len(calls) == 1 and log.accounting()['evaluation']['tool_operations'] == 1
    with pytest.raises(RuntimeError,match='synthetic'):
        log.memo('tool/2',payload,lambda:(_ for _ in ()).throw(RuntimeError('synthetic')),operation='tool')
    with pytest.raises(RuntimeError,match='Unresolved public tool'):
        ledger(tmp_path).memo('tool/2',payload,lambda:pytest.fail('Reexecuted uncertain tool'),operation='tool')
    resumed=ledger(tmp_path)
    resumed.allow_tool_retry('tool/2')
    assert resumed.memo('tool/2',payload,lambda:{'answer':6},operation='tool') == {'answer':6}
    assert resumed.accounting()['evaluation']['tool_operations'] == 3
    with pytest.raises(ValueError):
        resumed.allow_tool_retry('tool/1')
    with pytest.raises(ValueError):
        resumed.allow_tool_retry('not-a-public-tool')


def test_upstream_working_tree_changes_are_rejected(tmp_path, monkeypatch):
    from src.methods.g_designer import UPSTREAM_COMMIT
    original=b'fixture committed bytes\n'
    path=tmp_path/'asset.py'
    path.write_bytes(original)
    monkeypatch.setattr(Source,'git',lambda self,*a:UPSTREAM_COMMIT.encode() if a[0]=='rev-parse' else original)
    source=Source(tmp_path)
    assert source.read('asset.py')==original.decode()
    path.write_text('edited after checkout')
    with pytest.raises(ValueError,match='Changed or missing'):
        source.read('asset.py')


def test_public_worker_constructs_valid_child_program_without_host_execution():
    import ast
    import io
    import secrets
    tree=ast.parse(Path('containers/g_designer_tools/worker.py').read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    requests=[]
    def bounded(command,payload,*args,**kwargs):
        # Compile/inspect only. No generated candidate is ever run on the host.
        program=ast.parse(payload.decode())
        compile(program,'<tool-protocol-test>','exec')
        marker=program.body[1].value.value
        assert ast.literal_eval(program.body[0].value)['code'] == 'MARKER JOB fixture'
        requests.append(payload)
        return dict(stdout=marker+json.dumps(dict(answer=6)),failure=None,returncode=0)
    scope=dict(json=json,secrets=secrets,sys=SimpleNamespace(executable='/fixture/python',
               stdin=SimpleNamespace(buffer=io.BytesIO(json.dumps(dict(kind='arithmetic',code='MARKER JOB fixture',examples=[])).encode()))),
               run_bounded=bounded)
    exec(compile(ast.Module(body=[main],type_ignores=[]),'<trusted-worker>','exec'),scope)
    scope['main']()
    assert len(requests)==1


def test_offline_smoke_across_six_benchmarks_and_rescoring(tmp_path, monkeypatch):
    from src.methods.g_designer.policy import BENCHMARKS
    from src import code_evaluator, humaneval_data
    policy = Policy(agents=2, rounds=2)
    model = build_model().eval()
    items, refs = [], {}
    plan = dict(plan_id='fixture', budget_nano_usd=100000000, nominal_calls=72,
                generation=dict(pricing=PRICE,max_output_tokens=2048,minimum_request_interval_seconds=0,model=MODEL),
                support=policy.support(),method=CONTROLLED,adaptations=['fixture'],paper_reproduction_blockers=[],
                evaluator={},evaluator_source_sha256='fixture',humaneval_prepared='fixture')
    log = study.ledger(tmp_path,plan)
    all_messages=[]
    for name in BENCHMARKS:
        for number in range(2):
            code = name == 'humaneval'
            option = name in {'mmlu','aqua_rat'}
            row=dict(key=f'{name}/{number}',benchmark=name,
                     question='def f():\n    """Public fixture."""\n' if code else f'Public {name} fixture {number}?',
                     answer_format='code' if code else 'option' if option else 'numeric',
                     option_labels='ABCD' if name=='mmlu' else 'ABCDE')
            items.append(row)
            refs[row['key']]=f'fixture-task-{number}' if code else 'A' if option else '6'
            class FixtureBackend(Backend):
                def generate_messages(self,messages):
                    result=super().generate_messages(messages)
                    result.text='    return 6\n' if code else 'A' if option else '#### 6'
                    all_messages.extend(messages)
                    return result
            public={k:row[k] for k in ('key','question','benchmark')}
            result=execute(public,policy,Assets(),model,Encoder(),log,FixtureBackend())
            log.memo(row['key']+'/result',public,lambda:result)
    monkeypatch.setattr(study,'check',lambda *a,**kw:(plan,items,refs))
    monkeypatch.setattr(code_evaluator,'evaluator_source_hash',lambda:'fixture')
    tasks={f'fixture-task-{i}':dict(prompt='fixture',secret_test='HIDDEN-TEST-SENTINEL') for i in range(2)}
    monkeypatch.setattr(humaneval_data,'evaluator_tasks',lambda *a:tasks)
    evaluated=[]
    class Evaluator:
        def __init__(self,*a): pass
        def evaluate(self,task,continuation):
            evaluated.append((task,continuation))
            return dict(passed=True,status='passed')
    monkeypatch.setattr(code_evaluator,'ContainerEvaluator',Evaluator)
    result=study.score(tmp_path)
    assert all(b['correct']==2 and b['scored']==2 for b in result['benchmarks'].values())
    assert result['phases']['evaluation']['physical_api_calls']==72
    assert result['phases']['training']['physical_api_calls']==0
    assert len(evaluated)==2 and not any('HIDDEN-TEST-SENTINEL' in m['content'] for m in all_messages)
    study.score(tmp_path)
    assert len(evaluated)==2  # Scoring replay does not regenerate or reexecute accepted scores.


def test_training_receipt_rejects_evaluation_budget_and_expiry():
    from datetime import datetime, timedelta, timezone
    from src.methods.g_designer.launch import validate_receipt
    plan = dict(plan_id='train-plan', maximum_calls=52, budget_nano_usd=1000000000)
    receipt = dict(plan_id='train-plan', phase='training', maximum_calls=52, budget_nano_usd=1000000000,
                   funding_confirmed=True, model_access_confirmed=True, rates_confirmed=True,
                   expires=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())
    assert validate_receipt(plan, receipt).tzinfo is not None
    for change in (dict(phase='evaluation'), dict(plan_id='eval-plan'), dict(maximum_calls=53),
                   dict(budget_nano_usd=2000000000), dict(model_access_confirmed=False),
                   dict(rates_confirmed=False), dict(funding_confirmed=False),
                   dict(expires='2000-01-01T00:00:00+00:00'), dict(expires='2100-01-01T00:00:00')):
        with pytest.raises(ValueError):
            validate_receipt(plan, receipt | change)


def test_training_launch_rejects_before_provider_or_output(tmp_path, monkeypatch):
    from src.methods.g_designer import launch
    plan = dict(plan_id='train-plan', maximum_calls=52, budget_nano_usd=1000000000)
    monkeypatch.setattr(launch, 'check', lambda path: (plan, [], []))
    monkeypatch.setattr('src.openai_client.OpenAILLM', lambda **kw: pytest.fail('provider constructed'))
    output = tmp_path/'run'
    with pytest.raises(ValueError, match='Training-only authorization'):
        launch.run(tmp_path/'plan', output)
    receipt = tmp_path/'evaluation_approval.json'
    receipt.write_text(json.dumps(dict(plan_id='train-plan', phase='evaluation')))
    with pytest.raises(ValueError, match='training-only authorization'):
        launch.run(tmp_path/'plan', output, authorization_file=receipt)
    assert not output.exists()


def test_training_phase_budget_and_calls_are_enforced_before_dispatch(tmp_path):
    backend = Backend()
    messages = [dict(role='user', content='public')]
    low = Journal(tmp_path/'low', 'train', budget=1, pricing=PRICE, minimum_interval=0, max_calls=1)
    with pytest.raises(RuntimeError, match='Budget'):
        low.call('one', messages, backend, phase='training')
    assert not backend.calls
    log = Journal(tmp_path/'calls', 'train', budget=100000000, pricing=PRICE, minimum_interval=0, max_calls=1)
    log.call('one', messages, backend, phase='training')
    with pytest.raises(RuntimeError, match='API-call bound'):
        log.call('two', messages, backend, phase='training')
    assert len(backend.calls) == 1
    assert log.accounting()['evaluation']['physical_api_calls'] == 0


def test_training_interruption_replays_identical_updates_without_generation(tmp_path, monkeypatch):
    from src.methods.g_designer import training
    rows = [dict(key='gsm8k/train/1', question='A unique training query?', benchmark='gsm8k', split='train', reference='6')]
    manifest = dict(training_plan_id='fixture-training', seed=42)
    monkeypatch.setattr(training, 'check', lambda path: (manifest, rows))
    policy = Policy(agents=2, rounds=1)
    torch.manual_seed(4)
    initial = deepcopy(build_model().state_dict())
    def model():
        value = build_model()
        value.load_state_dict(initial)
        return value
    kwargs = dict(iterations=2, batch_size=1)
    reference, reference_backend = model(), Backend()
    full = training.fit('fixture', [], policy, Assets(), reference, Encoder(), ledger(tmp_path/'full'),
                        reference_backend, lambda row, outcome: 1, **kwargs)
    interrupted, backend = model(), Backend()
    log = ledger(tmp_path/'interrupted')
    memo = log.memo
    def interrupt(key, *args, **kw):
        result = memo(key, *args, **kw)
        if key == 'training/update/0':
            raise RuntimeError('simulated interruption after accepted update')
        return result
    log.memo = interrupt
    with pytest.raises(RuntimeError, match='simulated interruption'):
        training.fit('fixture', [], policy, Assets(), interrupted, Encoder(), log, backend,
                     lambda row, outcome: 1, **kwargs)
    accepted_calls = len(backend.calls)
    restored = model()
    resumed = training.fit('fixture', [], policy, Assets(), restored, Encoder(), ledger(tmp_path/'interrupted'),
                           backend, lambda row, outcome: 1, **kwargs)
    assert accepted_calls > 0 and len(backend.calls) == len(reference_backend.calls)
    assert resumed['updates'] == full['updates']
    for name, value in restored.state_dict().items():
        assert torch.equal(value, reference.state_dict()[name])
    assert resumed['optimizer'].state_dict()['param_groups'] == full['optimizer'].state_dict()['param_groups']
    for key, value in resumed['optimizer'].state_dict()['state'].items():
        for field, tensor in value.items():
            assert torch.equal(tensor, full['optimizer'].state_dict()['state'][key][field])


def test_training_reward_boundary_scores_choice_numeric_and_invalid(tmp_path):
    from src.methods.g_designer.launch import reward_evaluator
    log = ledger(tmp_path)
    reward = reward_evaluator({}, [], log)
    for benchmark, answer in [('mmlu', 'A'), ('aqua_rat', 'E'), ('gsm8k', '6')]:
        row = dict(key=benchmark+'/train', benchmark=benchmark, question='Public?', reference=answer, split='train')
        outcome = dict(key=benchmark+'/rollout', invalid=False, text='#### '+answer)
        assert reward(row, outcome) == 1
        assert reward(row, outcome) == 1
        assert reward(row, dict(key=benchmark+'/invalid', invalid=True, text='')) == 0
    assert not log.starts


def test_production_artifact_binds_tool_encoder_and_exclusions(monkeypatch):
    from src.methods.g_designer.tools import source_hash
    p = provenance()
    p['policy'] = Policy().identity()
    p['training_configuration']['tool_source_sha256'] = source_hash()
    artifact = dict(provenance=p)
    study.validate_artifact(artifact, Policy(), p['source_files'], [])
    with pytest.raises(ValueError, match='Tool deployment'):
        study.validate_artifact(artifact, Policy(), p['source_files'], [], tool_image='sha256:'+'e'*64)
    with pytest.raises(ValueError, match='overlaps'):
        study.validate_artifact(artifact, Policy(), p['source_files'], [dict(key='held', question='train')])
    monkeypatch.setattr('src.methods.g_designer.embeddings.inventory', lambda path: {'different': 'bytes'})
    with pytest.raises(ValueError, match='encoder'):
        study.validate_artifact(artifact, Policy(), p['source_files'], [], embedding_path='snapshot')


def test_completed_training_resume_never_constructs_provider(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from src.methods.g_designer import launch
    plan = dict(plan_id='training', maximum_calls=1, budget_nano_usd=100000000, generation=dict(
        pricing=PRICE, max_output_tokens=2048, minimum_request_interval_seconds=0))
    source_plan = tmp_path/'source'
    source_plan.mkdir()
    (source_plan/'manifest.json').write_text(json.dumps(plan))
    root = tmp_path/'run'
    root.mkdir()
    import shutil
    shutil.copytree(source_plan, root/'plan')
    (root/'checkpoint.pending').mkdir()
    journal = Journal(root, 'training', budget=100000000, pricing=PRICE, minimum_interval=0)
    journal.memo('training/update/0', {}, lambda: {}, phase='training')
    monkeypatch.setattr(launch, 'check', lambda path: (plan, [], []))
    monkeypatch.setattr(launch.checkpoint, 'inspect', lambda path: dict(checkpoint_id='exported',
        provenance=dict(training_ledger_sha256=study.sha(journal.path))))
    monkeypatch.setattr('src.openai_client.OpenAILLM', lambda **kw: pytest.fail('provider constructed'))
    receipt = tmp_path/'training_approval.json'
    receipt.write_text(json.dumps(dict(plan_id='training', phase='training', maximum_calls=1,
        budget_nano_usd=100000000, funding_confirmed=True, model_access_confirmed=True,
        rates_confirmed=True, expires=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())))
    result = launch.run(source_plan, root, authorization_file=receipt, resume=True)
    assert result['completed'] and (root/'checkpoint').exists()
    assert result['accounting']['training']['physical_api_calls'] == 0
    assert launch.run(source_plan, root, authorization_file=receipt, resume=True) == result


def test_training_launcher_constructs_backend_fits_exports_and_resumes(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from src.methods.g_designer import launch, training
    policy = Policy(agents=2, rounds=1)
    rows = [dict(key='gsm8k/train', benchmark='gsm8k', question='Public training?', split='train', reference='6')]
    selection = dict(training_plan_id='selection', seed=42)
    plan = dict(plan_id='launch', maximum_calls=3, budget_nano_usd=100000000, policy=policy.identity(),
        generation=dict(model=MODEL, max_output_tokens=2048, temperature=1, timeout=60,
                        minimum_request_interval_seconds=0, pricing=PRICE),
        upstream_path='fixture', embedding_path='fixture', embedding=dict(revision='a'*40, files={}),
        tool_context='fixture', tool_image='fixture', iterations=1, batch_size=1, learning_rate=.1,
        environment={}, reward_evaluator_sha256='a'*64, tool_source_sha256='b'*64)
    path = tmp_path/'launch'
    path.mkdir()
    (path/'selection').mkdir()
    (path/'manifest.json').write_text(json.dumps(plan))
    torch.manual_seed(42)
    initial = build_model()
    torch.save(dict(model=initial.state_dict(), rng=torch.get_rng_state()), path/'initial.pt')
    monkeypatch.setattr(launch, 'check', lambda path: (plan, rows, []))
    monkeypatch.setattr(training, 'check', lambda path: (selection, rows))
    monkeypatch.setattr(launch, 'Source', lambda path: Assets())
    monkeypatch.setattr(launch, 'Encoder', lambda *args: Encoder())
    monkeypatch.setattr(launch, 'PublicTools', lambda *args: None)
    backends = []
    class Provider(Backend):
        def __init__(self, **kwargs):
            super().__init__()
            self.closed = False
            assert kwargs['model'] == MODEL and kwargs['timeout'] == 60
            backends.append(self)
        def close(self):
            self.closed = True
    monkeypatch.setattr('src.openai_client.OpenAILLM', Provider)
    def export(destination, model, fitted, *args, **kwargs):
        assert fitted['updates'][0]['rewards'] == [1]
        assert any(not torch.equal(model.state_dict()[k], v) for k,v in initial.state_dict().items())
        destination.mkdir()
    monkeypatch.setattr(training, 'export', export)
    root = tmp_path/'run'
    monkeypatch.setattr(launch.checkpoint, 'inspect', lambda path: dict(checkpoint_id='fixture-trained',
        provenance=dict(training_ledger_sha256=study.sha(root/'events.jsonl'))))
    receipt = tmp_path/'training_approval.json'
    receipt.write_text(json.dumps(dict(plan_id='launch', phase='training', maximum_calls=3,
        budget_nano_usd=100000000, funding_confirmed=True, model_access_confirmed=True,
        rates_confirmed=True, expires=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())))
    result = launch.run(path, root, authorization_file=receipt)
    assert result['completed'] and backends[0].closed
    assert result['accounting']['training']['physical_api_calls'] == 3
    assert result['accounting']['evaluation']['physical_api_calls'] == 0
    assert launch.run(path, root, authorization_file=receipt, resume=True) == result
    assert len(backends) == 1


def test_benchmark_checkpoint_routes_require_complete_domain_matched_artifacts(tmp_path, monkeypatch):
    policy = Policy()
    bindings = {b: dict(path=str(tmp_path/b), checkpoint_id=b+'-trained') for b in study.BENCHMARKS}
    for benchmark in study.BENCHMARKS:
        (tmp_path/benchmark).mkdir()
        (tmp_path/benchmark/'training_rows.jsonl').write_text(json.dumps(dict(benchmark=benchmark))+'\n')
    plan = dict(schema=2, checkpoints=bindings, support=policy.support(), policy=policy.identity(),
                source_files={}, embedding_path=None, tool_image=None)
    monkeypatch.setattr(checkpoint, 'inspect', lambda path: dict(checkpoint_id=Path(path).name+'-trained'))
    monkeypatch.setattr(study, 'validate_artifact', lambda *a: None)
    assert study.validate_bindings(plan, []) == bindings
    with pytest.raises(ValueError, match='exactly one'):
        study.checkpoint_bindings(plan | dict(checkpoints={b:v for b,v in bindings.items() if b != 'mmlu'}))
    swapped = deepcopy(bindings)
    swapped['mmlu'], swapped['gsm8k'] = swapped['gsm8k'], swapped['mmlu']
    with pytest.raises(ValueError, match='training domain'):
        study.validate_bindings(plan | dict(checkpoints=swapped), [])
    changed = deepcopy(bindings)
    changed['mmlu']['checkpoint_id'] = 'other'
    with pytest.raises(ValueError, match='identity differs'):
        study.validate_bindings(plan | dict(checkpoints=changed), [])


def test_evaluation_routes_models_and_completed_smoke_resume_is_call_free(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from src.paired_execution import publish
    from src.methods.g_designer import tools, embeddings
    policy = Policy(agents=1, rounds=1)
    items = [dict(key=b+'/smoke', question='Public '+b, benchmark=b) for b in study.BENCHMARKS]
    bindings = {b: dict(path=b, checkpoint_id=b) for b in study.BENCHMARKS}
    plan = dict(schema=2, plan_id='routed-smoke', policy=policy.identity(), support=policy.support(),
                checkpoints=bindings, blockers=[], smoke_keys=[i['key'] for i in items], nominal_calls=12,
                budget_nano_usd=100000000, generation=dict(model=MODEL, max_output_tokens=2048,
                    temperature=1, timeout=60, minimum_request_interval_seconds=0, pricing=PRICE),
                embedding_path='fixture', upstream_path='fixture', tool_context='fixture',tool_image='fixture', evaluator={})
    source = tmp_path/'source'
    source.mkdir()
    publish(source/'manifest.json', plan)
    receipt = tmp_path/'evaluation_approval.json'
    publish(receipt, dict(plan_id=plan['plan_id'], stage='smoke', phase='evaluation', funding_confirmed=True,
        maximum_calls=12, expires=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()))
    monkeypatch.setattr(study, 'check', lambda *a, **kw: (plan, items, {}))
    monkeypatch.setattr(study, 'validate_bindings', lambda *a: bindings)
    monkeypatch.setattr(study, 'Source', lambda path: Assets())
    monkeypatch.setattr(embeddings, 'Encoder', lambda *a: Encoder())
    monkeypatch.setattr(study, 'Encoder', lambda *a: Encoder())
    monkeypatch.setattr(tools, 'PublicTools', lambda *a: None)
    monkeypatch.setattr('src.code_evaluator.preflight', lambda *a: {})
    monkeypatch.setattr(checkpoint, 'load', lambda path: (path, dict(provenance=dict(embedding=dict(revision='a'*40,files={}))),dict(temporal_logits=None)))
    providers, routes = [], []
    class Provider(Backend):
        def __init__(self, **kw):
            super().__init__()
            self.closed=False
            providers.append(self)
        def close(self): self.closed=True
    monkeypatch.setattr('src.openai_client.OpenAILLM', Provider)
    def execute_route(item, policy, source, model, encoder, journal, backend, **kw):
        assert model == item['benchmark']
        routes.append(model)
        text=journal.call(item['key']+'/decision', [dict(role='user',content=item['question'])],backend)
        return dict(key=item['key'], text=text, invalid=False)
    monkeypatch.setattr(study, 'execute', execute_route)
    monkeypatch.setattr(study, 'report', lambda root: dict(calls=len(study.ledger(root,plan).starts)))
    root=tmp_path/'run'
    assert study.run(source,root,authorization_file=receipt)['calls']==6
    assert len(routes)==6 and providers[0].closed
    assert study.run(source,root,authorization_file=receipt,resume=True)['calls']==6
    assert len(providers)==1 and len(routes)==6
