"""Restored OpenAI-only POC: SDK fixtures, frozen prompts, accounting and recovery."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import openai
import pytest

from experiments import single_agent_poc as cli
from src import single_agent_poc as poc
from src.agents import Agent
from src.openai_client import MODEL


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'unit-test-openai-key')
    monkeypatch.setenv('GEMINI_API_KEY', 'must-not-be-selected')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://wrong-endpoint.invalid')
    state = SimpleNamespace(calls=[], clients=[], closed=0, error=None, result=SimpleNamespace(
        model=MODEL, _request_id='synthetic-request',
        choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='#### 6', refusal=None))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15,
                              prompt_tokens_details=SimpleNamespace(cached_tokens=4))))
    def create(**kwargs):
        state.calls.append(kwargs)
        if state.error:
            raise state.error
        return deepcopy(state.result)
    def close():
        state.closed += 1
    def client(**kwargs):
        state.clients.append(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close)
    monkeypatch.setattr(openai, 'OpenAI', client)
    return state


@pytest.fixture
def study(tmp_path, monkeypatch):
    cfg = poc.configuration(poc.ROOT / 'configs/gpt4o_mini_single_agent_poc.yaml')
    cfg['minimum_request_interval_seconds'] = 0
    keys = ['gsm8k/first', 'gsm8k/second']
    items = [dict(key=k, benchmark='gsm8k', question='What is 3 + 3?', answer_format='numeric',
                  prompt_style='default', option_labels='ABCDE') for k in keys]
    prompts = {k: dict(key=k, prompt='What is 3 + 3?', prompt_sha256=poc.object_hash('What is 3 + 3?'),
                       input_token_bound=2048, maximum_cost_nano_usd=1536000) for k in keys}
    plan = dict(schema_version=1, plan_id='synthetic-openai-plan', config=cfg, smoke_keys=keys[:1])
    original = tmp_path / 'plan'
    original.mkdir()
    (original / 'fixture.txt').write_text('Synthetic frozen fixture')
    monkeypatch.setattr(poc, 'check_plan', lambda *args, **kwargs: (plan, items, dict.fromkeys(keys, '6'), prompts))
    return SimpleNamespace(plan=plan, path=original, root=tmp_path / 'run', keys=keys)


def receipt(study, tmp_path, *, stage='smoke'):
    approval = tmp_path / (stage + '_approval.json')
    poc.authorize(study.path, approval, funding_confirmed=True, stage=stage,
                  smoke_reviewed=stage == 'remaining')
    return approval


def test_openai_config_and_prices():
    cfg = poc.configuration(poc.ROOT / 'configs/gpt4o_mini_single_agent_poc.yaml')
    assert cfg['model'] == MODEL and cfg['budget_usd'] == '1.00' and cfg['temperature'] == 1
    assert poc._cost({'config': cfg}, dict(input_tokens=10, output_tokens=5,
                                          total_tokens=15, cached_input_tokens=4)) == 4200


@pytest.mark.parametrize('updates', [dict(provider='gemini'), dict(model='gemini-2.5-flash-lite'),
    dict(access_policy='paid_tier_1'), dict(thinking_budget=0), dict(thinking_level='minimal'),
    dict(code_prompt_style='fenced_body_v2'), dict(budget_carry_forward_usd='0.072860000'),
    dict(budget_usd='2.00'), dict(temperature=None)])
def test_gemini_adaptation_fields_and_settings_are_no_longer_accepted(updates):
    cfg = poc.configuration(poc.ROOT / 'configs/gpt4o_mini_single_agent_poc.yaml')
    with pytest.raises(ValueError):
        poc._configuration(cfg | updates)


def test_cli_defaults_to_original_openai_config(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli, 'prepare', lambda config, output: seen.append(config) or {})
    monkeypatch.setattr(sys, 'argv', ['poc', 'prepare', '--output', str(tmp_path/'plan')])
    cli.main()
    assert seen == [poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml']
    assert json.loads(capsys.readouterr().out) == {}


def test_no_funding_receipt_means_no_key_or_client(study, sdk, tmp_path):
    with pytest.raises(ValueError, match='No access authorization'):
        poc.run(study.path, study.root)
    assert not study.root.exists() and not sdk.clients
    with pytest.raises(ValueError, match='Confirm active OpenAI'):
        poc.authorize(study.path, tmp_path/'missing_approval.json')


def test_smoke_remaining_and_completed_keyless_resume(study, sdk, tmp_path, monkeypatch):
    approval = receipt(study, tmp_path)
    first = poc.run(study.path, study.root, authorization_file=approval)
    assert first['benchmarks']['gsm8k']['correct'] == 1
    assert first['known_api_cost_usd'] == '0.000004200'
    assert sdk.clients[0] == dict(api_key='unit-test-openai-key', base_url='https://api.openai.com/v1', max_retries=0, timeout=60)
    assert sdk.calls[0] == dict(model=MODEL, messages=[dict(role='user',content='What is 3 + 3?')],
                              n=1,temperature=1.0,max_completion_tokens=2048,stream=False,store=False)
    approval = receipt(study, tmp_path, stage='remaining')
    result = poc.run(study.path, study.root, stage='remaining', resume=True, authorization_file=approval)
    assert result['benchmarks']['gsm8k']['correct'] == 2
    assert result['known_api_cost_usd'] == '0.000008400'
    assert result['returned_model_version'] == MODEL
    monkeypatch.delenv('OPENAI_API_KEY')
    monkeypatch.setattr(poc, 'OpenAILLM', lambda **kwargs: pytest.fail('Completed resume initialized a provider'))
    assert poc.run(study.path, study.root, stage='remaining', resume=True)['physical_attempts'] == 2
    assert len(sdk.calls) == 2
    assert not (study.root/'writer.lock').exists()
    assert not any(e['event'] in {'provider_metadata','quota_paused'} for e in poc.read_rows(study.root/'generation.jsonl'))
    cli._save_report(tmp_path/'report', result)
    assert 'gpt-4o-mini' in (tmp_path/'report.md').read_text()


@pytest.mark.parametrize('refusal,finish', [(None,'length'), ('Synthetic refusal','stop')])
def test_returned_truncated_or_refused_answer_is_not_regenerated(study, sdk, tmp_path, refusal, finish):
    sdk.result.choices[0].finish_reason = finish
    sdk.result.choices[0].message.refusal = refusal
    approval = receipt(study, tmp_path)
    result = poc.run(study.path, study.root, authorization_file=approval)
    assert result['benchmarks']['gsm8k']['invalid'] == int(bool(refusal))
    assert result['benchmarks']['gsm8k']['truncated'] == int(finish == 'length')
    poc.run(study.path, study.root, resume=True)
    assert len(sdk.calls) == 1


def test_unknown_usage_preserves_raw_response_and_blocks_more_generation(study, sdk, tmp_path):
    sdk.result.usage = None
    approval = receipt(study, tmp_path)
    with pytest.raises(RuntimeError, match='Generation preserved'):
        poc.run(study.path, study.root, authorization_file=approval)
    state = poc.inspect_run(study.root)
    assert state['responses'][study.keys[0]]['completion']['text'] == '#### 6'
    assert state['unknown_usage_attempts'] == 1
    assert state['unresolved_reservation_nano_usd'] == 1536000
    assert len(sdk.calls) == 1


def test_paid_failure_is_durable_sanitized_and_never_falls_back(study, sdk, tmp_path):
    class Failure(Exception):
        status_code = 429
        body = {'error': {'code':'insufficient_quota'}}
    sdk.error = Failure('Synthetic body that must not be printed')
    approval = receipt(study, tmp_path)
    with pytest.raises(RuntimeError, match='Generation halted'):
        poc.run(study.path, study.root, authorization_file=approval)
    state = poc.inspect_run(study.root)
    assert state['states'][study.keys[0]] == 'failed'
    outcome = next(iter(state['attempts'].values()))['outcome']
    assert outcome['category'] == 'insufficient_credits' and outcome['http_status'] == 429
    assert state['unresolved_reservation_nano_usd'] == 1536000
    with pytest.raises(ValueError, match='restart-item'):
        poc.run(study.path, study.root, resume=True, authorization_file=approval)
    assert len(sdk.calls) == 1


def test_wrong_model_response_is_preserved_and_halts(study, sdk, tmp_path):
    sdk.result.model = 'gemini-3.1-flash-lite'
    approval = receipt(study, tmp_path)
    with pytest.raises(RuntimeError, match='Generation preserved'):
        poc.run(study.path, study.root, authorization_file=approval)
    assert poc.inspect_run(study.root)['bound_violations']
    assert len(sdk.calls) == 1


def test_expired_authorization_and_budget_stop_before_client(study, sdk, tmp_path):
    approval = receipt(study, tmp_path)
    value = poc.read_json(approval)
    value['checked_at'] = (datetime.now(timezone.utc)-timedelta(hours=2)).isoformat()
    approval.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='less than one hour'):
        poc.run(study.path, study.root, authorization_file=approval)
    assert not sdk.clients
    study.plan['config']['budget_usd'] = '0.0001'
    fresh = tmp_path/'fresh_approval.json'
    poc.authorize(study.path,fresh,funding_confirmed=True)
    with pytest.raises(ValueError, match='reservations exceed'):
        poc.run(study.path,study.root,authorization_file=fresh)
    assert not sdk.clients


def test_fresh_openai_plan_rebuilds_with_original_shared_prompts(tmp_path, monkeypatch):
    cfg = poc.ROOT/'configs/gpt4o_mini_single_agent_poc.yaml'
    if not (poc.ROOT/'data/prepared/humaneval_v1').exists():
        pytest.skip('Local prepared cohort unavailable')
    monkeypatch.setattr(poc, 'OpenAILLM', lambda **kwargs: pytest.fail('Offline preparation initialized a provider'))
    output = tmp_path/'frozen'
    summary = poc.prepare(cfg,output)
    assert summary['questions'] == 282 and summary['smoke_calls'] == 12
    plan,items,_,prompts = poc.check_plan(output)
    assert plan['schema_version'] == 1 and 'google-genai' not in plan['versions']
    assert 'code_prompt_style' not in plan and 'generation_contract' not in plan
    for item in items:
        expected = Agent(0,None,answer_format=item['answer_format'],prompt_style=item['prompt_style'],
                         option_labels=item['option_labels']).build_prompt(item['question'],())
        assert prompts[item['key']]['prompt'] == expected
    monkeypatch.setattr(poc, 'code_digest', lambda: 'source-changed')
    with pytest.raises(ValueError, match='Executable code changed'):
        poc.check_plan(output)
