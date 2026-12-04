"""OpenAI GPT-4o-mini paired collection contract; offline fakes only, no network."""
import sys
import types

import pytest

from test_arithmetic import prepared, config as base_config, sources  # noqa: F401  (fixtures)
from experiments import run_paired
from experiments.prepare_paired import prepare, check
from src.experiment_plan import build_plan, write_plan
from src.llm_client import Completion
from src.openai_client import MODEL, OpenAILLM, OpenAIError, reasoning_descriptor
from src.paired_collection import capture, collect, score_pairs, export, inspect, load_export
from src.paired_execution import publish
from src.paired_plan import reasoning_descriptor as plan_descriptor


def openai_config():
    cfg = base_config()
    for key in [k for k in cfg if k.startswith('gemini_')]:
        cfg.pop(key)
    cfg.update(backend='openai', model=MODEL, temperature=1.0, max_output_tokens=1024, timeout=60,
               rounds=1, max_retries=0)
    return cfg


class FakeOpenAI:
    model, simulated = MODEL, False

    def __init__(self):
        self.calls, self.last_response = 0, None

    def snapshot_descriptor(self):
        return dict(reasoning=plan_descriptor(openai_config()), operational={'timeout': 60},
                    provenance={'fixture': True})

    def generate(self, prompt):
        self.calls += 1
        text = '#### 6' if 'Peer messages' in prompt else '#### 7'
        self.last_response = dict(usage=dict(input_tokens=5, output_tokens=3, total_tokens=8,
                                             cached_input_tokens=0))
        return Completion(text, 5, 3, 0.)


@pytest.fixture
def collection(prepared, tmp_path):
    cfg = openai_config()
    cfg.update(prepared_data=str(prepared))
    path = tmp_path / 'prefix-plan.json'
    write_plan(path, prepared, cfg, limit=1, topologies=('empty',))
    value = prepare(path, candidates=1, replicates=1)
    publish(tmp_path / 'design.json', value)
    assert check(tmp_path / 'design.json') == value
    return value


def test_descriptor_matches_live_client_and_hides_key():
    live = OpenAILLM(api_key='synthetic-secret', max_output_tokens=1024, temperature=1.0, timeout=60)
    descriptor = live.snapshot_descriptor()
    assert descriptor['reasoning'] == plan_descriptor(openai_config()) == reasoning_descriptor(MODEL, 1024, 1.0)
    assert 'synthetic-secret' not in repr(descriptor)
    live.close()


@pytest.mark.parametrize('change', [dict(model='gpt-4o-mini'), dict(temperature=None),
                                    dict(gemini_free_tier_confirmed=True)])
def test_openai_plan_rejects_unfrozen_settings(prepared, change):
    cfg = openai_config()
    cfg.update(prepared_data=str(prepared), **change)
    with pytest.raises(ValueError):
        build_plan(prepared, cfg, limit=1, topologies=('empty',))


def test_end_to_end_openai_pairs_export(collection, tmp_path):
    assert collection['backend_reasoning']['provider'] == 'openai'
    source, branches = tmp_path / 'source', tmp_path / 'branches'
    capture(source, collection, FakeOpenAI)
    collect(branches, source, collection, FakeOpenAI)
    pairs = score_pairs(branches)
    assert len(pairs) == 2
    report = inspect(branches)
    assert report['attempted_calls'] == 20 and report['unknown_usage_attempts'] == 0
    export(branches, tmp_path / 'export')
    rows, provenance = load_export(tmp_path / 'export', evidence_root=branches)
    assert len(rows) == 2 and provenance['evidence_verified']


def test_call_cap_blocks_before_the_request():
    live = OpenAILLM(api_key='synthetic-secret', max_calls=2)
    sent = []

    class Completions:
        def create(self, **kwargs):
            sent.append(kwargs)
            choice = types.SimpleNamespace(message=types.SimpleNamespace(content='#### 1', refusal=None),
                                           finish_reason='stop')
            usage = types.SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6,
                                          prompt_tokens_details=types.SimpleNamespace(cached_tokens=0))
            return types.SimpleNamespace(choices=[choice], usage=usage, model=MODEL, _request_id='r')

    live.client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()),
                                        close=lambda: None)
    live.generate('one')
    live.generate('two')
    with pytest.raises(OpenAIError) as caught:
        live.generate('three')
    assert caught.value.category == 'local_call_limit' and len(sent) == 2
    assert all(call['model'] == MODEL and call['temperature'] == 1.0 for call in sent)


def test_factory_uses_dotenv_key_without_exposing_it(monkeypatch):
    import dotenv
    monkeypatch.setattr(dotenv, 'dotenv_values', lambda *a, **k: {'OPENAI_API_KEY': 'synthetic-secret'})
    backend = run_paired.backend_factory(openai_config(), 7)()
    try:
        assert isinstance(backend, OpenAILLM) and backend.max_calls == 7
        assert 'synthetic-secret' not in repr(backend.snapshot_descriptor())
    finally:
        backend.close()


def test_cli_requires_spend_cap_for_openai(collection, tmp_path, monkeypatch, capsys):
    plan = tmp_path / 'design.json'
    monkeypatch.setattr(sys, 'argv', ['x', 'capture', '--plan', str(plan), '--output', str(tmp_path / 'out')])
    with pytest.raises(SystemExit) as caught:
        run_paired.main()
    assert caught.value.code == 2 and '--max-calls' in capsys.readouterr().err
