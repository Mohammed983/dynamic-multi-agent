"""MLP HumanEval / python_ast_v1 compatibility infrastructure."""
from pathlib import Path

import pytest
import torch
import yaml

from src.code_support import ANSWER_FEATURE_SEMANTICS, CODE_FEATURE_SEMANTICS
from src.controllers.mlp import EdgeMLP, MLPController
from src.features import FEATURE_NAMES, FeatureExtractor
from src.llm_client import Completion
from src.mlp_controllers import MLPControllerSet, call_slots, load_controller, required_semantics
from src.runner import run_question
from src.training import EdgeTrainingExample, train_controller


PROMPT = 'def increment(x):\n    """Return x plus one."""\n'
BODY = '    return x + 1\n'


class Backend:
    model, simulated = 'fixture-model', False

    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return Completion(BODY, 10, 5, 0.01)

    def close(self):
        pass


def _save_controller(tmp_path: Path, semantics: str, name: str) -> Path:
    examples = [
        EdgeTrainingExample(f'{semantics}-train-{i}', 'train', (0, 1), tuple(float(i % 2) for _ in FEATURE_NAMES),
                            1.0 if i % 2 else 0.0, (), 0, 'exp', 'snap', f'wo-{i}', f'w-{i}',
                            feature_semantics=semantics)
        for i in range(4)
    ] + [
        EdgeTrainingExample(f'{semantics}-val-{i}', 'validation', (0, 1), tuple(float(i % 2) for _ in FEATURE_NAMES),
                            1.0 if i % 2 else 0.0, (), 0, 'exp', 'snap', f'vwo-{i}', f'vw-{i}',
                            feature_semantics=semantics)
        for i in range(2)
    ]
    controller, _ = train_controller(examples, hidden_dims=(4,), epochs=3, seed=0)
    path = tmp_path / name
    controller.save(path)
    return path


def test_required_semantics_and_load_guards(tmp_path):
    answer = _save_controller(tmp_path, ANSWER_FEATURE_SEMANTICS, 'answer.pt')
    code = _save_controller(tmp_path, CODE_FEATURE_SEMANTICS, 'code.pt')
    assert required_semantics('numeric') == ANSWER_FEATURE_SEMANTICS
    assert required_semantics('code') == CODE_FEATURE_SEMANTICS
    loaded_answer = load_controller(answer, require_semantics=ANSWER_FEATURE_SEMANTICS)
    loaded_code = load_controller(code, require_semantics=CODE_FEATURE_SEMANTICS)
    assert loaded_answer.provenance['feature_semantics'] == ANSWER_FEATURE_SEMANTICS
    assert loaded_code.provenance['feature_semantics'] == CODE_FEATURE_SEMANTICS
    with pytest.raises(ValueError, match='required'):
        load_controller(answer, require_semantics=CODE_FEATURE_SEMANTICS)
    with pytest.raises(ValueError, match='required'):
        load_controller(code, require_semantics=ANSWER_FEATURE_SEMANTICS)


def test_controller_set_routes_and_slots(tmp_path):
    answer = _save_controller(tmp_path, ANSWER_FEATURE_SEMANTICS, 'answer.pt')
    code = _save_controller(tmp_path, CODE_FEATURE_SEMANTICS, 'code.pt')
    answer_only = MLPControllerSet.from_paths(answer)
    assert not answer_only.supports_code
    numeric = dict(key='gsm8k/x', benchmark='gsm8k', answer_format='numeric')
    humaneval = dict(key='humaneval/HumanEval/0', benchmark='humaneval', answer_format='code')
    assert answer_only.for_item(numeric) is answer_only.answer
    assert answer_only.for_item(humaneval) is None
    assert call_slots(humaneval, agents=4, rounds=2, controller_set=answer_only) == ()
    assert len(call_slots(numeric, agents=4, rounds=2, controller_set=answer_only)) == 8

    dual = MLPControllerSet.from_paths(answer, code_path=code)
    assert dual.supports_code
    assert dual.for_item(humaneval) is dual.code
    slots = call_slots(humaneval, agents=4, rounds=2, controller_set=dual)
    assert len(slots) == 9 and slots[-1].endswith('/synthesis')
    assert dual.descriptor()['humaneval'] == 'supported'


def test_code_mlp_runs_humaneval_question(tmp_path):
    code = _save_controller(tmp_path, CODE_FEATURE_SEMANTICS, 'code.pt')
    controller = load_controller(code, require_semantics=CODE_FEATURE_SEMANTICS, threshold=0.0, top_k=1)
    backend = Backend()
    row = run_question(PROMPT, backend, count=4, rounds=2, topology='dynamic',
                       controller=controller, answer_format='code')
    assert row['feature_semantics'] == CODE_FEATURE_SEMANTICS
    assert row['prediction'] == BODY
    assert len(backend.prompts) == 9  # 8 agent calls + synthesis
    assert len(row['trace'][1]['edges']) == 1


def test_prepare_paired_humaneval_semantics(prepared_humaneval, tmp_path):
    from experiments.prepare_paired import prepare, feature_semantics_for
    from src.experiment_plan import write_plan

    cfg = yaml.safe_load((Path('configs/humaneval.yaml')).read_text())
    for key in list(cfg):
        if key.startswith('gemini_'):
            del cfg[key]
    cfg.update(model='gpt-4o-mini-2024-07-18', backend='openai', temperature=1.0,
               rounds=1, max_retries=0, prepared_data=str(prepared_humaneval), split='train')
    prefix = tmp_path / 'prefix.json'
    write_plan(prefix, prepared_humaneval, cfg, limit=1, topologies=('empty',))
    binding = prepare(prefix, candidates=1, replicates=1)
    assert binding['feature_semantics'] == CODE_FEATURE_SEMANTICS
    assert feature_semantics_for(binding['prefix_plan']) == CODE_FEATURE_SEMANTICS
    # 1 question prefix + 2 contexts × 2 sides, each with agents+synthesis.
    assert binding['generation_requests'] == (1 + 2 * 2) * 5


@pytest.fixture
def prepared_humaneval(tmp_path):
    import gzip
    from src.arithmetic_data import digest
    from src.humaneval_data import prepare_data

    cache = tmp_path / 'cache'
    cache.mkdir()
    tasks = [{'task_id': f'HumanEval/{i}', 'prompt': PROMPT.replace('increment', f'increment_{i}'),
              'entry_point': f'increment_{i}', 'canonical_solution': BODY,
              'test': 'def check(candidate):\n    assert candidate(8) == 9\n'} for i in range(6)]
    path = cache / 'HumanEval.jsonl.gz'
    path.write_bytes(gzip.compress(('\n'.join(__import__('json').dumps(t) for t in tasks) + '\n').encode()))
    lock = {'schema_version': 1, 'repository': 'openai/human-eval', 'path': 'data/HumanEval.jsonl.gz',
            'revision': 'a' * 40, 'sha256': digest(path), 'count': 6, 'partition_seed': 42,
            'split_counts': {'train': 3, 'validation': 1, 'test': 2}}
    lock_path = tmp_path / 'source.yaml'
    lock_path.write_text(yaml.safe_dump(lock))
    output = tmp_path / 'prepared'
    prepare_data(output, cache, lock_path)
    return output


def test_mlp_final_answer_only_slots_keep_humaneval_unsupported():
    from src import mlp_final as mlp
    settings = mlp.configuration()
    assert settings['humaneval'] == 'unsupported'
    controllers = mlp.controller_set(settings)
    assert not controllers.supports_code
    item = dict(key='humaneval/HumanEval/0', benchmark='humaneval', answer_format='code')
    assert mlp.slots(item, settings, controllers) == ()


def test_dual_lock_file_parses_with_locked_code_checkpoint():
    from src import mlp_final as mlp
    settings = mlp.configuration(mlp.DUAL_LOCK)
    assert settings['profile'] == 'mlp_heldout_poster_dual_v1'
    assert settings['humaneval'] == 'supported_with_code_checkpoint'
    assert settings['code_mlp_checkpoint'] == (
        'results/paired_humaneval/checkpoints/mlp_humaneval_python_ast_v1.pt')
    assert settings['code_weights_sha256'] == (
        '2b4adc8ad22e9381f0d29630ceeffafe97beb716f14e3cc75bab88be31d574fb')
    assert mlp.controller_set(settings).supports_code
    assert settings['top_k'] == 1


def test_dual_k2_lock_keeps_same_checkpoints_with_top_k_2():
    from src import mlp_final as mlp
    settings = mlp.configuration(mlp.DUAL_K2_LOCK)
    assert settings['profile'] == 'mlp_heldout_poster_dual_k2_v1'
    assert settings['top_k'] == 2
    assert settings['mlp_threshold'] == 0.0
    assert settings['weights_sha256'] == (
        '642a4024c82a7aa2841ba324524ad5c6d881720001ed0a8e92bf51f688f8c2d2')
    assert settings['code_weights_sha256'] == (
        '2b4adc8ad22e9381f0d29630ceeffafe97beb716f14e3cc75bab88be31d574fb')
    assert mlp.controller_set(settings).supports_code
    assert mlp.controller_set(settings).answer.top_k == 2
