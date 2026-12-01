"""Prepared MMLU uses the same paired pipeline and its native ABCD evaluator."""
from test_mmlu import sources, prepared, config
from src.experiment_plan import write_plan
from experiments.prepare_paired import prepare
from src.paired_collection import capture, collect, score_pairs, inspect, export, load_export
from src.llm_client import Completion


def test_option_collection(prepared, tmp_path):
    c = config()
    c.update(rounds=1, prepared_data=str(prepared), split='validation', gemini_thinking_level=None, gemini_thinking_budget=0)
    plan = tmp_path / 'prefix.json'
    write_plan(plan, prepared, c, limit=1, topologies=('empty',))
    collection = prepare(plan, candidates=1, replicates=1)
    class Backend:
        model, simulated = 'fixture-model', False
        def snapshot_descriptor(self):
            return dict(reasoning=collection['backend_reasoning'], operational={}, provenance={'fixture': True})
        def generate(self, prompt):
            assert 'Final answer:' in prompt or '####' in prompt
            assert 'SECRET' not in prompt
            return Completion('Final answer: A' if c.get('prompt_style') == 'concise_option_v2' else '#### A', 10, 2, 0.)
    source, branches = tmp_path / 'source', tmp_path / 'branches'
    capture(source, collection, Backend)
    collect(branches, source, collection, Backend)
    assert len(score_pairs(branches)) == 2
    assert inspect(branches)['invalid_answers'] == 0
    export(branches, tmp_path / 'bundle')
    assert len(load_export(tmp_path / 'bundle', evidence_root=branches)[0]) == 2
