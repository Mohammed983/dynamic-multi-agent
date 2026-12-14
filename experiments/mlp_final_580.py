#!/usr/bin/env python3
"""MLP evaluation on the 580-question final test split (k=1 and k=2, 3 communication rounds)
with full token cost, dollar cost, latency, MLP inference overhead, and communication tracking.

Uses configs/final_test_sample_580.yaml (100 each of GSM8K, AQUA-RAT, Multi-Arith,
SVAMP, MMLU + 80 HumanEval). HumanEval is unsupported for the answer_agreement_v1
checkpoint and is explicitly recorded as unsupported.

Per supported question:
  - Round 1: independent (no graph), captured once as a shared snapshot (4 calls)
  - Rounds 2-4 (3 reasoning rounds with communication): continued from that
    snapshot under mlp_top1 (top_k=1, threshold=0.0) and mlp_top2 (top_k=2,
    threshold=0.0), 12 calls each.

Usage:
  PYTHONPATH=. .venv/bin/python experiments/mlp_final_580.py prepare
  PYTHONPATH=. .venv/bin/python experiments/mlp_final_580.py run --workers 12 --spend-cap 15
  PYTHONPATH=. .venv/bin/python experiments/mlp_final_580.py analyze
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import arithmetic_data, final_test_sample, mmlu_data, single_agent_poc as poc  # noqa: E402
from src.controllers.mlp import MLPController  # noqa: E402
from src.evaluation import exact_match, option_exact_match  # noqa: E402
from src.mlp_controllers import MLPControllerSet  # noqa: E402
from src.paired_execution import read_json, read_rows  # noqa: E402

DEFAULT_OUT = REPO / 'results' / 'mlp_final_580_v2'
CKPT = REPO / 'results/openai_paired/checkpoints/mlp_openai_gated_v2.pt'
WEIGHTS = '642a4024c82a7aa2841ba324524ad5c6d881720001ed0a8e92bf51f688f8c2d2'
# Optional python_ast_v1 checkpoint. When set (via --code-checkpoint), HumanEval is supported.
CODE_CKPT = None
CODE_WEIGHTS = None
PRICE_IN = 0.15e-6          # $0.15 / 1M uncached input tokens (gpt-4o-mini)
PRICE_CACHED_IN = 0.075e-6  # $0.075 / 1M cached input tokens (gpt-4o-mini)
PRICE_OUT = 0.60e-6         # $0.60 / 1M output tokens (gpt-4o-mini)
MODEL = 'gpt-4o-mini-2024-07-18'
ADDITIONAL_ROUNDS = 3  # 3 reasoning rounds after the initial no-graph round (4 total)


def _cost_usd(input_tokens: int, cached_input_tokens: int, output_tokens: int) -> float:
    uncached = max(0, input_tokens - cached_input_tokens)
    return uncached * PRICE_IN + cached_input_tokens * PRICE_CACHED_IN + output_tokens * PRICE_OUT


class TrackingBackend:
    """Proxy around OpenAILLM that records per-call token usage (incl. cached) and latency."""

    simulated = False

    def __init__(self, inner):
        self._inner = inner
        self.model = inner.model
        self._calls: list[dict] = []

    def snapshot_descriptor(self):
        return self._inner.snapshot_descriptor()

    @property
    def generation_calls_issued(self):
        return self._inner.generation_calls_issued

    def close(self):
        if hasattr(self._inner, 'close'):
            self._inner.close()

    def _record(self, completion):
        last = getattr(self._inner, 'last_response', None) or {}
        usage = last.get('usage') or {}
        inp = usage.get('input_tokens', completion.input_tokens or 0)
        cached = usage.get('cached_input_tokens', 0)
        out = usage.get('output_tokens', completion.output_tokens or 0)
        lat = float(last.get('latency', completion.latency or 0.0))
        self._calls.append(dict(
            input_tokens=int(inp),
            cached_input_tokens=int(cached),
            uncached_input_tokens=max(0, int(inp) - int(cached)),
            output_tokens=int(out),
            total_tokens=int(inp) + int(out),
            latency=lat,
        ))

    def generate(self, prompt):
        comp = self._inner.generate(prompt)
        self._record(comp)
        return comp

    def generate_messages(self, messages, *, json_object=False):
        comp = self._inner.generate_messages(messages, json_object=json_object)
        self._record(comp)
        return comp

    def pop_phase(self) -> dict:
        calls = self._calls
        self._calls = []
        inp = sum(c['input_tokens'] for c in calls)
        cached = sum(c['cached_input_tokens'] for c in calls)
        uncached = sum(c['uncached_input_tokens'] for c in calls)
        out = sum(c['output_tokens'] for c in calls)
        llm_lat = sum(c['latency'] for c in calls)
        return dict(
            calls=len(calls),
            input_tokens=inp,
            cached_input_tokens=cached,
            uncached_input_tokens=uncached,
            output_tokens=out,
            total_tokens=inp + out,
            cost_usd=_cost_usd(inp, cached, out),
            llm_latency_s=llm_lat,
        )


class TimedMLPController:
    """Stateless-compatible wrapper around MLPController that times select() calls."""

    snapshot_stateless = True

    def __init__(self, inner: MLPController):
        self._inner = inner
        self.provenance = inner.provenance
        self.select_latencies_s: list[float] = []

    def snapshot_descriptor(self):
        return self._inner.snapshot_descriptor()

    def reset(self):
        self.select_latencies_s.clear()

    def select(self, features, count: int):
        t0 = perf_counter()
        graph = self._inner.select(features, count)
        self.select_latencies_s.append(perf_counter() - t0)
        return graph


def _trace_comm_metrics(trace_rounds: list[dict]) -> dict:
    active_edges_total = sum(int(rec.get('active_edges', len(rec.get('edges', [])))) for rec in trace_rounds)
    messages_routed = 0
    message_chars = 0
    parallel_llm_s = 0.0
    for rec in trace_rounds:
        resps = rec.get('responses', [])
        if resps:
            parallel_llm_s += max(float(r.get('latency', 0.0)) for r in resps)
        for msgs in (rec.get('messages') or {}).values():
            messages_routed += len(msgs)
            message_chars += sum(len(m.get('text', '')) for m in msgs)
    return dict(
        active_edges_total=active_edges_total,
        messages_routed=messages_routed,
        message_chars=message_chars,
        parallel_llm_s=parallel_llm_s,
    )


def _combine_standalone(r1: dict, cont: dict) -> dict:
    inp = r1['input_tokens'] + cont['input_tokens']
    cached = r1['cached_input_tokens'] + cont['cached_input_tokens']
    uncached = r1['uncached_input_tokens'] + cont['uncached_input_tokens']
    out = r1['output_tokens'] + cont['output_tokens']
    return dict(
        calls=r1['calls'] + cont['calls'],
        input_tokens=inp,
        cached_input_tokens=cached,
        uncached_input_tokens=uncached,
        output_tokens=out,
        total_tokens=inp + out,
        cost_usd=r1['cost_usd'] + cont['cost_usd'],
        wall_s=r1['wall_s'] + cont['wall_s'],
        llm_latency_s=r1['llm_latency_s'] + cont['llm_latency_s'],
        parallel_llm_s=r1['parallel_llm_s'] + cont['parallel_llm_s'],
        non_llm_overhead_ms=r1['non_llm_overhead_ms'] + cont['non_llm_overhead_ms'],
        mlp_select_ms=cont['mlp_select_ms'],
        active_edges_total=cont['active_edges_total'],
        messages_routed=cont['messages_routed'],
        message_chars=cont['message_chars'],
    )


def assemble_580():
    """Assemble the locked 580 final-test items and references from prepared sources."""
    cohort_cfg = yaml.safe_load((REPO / 'configs/final_test_cohort.yaml').read_text(encoding='utf-8'))
    native = poc.configuration(REPO / cohort_cfg['native_config'])
    gsm, _ = poc.native_source(native, 'gsm8k', fetch=False)
    aqua, _ = poc.native_source(native, 'aqua_rat', fetch=False)
    arithmetic_data.check_preparation(REPO / cohort_cfg['arithmetic_prepared'])
    arith_root = REPO / cohort_cfg['arithmetic_prepared']
    mlock = yaml.safe_load((REPO / cohort_cfg['mmlu_lock']).read_text(encoding='utf-8'))
    mroot = REPO / mlock['prepared_data']
    if (poc.digest(mroot / 'mmlu_test_questions.jsonl') != mlock['public_source_sha256']
            or poc.digest(mroot / 'mmlu_test_references.jsonl') != mlock['reference_source_sha256']):
        raise ValueError('MMLU preparation content differs from the exact-153 lock.')
    mmlu_items = mmlu_data.prepared_items(mroot, 'mmlu', 'test', 153, 888, checked=True)
    if [i.item_id for i in mmlu_items] != mlock['question_ids']:
        raise ValueError('Exact ordered MMLU test-153 membership differs.')
    hlock = yaml.safe_load((REPO / cohort_cfg['humaneval_lock']).read_text(encoding='utf-8'))
    hroot = REPO / cohort_cfg['humaneval_prepared']
    if read_json(hroot / 'manifest.json')['source'] != hlock:
        raise ValueError('HumanEval preparation must use active v2 lock.')
    he_q = {r['item_id']: r for r in read_rows(hroot / 'humaneval_test_questions.jsonl')}

    by_key, refs = {}, {}

    def add(benchmark, item_id, question, reference, answer_format, option_labels, provenance):
        key = f'{benchmark}/{item_id}'
        by_key[key] = dict(key=key, benchmark=benchmark, item_id=item_id, question=question,
                           split='test', provenance=provenance, answer_format=answer_format,
                           option_labels=option_labels)
        refs[key] = reference

    for index, row in enumerate(gsm['test']):
        item_id = f"gsm8k:{native['gsm8k_revision']}:test:{index}"
        add('gsm8k', item_id, row['question'], row['answer'], 'numeric', 'ABCDE',
            dict(revision=native['gsm8k_revision'], source_split='test', source_row=index))
    for index, row in enumerate(aqua['test']):
        item_id = f"aqua_rat:{native['aqua_revision']}:test:{index}"
        add('aqua_rat', item_id, poc.AQUARAT.format_question(row['question'], row['options']),
            row['correct'].strip().upper(), 'option', 'ABCDE',
            dict(revision=native['aqua_revision'], source_split='test', source_row=index))
    for name in ('multi_arith', 'svamp'):
        rows = read_rows(arith_root / f'{name}_test_questions.jsonl')
        ref_map = {r['item_id']: r['reference'] for r in read_rows(arith_root / f'{name}_test_references.jsonl')}
        for row in rows:
            add(name, row['item_id'], row['question'], ref_map[row['item_id']], 'numeric', 'ABCDE',
                row['provenance'])
    for item in mmlu_items:
        add('mmlu', item.item_id, item.question, item.reference, 'option', 'ABCD', item.provenance)
    for task_id in hlock['split_membership']['test']:
        row = he_q[task_id]
        add('humaneval', task_id, row['question'], task_id, 'code', 'ABCDE', row['provenance'])

    locked = list(final_test_sample.membership())
    missing = [k for k in locked if k not in by_key]
    if missing:
        raise ValueError(f'Missing locked 580 keys: {missing[:3]}')
    public = [by_key[k] for k in locked]
    references = [dict(key=k, reference=refs[k]) for k in locked]
    return public, references


def _controllers(top_k: int) -> MLPControllerSet:
    return MLPControllerSet.from_paths(
        CKPT, code_path=CODE_CKPT, threshold=0.0, top_k=top_k,
        answer_weights_sha256=WEIGHTS, code_weights_sha256=CODE_WEIGHTS)


def _humaneval_evaluator_settings() -> dict:
    """Load the pinned HumanEval Docker evaluator; refuse empty/default image ids."""
    for path in (REPO / 'results/paired_humaneval/runtime.yaml',
                 REPO / 'configs/paired_collection_humaneval.yaml',
                 REPO / 'configs/humaneval.yaml'):
        if not path.is_file():
            continue
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        if isinstance(cfg, dict) and isinstance(cfg.get('evaluator'), dict):
            return dict(cfg['evaluator'])
    raise SystemExit('No HumanEval evaluator config found for code scoring.')


def prepare(out_dir: Path, *, code_checkpoint: Path | None = None, code_weights: str | None = None):
    global CODE_CKPT, CODE_WEIGHTS
    CODE_CKPT, CODE_WEIGHTS = code_checkpoint, code_weights
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'plan' / 'manifest.json').exists():
        raise SystemExit(f'Plan already exists at {out_dir / "plan"}')
    public, refs = assemble_580()
    controllers = _controllers(1)
    plan = out_dir / 'plan'
    plan.mkdir(parents=True, exist_ok=False)
    (plan / 'cohort').mkdir()
    for name, rows in (('questions.jsonl', public), ('references.jsonl', refs)):
        with (plan / 'cohort' / name).open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    if controllers.supports_code:
        supported = [r['key'] for r in public]
        unsupported = []
        humaneval_status = 'supported'
    else:
        supported = [r['key'] for r in public if r['benchmark'] != 'humaneval']
        unsupported = [r['key'] for r in public if r['benchmark'] == 'humaneval']
        humaneval_status = 'unsupported'
    code_rel = None if CODE_CKPT is None else str(Path(CODE_CKPT).resolve().relative_to(REPO)
                                                  if Path(CODE_CKPT).resolve().is_relative_to(REPO)
                                                  else Path(CODE_CKPT))
    manifest = dict(
        schema_version=3, study='mlp_final_580_r4_k1_k2_metrics_v3',
        sample_lock='configs/final_test_sample_580.yaml',
        keys_sha256=final_test_sample.KEYS_SHA256,
        selected_count=580, supported_count=len(supported), unsupported_count=len(unsupported),
        supported_keys=supported, unsupported_keys=unsupported,
        model=MODEL, agents=4, initial_rounds=1, communication_rounds=ADDITIONAL_ROUNDS,
        total_rounds=1 + ADDITIONAL_ROUNDS,
        mlp_threshold=0.0, top_k_values=[1, 2],
        mlp_checkpoint=str(CKPT.relative_to(REPO)), weights_sha256=WEIGHTS,
        code_mlp_checkpoint=code_rel, code_weights_sha256=CODE_WEIGHTS,
        controllers=controllers.descriptor(),
        pricing=dict(input_usd_per_1m=0.15, cached_input_usd_per_1m=0.075, output_usd_per_1m=0.60),
        tracked_metrics=[
            'tokens_input_cached_uncached_output', 'usd_cost', 'wall_latency_s',
            'llm_inference_latency_s', 'parallel_round_llm_latency_s',
            'non_llm_overhead_ms', 'mlp_select_ms', 'active_edges', 'messages_routed', 'message_chars',
        ],
        humaneval=humaneval_status, scores_used_for_tuning=False, provider_calls_made=0)
    manifest['plan_id'] = poc.object_hash(manifest)
    poc.write_json(plan / 'manifest.json', manifest)
    print(json.dumps(dict(out_dir=str(out_dir), plan_id=manifest['plan_id'], total=580,
                          supported=len(supported), unsupported=len(unsupported),
                          humaneval=humaneval_status,
                          total_rounds=1 + ADDITIONAL_ROUNDS, top_k=[1, 2],
                          provider_calls_made=0), indent=2))


def _score(item, prediction, reference, *, evaluator=None):
    if item['answer_format'] == 'numeric':
        return bool(exact_match(prediction, reference))
    if item['answer_format'] == 'option':
        return bool(option_exact_match(prediction, reference, option_labels=item['option_labels']))
    if item['answer_format'] == 'code':
        from src.baselines_final import _score_code
        prepared = REPO / 'data/prepared/humaneval_v2'
        return bool(_score_code(item, prediction, prepared, evaluator))
    raise ValueError(f"Unsupported answer format: {item['answer_format']}")


def _worker_init(out_dir_str: str):
    global _ITEMS, _REFS, _SET1, _SET2, _CODE_EVALUATOR, CODE_CKPT, CODE_WEIGHTS
    from dotenv import load_dotenv
    load_dotenv(REPO / '.env')
    out_dir = Path(out_dir_str)
    public = poc.read_rows(out_dir / 'plan/cohort/questions.jsonl')
    _ITEMS = {r['key']: r for r in public}
    _REFS = {r['key']: r['reference'] for r in poc.read_rows(out_dir / 'plan/cohort/references.jsonl')}
    manifest = poc.read_json(out_dir / 'plan/manifest.json')
    CODE_CKPT = manifest.get('code_mlp_checkpoint')
    CODE_WEIGHTS = manifest.get('code_weights_sha256')
    if CODE_CKPT:
        CODE_CKPT = REPO / CODE_CKPT if not Path(CODE_CKPT).is_absolute() else Path(CODE_CKPT)
    set1 = _controllers(1)
    set2 = _controllers(2)
    _SET1 = dict(answer=TimedMLPController(set1.answer),
                 code=None if set1.code is None else TimedMLPController(set1.code))
    _SET2 = dict(answer=TimedMLPController(set2.answer),
                 code=None if set2.code is None else TimedMLPController(set2.code))
    _CODE_EVALUATOR = None
    if set1.supports_code:
        from src.code_evaluator import ContainerEvaluator
        _CODE_EVALUATOR = ContainerEvaluator(_humaneval_evaluator_settings())


def _select(controllers: dict, item):
    if item['answer_format'] == 'code':
        if controllers['code'] is None:
            return None
        return controllers['code']
    return controllers['answer']


def _shard(key: str):
    from src.openai_client import OpenAILLM
    from src.runner import continue_question, run_question
    item = _ITEMS[key]
    started = perf_counter()
    result = dict(key=key, benchmark=item['benchmark'], status='started', spend=0.0)
    ctl1 = _select(_SET1, item)
    ctl2 = _select(_SET2, item)
    if ctl1 is None or ctl2 is None:
        result.update(status='unsupported', reason='mlp_answer_agreement_humaneval')
        result['seconds'] = round(perf_counter() - started, 3)
        return result
    box = {}
    backend = None
    try:
        key_env = os.environ.get('OPENAI_API_KEY', '')
        # Numeric/option: 4 + 12 + 12 = 28. Code adds synthesis: 5 + 13 + 13 = 31.
        max_calls = 40 if item['answer_format'] == 'code' else 32
        raw_backend = OpenAILLM(api_key=key_env, model=MODEL, max_output_tokens=2048,
                                temperature=1.0, timeout=60, max_calls=max_calls)
        backend = TrackingBackend(raw_backend)
        descriptor = backend.snapshot_descriptor()

        def on_round(snap):
            box['snap'] = snap

        # --- Round 1: independent empty-graph round ---
        t_r1 = perf_counter()
        r1_res = run_question(item['question'], backend, 4, 1, 'empty', (),
                              answer_format=item['answer_format'], option_labels=item['option_labels'],
                              on_round_complete=on_round, backend_settings=descriptor)
        r1_wall_s = perf_counter() - t_r1
        r1_phase = backend.pop_phase()
        r1_comm = _trace_comm_metrics(r1_res['trace'])
        r1_usage = dict(
            **r1_phase,
            wall_s=r1_wall_s,
            parallel_llm_s=r1_comm['parallel_llm_s'],
            non_llm_overhead_ms=max(0.0, (r1_wall_s - r1_phase['llm_latency_s']) * 1000.0),
        )
        snap = box['snap']

        # --- Rounds 2-4 under k=1 ---
        ctl1.reset()
        t_k1 = perf_counter()
        m1 = continue_question(snap, backend, ADDITIONAL_ROUNDS, topology='dynamic', controller=ctl1)
        k1_wall_s = perf_counter() - t_k1
        k1_phase = backend.pop_phase()
        k1_comm = _trace_comm_metrics(m1['trace'][1:])
        k1_select_ms = [round(s * 1000.0, 4) for s in ctl1.select_latencies_s]
        k1_cont_usage = dict(
            **k1_phase,
            wall_s=k1_wall_s,
            parallel_llm_s=k1_comm['parallel_llm_s'],
            non_llm_overhead_ms=max(0.0, (k1_wall_s - k1_phase['llm_latency_s']) * 1000.0),
            mlp_select_ms=sum(k1_select_ms),
            mlp_select_round_ms=k1_select_ms,
            active_edges_total=k1_comm['active_edges_total'],
            messages_routed=k1_comm['messages_routed'],
            message_chars=k1_comm['message_chars'],
        )

        # --- Rounds 2-4 under k=2 ---
        ctl2.reset()
        t_k2 = perf_counter()
        m2 = continue_question(snap, backend, ADDITIONAL_ROUNDS, topology='dynamic', controller=ctl2)
        k2_wall_s = perf_counter() - t_k2
        k2_phase = backend.pop_phase()
        k2_comm = _trace_comm_metrics(m2['trace'][1:])
        k2_select_ms = [round(s * 1000.0, 4) for s in ctl2.select_latencies_s]
        k2_cont_usage = dict(
            **k2_phase,
            wall_s=k2_wall_s,
            parallel_llm_s=k2_comm['parallel_llm_s'],
            non_llm_overhead_ms=max(0.0, (k2_wall_s - k2_phase['llm_latency_s']) * 1000.0),
            mlp_select_ms=sum(k2_select_ms),
            mlp_select_round_ms=k2_select_ms,
            active_edges_total=k2_comm['active_edges_total'],
            messages_routed=k2_comm['messages_routed'],
            message_chars=k2_comm['message_chars'],
        )

        ref = _REFS[key]
        k1_total = _combine_standalone(r1_usage, k1_cont_usage)
        k2_total = _combine_standalone(r1_usage, k2_cont_usage)
        spend = r1_usage['cost_usd'] + k1_cont_usage['cost_usd'] + k2_cont_usage['cost_usd']

        edges1 = [r['edges'] for r in m1['trace'][1:]]
        edges2 = [r['edges'] for r in m2['trace'][1:]]
        result.update(
            status='compared',
            k1_prediction=m1['prediction'],
            k1_correct=_score(item, m1['prediction'], ref, evaluator=_CODE_EVALUATOR),
            k2_prediction=m2['prediction'],
            k2_correct=_score(item, m2['prediction'], ref, evaluator=_CODE_EVALUATOR),
            k1_edges=edges1, k2_edges=edges2,
            feature_semantics=ctl1.provenance.get('feature_semantics'),
            r1_usage=r1_usage,
            k1_cont_usage=k1_cont_usage,
            k2_cont_usage=k2_cont_usage,
            k1_total=k1_total,
            k2_total=k2_total,
            spend=spend)
    except Exception as exc:
        result['status'] = 'error'
        result['detail'] = ''.join(traceback.format_exception_only(type(exc), exc))[-400:]
    finally:
        if backend is not None and hasattr(backend, 'close'):
            backend.close()
        result['seconds'] = round(perf_counter() - started, 3)
    return result


def run(out_dir: Path, workers: int, spend_cap: float, limit: int | None, *,
        benchmark: str | None = None):
    manifest = poc.read_json(out_dir / 'plan/manifest.json')
    if manifest.get('weights_sha256') != WEIGHTS:
        raise SystemExit('Plan checkpoint hash mismatch.')
    if manifest.get('code_weights_sha256') and CODE_WEIGHTS is None:
        # Worker init reads code hashes from the plan; surface a clear lock check here too.
        pass
    if manifest.get('code_mlp_checkpoint') and manifest.get('code_weights_sha256'):
        from src.controllers.mlp import MLPController as _MLP
        code_path = REPO / manifest['code_mlp_checkpoint']
        digest = _MLP.load(code_path).snapshot_descriptor()['weights_sha256']
        if digest != manifest['code_weights_sha256']:
            raise SystemExit('Plan code checkpoint hash mismatch.')
    keys = list(manifest['supported_keys'])
    if benchmark is not None:
        prefix = benchmark + '/'
        keys = [k for k in keys if k.startswith(prefix)]
        if not keys:
            raise SystemExit(f'No supported keys for benchmark={benchmark!r}.')
    if limit is not None:
        keys = keys[:limit]
    done = set()
    results_path = out_dir / 'results.jsonl'
    if results_path.exists():
        for line in results_path.open():
            row = json.loads(line)
            if row.get('status') in {'compared', 'unsupported'}:
                done.add(row['key'])
    queue = [k for k in keys if k not in done]
    spent = 0.0
    if results_path.exists():
        spent = sum(json.loads(l).get('spend', 0.0) or 0.0 for l in results_path.open())
    scope = benchmark or 'all_supported'
    print(f'scope={scope} selected {len(keys)}, done {len(done)}, queued {len(queue)}, '
          f'spent=${spent:.3f}, cap=${spend_cap:.2f}', flush=True)
    stats = Counter()
    pending = {}
    nxt = 0
    ctx = mp.get_context('spawn')
    with ctx.Pool(workers, initializer=_worker_init, initargs=(str(out_dir),)) as pool:
        def dispatch():
            nonlocal nxt
            while len(pending) < workers and nxt < len(queue) and spent + len(pending) * 0.025 < spend_cap:
                key = queue[nxt]
                nxt += 1
                pending[pool.apply_async(_shard, (key,))] = key

        dispatch()
        while pending:
            time.sleep(0.5)
            for handle in [h for h in pending if h.ready()]:
                pending.pop(handle)
                result = handle.get()
                spent += float(result.get('spend', 0.0) or 0.0)
                stats[result['status']] += 1
                with results_path.open('a', encoding='utf-8') as handle_out:
                    handle_out.write(json.dumps(result, ensure_ascii=False) + '\n')
                print(f"{time.strftime('%H:%M:%S')} {result['key']} {result['status']} "
                      f"spend=${spent:.3f} {result.get('detail', '')}", flush=True)
            if spent >= spend_cap:
                print('SPEND CAP reached', flush=True)
                break
            dispatch()
    print('FINISHED', dict(stats), f'spent=${spent:.3f} dispatched={nxt}', flush=True)


def _dist_stats(vals: list[float]) -> dict:
    arr = np.array(vals, dtype=float)
    return dict(
        total=float(arr.sum()),
        mean=float(arr.mean()),
        median=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
        min=float(arr.min()),
        max=float(arr.max()),
    )


def _summarize_policy_metrics(rows: list[dict], field: str, correct_field: str) -> dict:
    blocks = [r[field] for r in rows]
    correct = sum(1 for r in rows if r[correct_field])
    total_cost = sum(b['cost_usd'] for b in blocks)
    return dict(
        n=len(rows),
        correct=correct,
        accuracy=correct / len(rows),
        calls_total=int(sum(b['calls'] for b in blocks)),
        calls_per_question=float(np.mean([b['calls'] for b in blocks])),
        input_tokens=_dist_stats([b['input_tokens'] for b in blocks]),
        cached_input_tokens=_dist_stats([b['cached_input_tokens'] for b in blocks]),
        uncached_input_tokens=_dist_stats([b['uncached_input_tokens'] for b in blocks]),
        output_tokens=_dist_stats([b['output_tokens'] for b in blocks]),
        total_tokens=_dist_stats([b['total_tokens'] for b in blocks]),
        cost_usd=_dist_stats([b['cost_usd'] for b in blocks]),
        cost_per_correct_usd=(total_cost / correct) if correct else None,
        wall_latency_s=_dist_stats([b['wall_s'] for b in blocks]),
        llm_latency_s=_dist_stats([b['llm_latency_s'] for b in blocks]),
        parallel_llm_latency_s=_dist_stats([b['parallel_llm_s'] for b in blocks]),
        non_llm_overhead_ms=_dist_stats([b['non_llm_overhead_ms'] for b in blocks]),
        mlp_select_ms=_dist_stats([b['mlp_select_ms'] for b in blocks]),
        active_edges_total=_dist_stats([b['active_edges_total'] for b in blocks]),
        messages_routed=_dist_stats([b['messages_routed'] for b in blocks]),
        message_chars=_dist_stats([b['message_chars'] for b in blocks]),
    )


def analyze(out_dir: Path):
    manifest = poc.read_json(out_dir / 'plan/manifest.json')
    results_path = out_dir / 'results.jsonl'
    rows = [json.loads(l) for l in results_path.open()] if results_path.exists() else []
    by_key = {}
    errors = []
    for r in rows:
        if r.get('status') == 'compared':
            by_key[r['key']] = r
        elif r.get('status') == 'error':
            errors.append(r)
    compared = list(by_key.values())
    spend = sum(r.get('spend', 0.0) or 0.0 for r in rows)
    print(f'compared {len(compared)}/{manifest["supported_count"]} supported | '
          f'unsupported {manifest["unsupported_count"]} | humaneval={manifest.get("humaneval")} | '
          f'error_events {len(errors)} | actual_shared_spend ${spend:.4f}')
    if not compared:
        return

    k1 = np.array([1.0 if r['k1_correct'] else 0.0 for r in compared])
    k2 = np.array([1.0 if r['k2_correct'] else 0.0 for r in compared])
    diff = k2 - k1
    rng = np.random.default_rng(0)

    def boot(vals, n=4000):
        b = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)]
        return float(vals.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    a1, lo1, hi1 = boot(k1)
    a2, lo2, hi2 = boot(k2)
    ad, lod, hid = boot(diff)

    k1_metrics = _summarize_policy_metrics(compared, 'k1_total', 'k1_correct')
    k2_metrics = _summarize_policy_metrics(compared, 'k2_total', 'k2_correct')
    r1_summary = dict(
        calls_total=int(sum(r['r1_usage']['calls'] for r in compared)),
        input_tokens=_dist_stats([r['r1_usage']['input_tokens'] for r in compared]),
        cached_input_tokens=_dist_stats([r['r1_usage']['cached_input_tokens'] for r in compared]),
        output_tokens=_dist_stats([r['r1_usage']['output_tokens'] for r in compared]),
        total_tokens=_dist_stats([r['r1_usage']['total_tokens'] for r in compared]),
        cost_usd=_dist_stats([r['r1_usage']['cost_usd'] for r in compared]),
        wall_latency_s=_dist_stats([r['r1_usage']['wall_s'] for r in compared]),
        llm_latency_s=_dist_stats([r['r1_usage']['llm_latency_s'] for r in compared]),
        parallel_llm_latency_s=_dist_stats([r['r1_usage']['parallel_llm_s'] for r in compared]),
    )

    ctl = MLPController.load(CKPT, threshold=0.0, top_k=1)
    param_count = sum(p.numel() for p in ctl.model.parameters())
    offline_mlp_costs = dict(
        checkpoint_path=str(CKPT.relative_to(REPO)),
        checkpoint_bytes=CKPT.stat().st_size,
        model_parameters=int(param_count),
        architecture=[12, *ctl.model.hidden_dims, 1],
        documented_training_data_collection_usd=13.90,
        documented_training_note='From MLP_REPORT.txt: ~$13.90 OpenAI gpt-4o-mini paired edge-utility collection (~4,400 labeled pairs across 867 train/val questions); CPU MLP training cost negligible.',
    )

    print(f'mlp_top1 (3 comm rounds)  acc={a1:.4f} [{lo1:.3f},{hi1:.3f}] ({int(k1.sum())}/{len(k1)}) | '
          f'tokens/q={k1_metrics["total_tokens"]["mean"]:.0f} | cost=${k1_metrics["cost_usd"]["total"]:.4f} '
          f'(${k1_metrics["cost_usd"]["mean"]*1000:.2f}m/q) | '
          f'wall={k1_metrics["wall_latency_s"]["mean"]:.2f}s (parallel_llm={k1_metrics["parallel_llm_latency_s"]["mean"]:.2f}s, '
          f'mlp_select={k1_metrics["mlp_select_ms"]["mean"]:.2f}ms)')
    print(f'mlp_top2 (3 comm rounds)  acc={a2:.4f} [{lo2:.3f},{hi2:.3f}] ({int(k2.sum())}/{len(k2)}) | '
          f'tokens/q={k2_metrics["total_tokens"]["mean"]:.0f} | cost=${k2_metrics["cost_usd"]["total"]:.4f} '
          f'(${k2_metrics["cost_usd"]["mean"]*1000:.2f}m/q) | '
          f'wall={k2_metrics["wall_latency_s"]["mean"]:.2f}s (parallel_llm={k2_metrics["parallel_llm_latency_s"]["mean"]:.2f}s, '
          f'mlp_select={k2_metrics["mlp_select_ms"]["mean"]:.2f}ms)')
    print(f'k2 - k1                   acc={ad:+.4f} [{lod:+.3f},{hid:+.3f}] | '
          f'delta_tokens/q={k2_metrics["total_tokens"]["mean"] - k1_metrics["total_tokens"]["mean"]:+.0f} | '
          f'delta_cost=${k2_metrics["cost_usd"]["total"] - k1_metrics["cost_usd"]["total"]:+.4f}')

    by = defaultdict(list)
    for r in compared:
        by[r['benchmark']].append(r)
    print('per benchmark:')
    by_summary = {}
    for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval'):
        grp = by.get(name, [])
        if not grp:
            continue
        m1_b = _summarize_policy_metrics(grp, 'k1_total', 'k1_correct')
        m2_b = _summarize_policy_metrics(grp, 'k2_total', 'k2_correct')
        print(f'  {name:<12} k=1: {m1_b["correct"]}/{m1_b["n"]} ({m1_b["accuracy"]:.3f}) '
              f'tok/q={m1_b["total_tokens"]["mean"]:.0f} ${m1_b["cost_usd"]["total"]:.4f} {m1_b["wall_latency_s"]["mean"]:.1f}s | '
              f'k=2: {m2_b["correct"]}/{m2_b["n"]} ({m2_b["accuracy"]:.3f}) '
              f'tok/q={m2_b["total_tokens"]["mean"]:.0f} ${m2_b["cost_usd"]["total"]:.4f} {m2_b["wall_latency_s"]["mean"]:.1f}s')
        by_summary[name] = dict(
            n=len(grp),
            k1_correct=m1_b['correct'],
            k2_correct=m2_b['correct'],
            k1=m1_b,
            k2=m2_b,
        )

    summary = dict(
        study=manifest['study'],
        compared=len(compared),
        supported_total=manifest['supported_count'],
        unsupported_humaneval=manifest['unsupported_count'],
        error_events=len(errors),
        actual_shared_spend_usd=spend,
        k1_accuracy=a1, k1_ci=[lo1, hi1], k1_correct=int(k1.sum()),
        k2_accuracy=a2, k2_ci=[lo2, hi2], k2_correct=int(k2.sum()),
        k2_minus_k1=ad, k2_minus_k1_ci=[lod, hid],
        r1_shared=r1_summary,
        k1_standalone=k1_metrics,
        k2_standalone=k2_metrics,
        offline_mlp_costs=offline_mlp_costs,
        by_benchmark=by_summary,
    )
    (out_dir / 'analysis.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n',
        encoding='utf-8')
    print('wrote', out_dir / 'analysis.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT, help='Output directory (default: results/mlp_final_580_v2)')
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--code-checkpoint', type=Path, default=None,
                      help='Optional validated python_ast_v1 checkpoint; enables HumanEval.')
    prep.add_argument('--code-weights', type=str, default=None,
                      help='Expected weights_sha256 for --code-checkpoint.')
    run_p = sub.add_parser('run')
    run_p.add_argument('--workers', type=int, default=12)
    run_p.add_argument('--spend-cap', type=float, default=15.0)
    run_p.add_argument('--limit', type=int, default=None)
    run_p.add_argument('--benchmark', type=str, default=None,
                       help='Optional single-benchmark filter (e.g. humaneval) over supported keys.')
    sub.add_parser('analyze')
    args = parser.parse_args(argv)
    out_dir = args.out if args.out.is_absolute() else (REPO / args.out)
    if args.command == 'prepare':
        if (args.code_checkpoint is None) != (args.code_weights is None):
            raise SystemExit('Provide both --code-checkpoint and --code-weights, or neither.')
        prepare(out_dir, code_checkpoint=args.code_checkpoint, code_weights=args.code_weights)
    elif args.command == 'run':
        if not (out_dir / 'plan' / 'manifest.json').exists():
            raise SystemExit('Run prepare first.')
        run(out_dir, args.workers, args.spend_cap, args.limit, benchmark=args.benchmark)
    else:
        analyze(out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
