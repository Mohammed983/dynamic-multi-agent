#!/usr/bin/env python3
"""Paired MLP vs empty on the locked 2,286-question held-out final test.

Pre-registered in docs/EXPERIMENT_PROTOCOL.md. Round 1 is shared; round 2 is
continued under empty and under mlp_top1. HumanEval is unsupported for this
answer_agreement checkpoint. Usage:

  PYTHONPATH=. .venv/bin/python experiments/mlp_vs_empty_final.py prepare
  PYTHONPATH=. .venv/bin/python experiments/mlp_vs_empty_final.py run --workers 8 --spend-cap 25
  PYTHONPATH=. .venv/bin/python experiments/mlp_vs_empty_final.py analyze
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

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import arithmetic_data, mmlu_data, poster_subset, single_agent_poc as poc  # noqa: E402
from src.controllers.mlp import MLPController  # noqa: E402
from src.evaluation import exact_match, option_exact_match  # noqa: E402
from src.paired_execution import read_json, read_rows  # noqa: E402

OUT = REPO / 'results' / 'mlp_vs_empty_final'
CKPT = REPO / 'results/openai_paired/checkpoints/mlp_openai_gated_v2.pt'
WEIGHTS = '642a4024c82a7aa2841ba324524ad5c6d881720001ed0a8e92bf51f688f8c2d2'
PRICE_IN, PRICE_OUT = 0.15e-6, 0.60e-6
MODEL = 'gpt-4o-mini-2024-07-18'


def assemble_final():
    """All 2,286 final-test items from locked prepared sources (poster prefix checked)."""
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
    if set(he_q) != set(hlock['split_membership']['test']):
        raise ValueError('HumanEval test-80 membership differs.')

    public, refs = [], []

    def add(benchmark, item_id, question, reference, answer_format, option_labels, provenance):
        key = f'{benchmark}/{item_id}'
        public.append(dict(key=key, benchmark=benchmark, item_id=item_id, question=question,
                           split='test', provenance=provenance, answer_format=answer_format,
                           option_labels=option_labels))
        refs.append(dict(key=key, reference=reference))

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

    counts = Counter(r['benchmark'] for r in public)
    expected = dict(gsm8k=1319, aqua_rat=254, multi_arith=180, svamp=300, mmlu=153, humaneval=80)
    if counts != expected or len(public) != 2286:
        raise ValueError(f'Final assembly counts differ: {dict(counts)}')
    derived = tuple(item['key'] for name in poc.NAMES
                    for item in [row for row in public if row['benchmark'] == name][:20])
    if derived != poster_subset.membership():
        raise ValueError('Assembled final-test prefix is not the locked poster subset.')
    return public, refs


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'plan' / 'manifest.json').exists():
        raise SystemExit('Plan already exists at results/mlp_vs_empty_final/plan')
    public, refs = assemble_final()
    ctl = MLPController.load(CKPT, threshold=0.0, top_k=1)
    digest = ctl.snapshot_descriptor()['weights_sha256']
    if digest != WEIGHTS or not ctl.provenance.get('validated'):
        raise ValueError('Checkpoint hash or validated flag mismatch.')
    plan = OUT / 'plan'
    plan.mkdir(parents=True, exist_ok=False)
    (plan / 'cohort').mkdir()
    for name, rows in (('questions.jsonl', public), ('references.jsonl', refs)):
        with (plan / 'cohort' / name).open('x', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    supported = [r['key'] for r in public if r['benchmark'] != 'humaneval']
    manifest = dict(
        schema_version=1, study='mlp_vs_empty_final_test_v1', selected_count=2286,
        primary_keys=supported, primary_count=len(supported),
        poster_keys=list(poster_subset.membership()),
        parent_cohort_id=poster_subset.COHORT_ID, keys_sha256=poster_subset.KEYS_SHA256,
        model=MODEL, agents=4, rounds=2, mlp_threshold=0.0, top_k=1,
        mlp_checkpoint=str(CKPT.relative_to(REPO)), weights_sha256=WEIGHTS,
        humaneval='unsupported', historical_overlap_checked=False,
        historical_overlap_note='results/gpt4o_mini_poc_v1/plan absent; membership from frozen locks',
        scores_used_for_tuning=False, spend_cap_usd=25.0, provider_calls_made=0)
    manifest['plan_id'] = poc.object_hash(manifest)
    poc.write_json(plan / 'manifest.json', manifest)
    print(json.dumps(dict(plan_id=manifest['plan_id'], questions=2286,
                          primary=len(supported), provider_calls_made=0), indent=2))


def _score(item, prediction, reference):
    if item['answer_format'] == 'numeric':
        return bool(exact_match(prediction, reference))
    if item['answer_format'] == 'option':
        return bool(option_exact_match(prediction, reference, option_labels=item['option_labels']))
    raise ValueError('code scoring not used in this comparison')


def _worker_init():
    global _ITEMS, _REFS, _CONTROLLER
    from dotenv import load_dotenv
    load_dotenv(REPO / '.env')
    public = poc.read_rows(OUT / 'plan/cohort/questions.jsonl')
    _ITEMS = {r['key']: r for r in public}
    _REFS = {r['key']: r['reference'] for r in poc.read_rows(OUT / 'plan/cohort/references.jsonl')}
    _CONTROLLER = MLPController.load(CKPT, threshold=0.0, top_k=1)


def _shard(key: str):
    from src.openai_client import OpenAILLM
    from src.runner import continue_question, run_question
    item = _ITEMS[key]
    started = time.time()
    result = dict(key=key, benchmark=item['benchmark'], status='started', spend=0.0)
    if item['benchmark'] == 'humaneval':
        result.update(status='unsupported', reason='mlp_answer_agreement_humaneval')
        result['seconds'] = round(time.time() - started, 1)
        return result
    box = {}
    backend = None
    try:
        key_env = os.environ.get('OPENAI_API_KEY', '')
        backend = OpenAILLM(api_key=key_env, model=MODEL, max_output_tokens=2048,
                            temperature=1.0, timeout=60, max_calls=20)
        descriptor = backend.snapshot_descriptor()

        def on_round(snap):
            box['snap'] = snap

        run_question(item['question'], backend, 4, 1, 'empty', (),
                     answer_format=item['answer_format'], option_labels=item['option_labels'],
                     on_round_complete=on_round, backend_settings=descriptor)
        snap = box['snap']
        empty = continue_question(snap, backend, 1, topology='empty')
        mlp = continue_question(snap, backend, 1, topology='dynamic', controller=_CONTROLLER)
        ref = _REFS[key]
        e_ok = _score(item, empty['prediction'], ref)
        m_ok = _score(item, mlp['prediction'], ref)
        usage = empty['continuation_usage']
        usage2 = mlp['continuation_usage']
        # round-1 usage is on the first run_question result; approximate via backend calls
        spend = (usage['input_tokens'] + usage2['input_tokens']) * PRICE_IN
        spend += (usage['output_tokens'] + usage2['output_tokens']) * PRICE_OUT
        # include round-1 from agent histories on the snapshot
        r1 = snap.to_dict()['state']
        for agent in r1['agents']:
            for resp in agent['history']:
                spend += resp.get('input_tokens', 0) * PRICE_IN + resp.get('output_tokens', 0) * PRICE_OUT
        edges = mlp['trace'][-1]['edges'] if mlp.get('trace') else []
        result.update(
            status='compared', empty_prediction=empty['prediction'], empty_correct=e_ok,
            mlp_prediction=mlp['prediction'], mlp_correct=m_ok,
            mlp_edges=edges, spend=spend,
            empty_cont_tokens=usage, mlp_cont_tokens=usage2)
    except Exception as exc:
        result['status'] = 'error'
        result['detail'] = ''.join(traceback.format_exception_only(type(exc), exc))[-400:]
    finally:
        if backend is not None and hasattr(backend, 'close'):
            backend.close()
        result['seconds'] = round(time.time() - started, 1)
    return result


def run(workers: int, spend_cap: float, limit: int | None):
    manifest = poc.read_json(OUT / 'plan/manifest.json')
    if manifest.get('weights_sha256') != WEIGHTS:
        raise SystemExit('Plan checkpoint hash mismatch.')
    keys = list(manifest['primary_keys'])
    if limit is not None:
        keys = keys[:limit]
    done = set()
    results_path = OUT / 'results.jsonl'
    if results_path.exists():
        for line in results_path.open():
            row = json.loads(line)
            if row.get('status') in {'compared', 'unsupported'}:
                done.add(row['key'])
    queue = [k for k in keys if k not in done]
    print(f'primary {len(keys)}, done {len(done)}, queued {len(queue)}, cap ${spend_cap:.2f}', flush=True)
    spent = 0.0
    if results_path.exists():
        spent = sum(json.loads(l).get('spend', 0.0) for l in results_path.open())
    stats = Counter()
    pending = {}
    nxt = 0
    ctx = mp.get_context('spawn')
    with ctx.Pool(workers, initializer=_worker_init) as pool:
        def dispatch():
            nonlocal nxt
            while len(pending) < workers and nxt < len(queue) and spent + len(pending) * 0.01 < spend_cap:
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


def analyze():
    rows = [json.loads(l) for l in (OUT / 'results.jsonl').open()] if (OUT / 'results.jsonl').exists() else []
    compared = [r for r in rows if r.get('status') == 'compared']
    unsupported = sum(r.get('status') == 'unsupported' for r in rows)
    errors = [r for r in rows if r.get('status') == 'error']
    spend = sum(r.get('spend', 0.0) or 0.0 for r in rows)
    print(f'rows {len(rows)} compared {len(compared)} unsupported {unsupported} errors {len(errors)} spend ${spend:.3f}')
    if not compared:
        return
    empty = np.array([1.0 if r['empty_correct'] else 0.0 for r in compared])
    mlp = np.array([1.0 if r['mlp_correct'] else 0.0 for r in compared])
    diff = mlp - empty
    rng = np.random.default_rng(0)

    def boot(vals, n=4000):
        b = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)]
        return float(vals.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    e_acc, e_lo, e_hi = boot(empty)
    m_acc, m_lo, m_hi = boot(mlp)
    d_acc, d_lo, d_hi = boot(diff)
    print(f'empty accuracy  {e_acc:.4f} [{e_lo:.3f},{e_hi:.3f}]')
    print(f'mlp_top1 acc    {m_acc:.4f} [{m_lo:.3f},{m_hi:.3f}]')
    print(f'mlp - empty     {d_acc:+.4f} [{d_lo:+.3f},{d_hi:+.3f}]')
    better = int(((mlp == 1) & (empty == 0)).sum())
    worse = int(((mlp == 0) & (empty == 1)).sum())
    tied = int((mlp == empty).sum())
    print(f'items better/worse/tied for mlp vs empty: {better}/{worse}/{tied}')
    by = defaultdict(list)
    for r in compared:
        by[r['benchmark']].append(r)
    print('per benchmark (correct/n):')
    for name in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu'):
        group = by.get(name, [])
        if not group:
            continue
        ec = sum(1 for r in group if r['empty_correct'])
        mc = sum(1 for r in group if r['mlp_correct'])
        print(f'  {name:<12} empty {ec}/{len(group)}  mlp {mc}/{len(group)}  delta {(mc-ec)/len(group):+.3f}')
    summary = dict(
        compared=len(compared), unsupported=unsupported, errors=len(errors), spend_usd=spend,
        empty_accuracy=e_acc, empty_ci=[e_lo, e_hi],
        mlp_accuracy=m_acc, mlp_ci=[m_lo, m_hi],
        mlp_minus_empty=d_acc, mlp_minus_empty_ci=[d_lo, d_hi],
        better=better, worse=worse, tied=tied,
        by_benchmark={name: dict(n=len(by[name]),
                                 empty=sum(1 for r in by[name] if r['empty_correct']),
                                 mlp=sum(1 for r in by[name] if r['mlp_correct']))
                      for name in by})
    poc.write_json(OUT / 'analysis.json', summary)
    print('wrote', OUT / 'analysis.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    run_p = sub.add_parser('run')
    run_p.add_argument('--workers', type=int, default=8)
    run_p.add_argument('--spend-cap', type=float, default=25.0)
    run_p.add_argument('--limit', type=int, default=None, help='optional cap on primary keys for smoke')
    sub.add_parser('analyze')
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        prepare()
    elif args.command == 'run':
        if not (OUT / 'plan' / 'manifest.json').exists():
            raise SystemExit('Run prepare first.')
        run(args.workers, args.spend_cap, args.limit)
    else:
        analyze()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
