"""Read saved evidence and write a new documentation audit; never call providers/scorers."""
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def main():
    lock = yaml.safe_load((ROOT / 'configs/final_test_sample_580.yaml').read_text())
    keys = {key for values in lock['keys'].values() for key in values}
    assert len(keys) == 580
    audit_path = 'results/dysco_accuracy_recovery_20261214_v1/completion_20261214T154110Z_47139.json'
    campaign = read(audit_path)
    assert campaign['complete'] and campaign['provider_calls_made_by_audit'] == 0
    assert all(row['committed'] == row['scored'] == 580 for row in campaign['methods'].values())
    native = read('results/dysco_accuracy_recovery_20261214_v1/plan.json')
    assert all(set(row['selected_keys']) == keys for row in native['methods'])
    baselines = {}
    for method in ('vanilla', 'cot', 'self_consistency', 'empty', 'ring', 'static_sparse', 'fully_connected'):
        folder = ROOT / 'results/baselines_sample_580' / method
        outcomes = [json.loads(p.read_text()) for p in (folder / 'outcomes').glob('*.json')]
        scores = {row['key']: row for p in (folder / 'scores').glob('*.json') for row in [json.loads(p.read_text())]}
        assert len(outcomes) == len(scores) == 580
        assert {row['key'] for row in outcomes} == set(scores) == keys
        grouped = {}
        for row in outcomes:
            result = grouped.setdefault(row['benchmark'], dict(records=0, correct=0, null_predictions=0))
            result['records'] += 1
            result['correct'] += scores[row['key']]['correct'] is True
            result['null_predictions'] += row.get('prediction') is None
        baselines[method] = grouped
    timing_path = 'results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/requested_scope_report.json'
    timing = read(timing_path)
    assert timing['requested_scope_complete'] and timing['question_workers'] == 1
    assert len(timing['methods']) == 12 and timing['excluded_methods'] == ['dysco']
    timings = {}
    for method, row in timing['methods'].items():
        traces = [json.loads(p.read_text()) for p in (Path(row['evidence_root']) / 'traces').glob('*.json')]
        assert len(traces) == 144 and row['primary_eligible']
        assert all(t['complete'] and not t['cached'] and not t['sleep_detected'] and t['workers'] == 1 for t in traces)
        groups = {}
        for benchmark in ('all', 'gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval'):
            selected = [t for t in traces if t['phase'] == 'measured' and (benchmark == 'all' or t['benchmark'] == benchmark)]
            assert len(selected) == (120 if benchmark == 'all' else 20)
            mean = statistics.mean(t['seconds'] for t in selected)
            assert abs(mean - row['groups']['measured/' + benchmark]['mean_seconds']) < 1e-8
            groups[benchmark] = dict(count=len(selected), mean_seconds=mean, invalid=sum(t['invalid'] for t in selected))
        timings[method] = groups
    sc_root = ROOT / 'results/sc_he_test80_20261214_114930/run'
    scores = [json.loads(p.read_text()) for p in (sc_root / 'scores').glob('*.json')]
    assert len(scores) == 80 and {s['result']['task_id'] for s in scores} == {k.split('/', 1)[1] for k in keys if k.startswith('humaneval/')}
    assert sum(s['result']['passed'] for s in scores) == 69
    responses = [e for line in (sc_root / 'calls.jsonl').open() for e in [json.loads(line)] if e['event'] == 'response']
    assert len(responses) == 400
    usage = [e['completion']['usage'] for e in responses]
    cost_nano = sum((u['input_tokens'] - u['cached_input_tokens']) * 150 + u['cached_input_tokens'] * 75 + u['output_tokens'] * 600 for u in usage)
    tracked = set(subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0'))
    links = []
    for target in re.findall(r'\]\(([^)]+)\)', (ROOT / 'PAPER_HANDOFF.md').read_text()):
        if not re.match(r'[a-z]+://|#', target):
            path = target.split('#')[0]
            links.append(dict(path=path, exists=(ROOT / path).exists(), tracked=path in tracked))
    assert all(row['exists'] for row in links)
    mlp_paths = ['results/mlp_final_580', 'results/mlp_final_580_v2', 'results/mlp_final_580_humaneval', 'results/paired_humaneval', 'results/openai_paired/checkpoints/mlp_openai_gated_v2.pt']
    result = dict(date='2026-12-15', purpose='read_only_saved_evidence_documentation_audit',
                  handoff_sha256=digest('PAPER_HANDOFF.md'),
                  provider_calls=0, generated_program_executions=0, new_scores=0,
                  limits='Counts/membership/trace arithmetic only; no full journal-chain, literature or missing-MLP-artifact certification.',
                  research_completion=dict(path=audit_path, sha256=digest(audit_path), methods=campaign['methods'], benchmarks=campaign['benchmarks']),
                  baselines=baselines, single_worker_timing=timings,
                  timing_report=dict(path=timing_path, sha256=digest(timing_path), cumulative_known_cost_usd=timing['cumulative_known_cost_usd']),
                  humaneval_sc=dict(scores=80, correct=69, response_events=400, known_cost_nano_usd=cost_nano),
                  mlp_report=dict(path='MLP_REPORT.txt', sha256=digest('MLP_REPORT.txt'), evidence_status='teammate_report_only_for_missing_raw_artifacts', missing_paths=[p for p in mlp_paths if not (ROOT / p).exists()]),
                  local_links=links)
    output = ROOT / 'docs/paper_handoff_audit_20261215.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('Saved', output.relative_to(ROOT))
    print('Checked 7 baseline key sets, six-method completion summary, 1,728 single-worker traces, and 80 SC scores / 400 responses.')
    print('SC known USD:', cost_nano / 1e9)
    print('MLP missing paths:', len(result['mlp_report']['missing_paths']))


if __name__ == '__main__':
    main()
