"""Export saved final-test usage only; never import a model client or execute answers.

Run on the collection machine with `.venv/bin/python docs/export_paper_token_metrics.py`.
Readers of a fresh clone use docs/build_paper_token_table.py instead.
"""
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
import re
import sqlite3

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/paper_token_metrics_20261215'
RECOVERY = ROOT / 'results/dysco_accuracy_recovery_20261214_v1'
AUDIT = ROOT / 'docs/paper_handoff_audit_20261215.json'
BASELINES = ('vanilla', 'cot', 'self_consistency', 'empty', 'ring', 'static_sparse', 'fully_connected')
RESEARCH = ('agentprune', 'dytopo', 'g_designer', 'st_evo', 'todycomm')
TOKEN_FIELDS = ('input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def main():
    lock = yaml.safe_load((ROOT / 'configs/final_test_sample_580.yaml').read_text())
    keys = {k for group in lock['keys'].values() for k in group}
    assert len(keys) == 580
    audit = json.loads(AUDIT.read_text())
    sources = {}
    rows = {}
    successful_slots = {}
    evidence = defaultdict(list)

    def owner(slot):
        slot = slot.removeprefix('final_test/').removeprefix('evaluation/pruned/')
        matches = [key for key in keys if slot.startswith(key + '/')]
        assert len(matches) == 1, slot
        return matches[0]

    def row_for(method, slot):
        key = owner(slot)
        pair = method, key
        if pair not in rows:
            rows[pair] = dict(method=method, key=key, benchmark=key.split('/')[0],
                             known_usage_attempts=0, unknown_usage_attempts=0,
                             known_cost_nano_usd=0, held_cost_nano_usd=0,
                             **{field: 0 for field in TOKEN_FIELDS})
        return rows[pair]

    def add(method, slot, usage, proof, *, success=True):
        assert set(TOKEN_FIELDS) <= set(usage)
        assert all(type(usage[f]) is int and usage[f] >= 0 for f in TOKEN_FIELDS)
        assert usage['total_tokens'] == usage['input_tokens'] + usage['output_tokens']
        assert usage['cached_input_tokens'] <= usage['input_tokens']
        # An imported response in a recovery DB is the same paid response as its
        # original journal entry, not a second model request.
        identity = method, slot
        if success and identity in successful_slots:
            assert successful_slots[identity] == usage, ('Conflicting saved usage', identity)
            return
        if success:
            successful_slots[identity] = usage
        row = row_for(method, slot)
        row['known_usage_attempts'] += 1
        for field in TOKEN_FIELDS:
            row[field] += usage[field]
        row['known_cost_nano_usd'] += ((usage['input_tokens'] - usage['cached_input_tokens']) * 150
                                      + usage['cached_input_tokens'] * 75 + usage['output_tokens'] * 600)
        evidence[(method, row['key'])].append([slot, usage, proof])

    def journal(method, path, *, history_only=False):
        digest = hashlib.sha256()
        attempts = {}
        previous = None
        count = 0
        with path.open('rb') as stream:
            for line in stream:
                assert line.endswith(b'\n'), ('Truncated journal', path)
                digest.update(line)
                event = json.loads(line)
                assert event['previous'] == previous, ('Broken journal linkage', path)
                previous = event['sha256']
                count += 1
                attempt = event['attempt']
                kind = event['event']
                if kind == 'reserved':
                    assert attempt not in attempts
                    attempts[attempt] = dict(slot=event['slot'], reservation=event['reservation'],
                                             state=kind, usage=None, proof=event['sha256'])
                else:
                    assert attempt in attempts
                    state = attempts[attempt]
                    state['state'] = kind
                    if kind == 'response':
                        assert event['completion']['model'] == 'gpt-4o-mini-2024-07-18'
                        state['usage'] = event['completion']['usage']
                    elif kind in ('failed', 'abandoned'):
                        state['usage'] = event.get('usage')
                    state['proof'] = event['sha256']
        sources[str(path.relative_to(ROOT))] = dict(sha256=digest.hexdigest(), events=count,
                                                   journal_head=previous)
        for state in attempts.values():
            if state['state'] == 'reserved':
                raise AssertionError('Unexpected undispatched reservation')
            usage = state['usage']
            if usage is not None:
                add(method, state['slot'], usage, state['proof'], success=state['state'] == 'response')
            elif not history_only:
                assert state['state'] in ('failed', 'abandoned')
                row = row_for(method, state['slot'])
                row['unknown_usage_attempts'] += 1
                row['held_cost_nano_usd'] += state['reservation']

    for method in BASELINES:
        journal(method, ROOT / f'results/baselines_sample_580/{method}/calls.jsonl')
    journal('self_consistency', ROOT / 'results/sc_he_test80_20261214_114930/run/calls.jsonl')

    # Completed old ST-EVO/TodyComm questions were not copied into the recovery
    # call table. Read their original responses too and de-duplicate by slot.
    for method in ('st_evo', 'todycomm'):
        journal(method, ROOT / f'results/evaluation_queue_20261210_18h_v1/{method}/run/calls.jsonl',
                history_only=True)

    db_path = RECOVERY / 'controller.sqlite3'
    db = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    db.execute('BEGIN')
    head = dict(db.execute('SELECT id,sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone())
    sources[str(db_path.relative_to(ROOT))] = dict(event_head=head, access='read_only_snapshot')
    decoded_count = 0
    for call in db.execute('SELECT method,slot,state,completion FROM calls ORDER BY method,slot'):
        if call['method'] not in RESEARCH:
            continue
        assert call['state'] == 'response'
        value = call['completion']
        if value.startswith('@sha256:'):
            h = value[8:]
            raw = (RECOVERY / 'evidence' / h[:2] / (h + '.json')).read_bytes()
            assert sha(raw) == h, 'Saved response digest mismatch'
            completion = json.loads(raw)
        else:
            raw = value.encode()
            h = sha(raw)
            completion = json.loads(value)
        assert completion['model'] == 'gpt-4o-mini-2024-07-18'
        add(call['method'], call['slot'], completion['usage'], h)
        decoded_count += 1
    db.rollback()
    db.close()
    sources[str(db_path.relative_to(ROOT))]['decoded_response_rows'] = decoded_count

    # Publication cross-check: the known token totals must reproduce every
    # campaign's already retained known cost. Unknown historical attempts have
    # no token counts; retain their cumulative counts/exposure from that audit.
    adjustments = {}
    expected_totals = {}
    for method in RESEARCH:
        expected = audit['research_completion']['methods'][method]
        subset = [r for (m, _), r in rows.items() if m == method]
        cost = sum(r['known_cost_nano_usd'] for r in subset)
        count = sum(r['known_usage_attempts'] for r in subset)
        assert cost == expected['known'], (method, cost, expected['known'])
        unknown = expected['base_calls'] - count
        assert unknown >= 0
        adjustments[method] = dict(unknown_usage_attempts=unknown,
                                   held_cost_nano_usd=expected['held'],
                                   scope='method_total; not assigned to individual questions')
        assert bool(unknown) == bool(expected['held'])
        expected_totals[method] = dict(api_requests=expected['base_calls'],
                                       known_cost_nano_usd=expected['known'],
                                       held_cost_nano_usd=expected['held'])
    baseline_pattern = (r'- \*\*(\w+)\*\*: ([\d,]+) physical calls; ([\d,]+) input tokens; '
                        r'([\d,]+) output tokens; known \$([\d.]+); held \$([\d.]+);')
    baseline_totals = re.findall(baseline_pattern, (ROOT / 'PAPER_HANDOFF.md').read_text())
    assert {row[0] for row in baseline_totals} == set(BASELINES)
    for method, calls, inputs, outputs, cost_usd, held_usd in baseline_totals:
        subset = [r for (m, _), r in rows.items() if m == method and
                  (method != 'self_consistency' or r['benchmark'] != 'humaneval')]
        assert sum(r['input_tokens'] for r in subset) == int(inputs.replace(',', ''))
        assert sum(r['output_tokens'] for r in subset) == int(outputs.replace(',', ''))
        expected_totals[method] = dict(api_requests=int(calls.replace(',', '')),
            known_cost_nano_usd=int(Decimal(cost_usd) * 10**9),
            held_cost_nano_usd=int(Decimal(held_usd) * 10**9))
    expected_totals['self_consistency']['api_requests'] += audit['humaneval_sc']['response_events']
    expected_totals['self_consistency']['known_cost_nano_usd'] += audit['humaneval_sc']['known_cost_nano_usd']
    for method in BASELINES:
        subset = [r for (m, _), r in rows.items() if m == method]
        assert {r['key'] for r in subset} == keys
    for method in RESEARCH:
        assert {k for m, k in rows if m == method} == keys

    OUTPUT.mkdir(parents=True, exist_ok=True)
    published = []
    for pair, row in sorted(rows.items()):
        row['usage_evidence_sha256'] = sha(canonical(sorted(evidence[pair], key=lambda r: r[0])))
        published.append(row)
    (OUTPUT / 'per_question_usage.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in published))
    # Pin timing aggregates used by paper Table 4; raw timing is a different
    # validation cohort and is never used as the token denominator.
    timing_path = ROOT / 'results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/requested_scope_report.json'
    timing = json.loads(timing_path.read_text())
    timing_rows = {m:dict(seconds=r['groups']['measured/all']['mean_seconds'],
                         questions=r['groups']['measured/all']['count']) for m, r in timing['methods'].items()}
    manifest = dict(schema=1, purpose='offline_paper_table_token_export', provider_calls_made=0,
                    generated_program_executions=0, source_commit='990afdbf5a60f5e2bfb636cfe14e719b5e5476da',
                    final_test_questions=580, final_test_keys=sorted(keys),
                    sample_lock_sha256=sha((ROOT / 'configs/final_test_sample_580.yaml').read_bytes()),
                    sample_keys_sha256=lock['keys_sha256'],
                    input_price_nano_usd=150, cached_input_price_nano_usd=75, output_price_nano_usd=600,
                    sources=sources, unknown_historical_attempts=adjustments,
                    expected_totals=expected_totals,
                    validation_timing=timing_rows, timing_source=str(timing_path.relative_to(ROOT)),
                    timing_source_sha256=sha(timing_path.read_bytes()),
                    per_question_usage_sha256=sha((OUTPUT / 'per_question_usage.jsonl').read_bytes()),
                    limits='Known provider-reported usage only; unknown failed-attempt tokens remain unknown. '
                           'Journal linkage, response evidence digests and published cost reconciliation checked; '
                           'not a new full historical journal/receipt or scoring audit.')
    (OUTPUT / 'provenance.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(f'Exported {len(published)} question/method rows; all five research-method costs reconciled exactly.')


if __name__ == '__main__':
    main()
