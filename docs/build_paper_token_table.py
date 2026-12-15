"""Rebuild the paper token tables from committed usage; standard library only."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/paper_token_metrics_20261215'
METHODS = {
    'vanilla': 'Vanilla', 'cot': 'Chain-of-thought', 'self_consistency': 'Self-consistency',
    'empty': 'Empty', 'ring': 'Ring', 'static_sparse': 'Fixed chain',
    'fully_connected': 'Fully connected', 'agentprune': 'AgentPrune', 'dytopo': 'DyTopo',
    'g_designer': 'G-Designer', 'st_evo': 'ST-EVO', 'todycomm': 'TodyComm',
}
FIELDS = ('input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens',
          'known_usage_attempts', 'unknown_usage_attempts', 'known_cost_nano_usd', 'held_cost_nano_usd')


def aggregate(rows):
    result = {field: sum(row[field] for row in rows) for field in FIELDS}
    result['questions'] = len(rows)
    assert result['questions'] > 0
    result['api_requests'] = result['known_usage_attempts'] + result['unknown_usage_attempts']
    for field in ('input_tokens', 'output_tokens', 'total_tokens'):
        result['mean_' + field + '_per_question'] = result[field] / len(rows)
    return result


def main():
    raw = (OUTPUT / 'per_question_usage.jsonl').read_bytes()
    provenance = json.loads((OUTPUT / 'provenance.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == provenance['per_question_usage_sha256']
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len(METHODS) * 580
    assert len({(r['method'], r['key']) for r in rows}) == len(rows)
    for row in rows:
        assert set(row) == set(FIELDS) | {'method', 'key', 'benchmark', 'usage_evidence_sha256'}
        assert all(type(row[f]) is int and row[f] >= 0 for f in FIELDS)
        assert row['total_tokens'] == row['input_tokens'] + row['output_tokens']
        assert row['cached_input_tokens'] <= row['input_tokens']
        assert row['known_cost_nano_usd'] == ((row['input_tokens'] - row['cached_input_tokens']) * 150
            + row['cached_input_tokens'] * 75 + row['output_tokens'] * 600)
    summaries = []
    for method, name in METHODS.items():
        selected = [r for r in rows if r['method'] == method]
        assert {r['key'] for r in selected} == set(provenance['final_test_keys'])
        result = aggregate(selected)
        historical = provenance['unknown_historical_attempts'].get(method, {})
        for field in ('unknown_usage_attempts', 'held_cost_nano_usd'):
            result[field] += historical.get(field, 0)
        result['api_requests'] = result['known_usage_attempts'] + result['unknown_usage_attempts']
        for field, expected in provenance['expected_totals'][method].items():
            assert result[field] == expected, (method, field, result[field], expected)
        benchmarks = {}
        for benchmark in ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval'):
            subset = [r for r in selected if r['benchmark'] == benchmark]
            assert len(subset) == (80 if benchmark == 'humaneval' else 100)
            benchmarks[benchmark] = aggregate(subset)
        result.update(method=method, name=name, benchmarks=benchmarks,
                      token_coverage='known_usage_only' if result['unknown_usage_attempts'] else 'complete',
                      validation_mean_seconds=provenance['validation_timing'][method]['seconds'],
                      validation_timing_questions=provenance['validation_timing'][method]['questions'])
        assert result['validation_timing_questions'] == 120
        summaries.append(result)
    summary = dict(schema=1, scope='final_test_580; SC combines legacy answer and opt-in AST code runs',
        token_definition='input plus output; cached input is already included in input, never added twice',
        denominator='580 final-test questions per method, including incorrect and invalid outcomes',
        excluded_phases=['training', 'development', 'poster', 'validation timing'],
        unknown_policy='Unknown failed-attempt tokens are not estimated or replaced with zero; '
                       'reported known totals are lower bounds when unknown attempts exist.',
        benchmark_unknown_policy='Research-method historical unknown attempts are retained at method '
                                 'level, not allocated to benchmarks; benchmark usage covers known attempts.',
        provider_calls_made=0, rows=summaries)
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    lines = [r'\begin{table}[t]', r'\centering',
        r'\caption{Mean validation generation time (120 questions per method), and separate final-test '
        r'known token usage and inference costs (580 questions per method). Tokens include input and '
        r'output. Unknown failed-attempt usage is excluded and retained separately; SC combines the '
        r'answer run and the opt-in AST code run.}', r'\label{tab:systems-tokens}',
        r'\begin{tabular}{lrrr}', r'\toprule', r'Method & Seconds & Tokens & USD \\', r'\midrule']
    for row in summaries:
        suffix = r'$^{\dagger}$' if row['unknown_usage_attempts'] else ''
        lines.append(f"{row['name']} & {row['validation_mean_seconds']:.3f} & "
                     f"{row['total_tokens']:,}{suffix} & {row['known_cost_nano_usd']/1e9:.3f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\vspace{2pt}',
              r'\par\footnotesize $\dagger$ Known token subtotal; one or more historical attempts have unknown usage.',
              r'\end{table}']
    (OUTPUT / 'table4_tokens.tex').write_text('\n'.join(lines) + '\n')
    # Optional alternative: normalize cost and each token category by the same
    # 580-question denominator. This is a wider table intended for table*.
    lines = [r'\begin{table*}[t]', r'\centering',
        r'\caption{Mean validation generation time and separate final-test known usage per question. '
        r'Input tokens include cached input. Averages use all 580 final-test questions; unknown '
        r'failed-attempt tokens remain unestimated. SC combines its answer and opt-in AST code runs.}',
        r'\begin{tabular}{lrrrrr}', r'\toprule',
        r'Method & Seconds & Input tokens/q & Output tokens/q & Total tokens/q & USD/q \\', r'\midrule']
    for row in summaries:
        suffix = r'$^{\dagger}$' if row['unknown_usage_attempts'] else ''
        lines.append(f"{row['name']}{suffix} & {row['validation_mean_seconds']:.3f} & "
                     f"{row['mean_input_tokens_per_question']:,.1f} & "
                     f"{row['mean_output_tokens_per_question']:,.1f} & "
                     f"{row['mean_total_tokens_per_question']:,.1f} & "
                     f"{row['known_cost_nano_usd']/1e9/580:.6f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\par\footnotesize $\dagger$ Known usage only; historical unknown attempts retained separately.',
              r'\end{table*}']
    (OUTPUT / 'table4_tokens_per_question.tex').write_text('\n'.join(lines) + '\n')
    print('Verified 6,960 unique question/method rows, 12 methods x 580 questions, all accounting totals, and 72 benchmark groups.')
    print('Rebuilt summary.json and both LaTeX tables; no inference or scoring executed.')


if __name__ == '__main__':
    main()
