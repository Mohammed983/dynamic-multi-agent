"""Offline budget bounds, acceptance evidence and identity-checked paired reports."""
from pathlib import Path

from ... import single_agent_poc as poc
from ...arithmetic_data import digest
from ...paired_execution import writer
from .execution import artifact
from .plan import check
from .runner import SUPPORTED


def budget(plan_path):
    plan, _, _ = check(plan_path)
    cfg = plan['generation']
    output = cfg['max_output_tokens']
    # This is the largest input reservation accepted by the execution ledger.
    input_bound = plan['context_token_limit'] - output
    rates = cfg['pricing']
    per_call = input_bound * rates['input_nano_usd_per_token'] + output * rates['output_nano_usd_per_token']
    stages = {}
    for name, count in [('smoke', plan['smoke_maximum_calls']), ('full', plan['maximum_calls'])]:
        stages[name] = dict(maximum_attempts=count, maximum_output_tokens=count * output,
            output_ceiling_cost_nano_usd=count * output * rates['output_nano_usd_per_token'],
            context_bound_cost_nano_usd=count * per_call,
            planned_budget_covers_context_bound=plan['budget_nano_usd'] >= count * per_call,
            minimum_dispatch_span_seconds=(count - 1) * cfg['minimum_request_interval_seconds'])
    return dict(plan_id=plan['plan_id'], model=cfg['model'], pricing=rates,
        budget_nano_usd=plan['budget_nano_usd'], stages=stages, funding_authorized=False,
        caveats=['Output ceiling cost excludes input; it is not a completion estimate.',
                 'Context bound assumes every attempt reaches both token bounds, without cache discounts.',
                 'The full bound includes smoke. Deadline, invalid output and early stopping can reduce calls.',
                 'Public prices do not verify account model access or available funds.'])


def verify_resume(root, plan_path, *, stage='smoke'):
    """Verify a completed, keyless resume and retain unchanged-journal evidence."""
    from . import study
    root = Path(root)
    plan, _, _ = check(plan_path)
    binding = study._binding(root, plan)
    keys = plan['smoke_keys'] if stage == 'smoke' else plan['supported_keys']
    if stage not in {'smoke', 'remaining'} or any(
            artifact(root, 'results', k, plan['plan_id']) is None or
            artifact(root, 'scores', k, plan['plan_id']) is None for k in keys):
        raise ValueError('Complete and score the selected stage before verifying no-generation resume.')
    before = digest(root/'calls.jsonl')
    study.run(plan_path, root, stage=stage, resume=True,
              fixture_backend=study.ConsensusFixture() if binding['simulated'] else None)
    # run never constructs its live provider when every target is committed.
    after = digest(root/'calls.jsonl')
    if before != after:
        raise ValueError('Resume changed the call journal; preserve evidence.')
    receipt = dict(stage=stage, journal_sha256=after, no_new_generation=True,
                   simulated=binding['simulated'])
    with writer(root):
        if digest(root/'calls.jsonl') != after:
            raise ValueError('Call journal changed during resume verification.')
        artifact(root, 'resume_checks', [stage, after], plan['plan_id'], receipt)
    return receipt


def acceptance(root, report):
    """Acceptance gates reflect real evidence, never fixture accuracy."""
    root = Path(root)
    plan, items, _ = check(root/'plan', current=False)
    clean = not any(report[k] for k in ('held_reservation_nano_usd', 'unknown_usage_attempts',
        'failed_slots', 'unresolved_slots', 'model_mismatches', 'bound_violations'))
    journal = digest(root/'calls.jsonl') if (root/'calls.jsonl').exists() else None
    checks = {}
    for stage, keys in [('smoke', plan['smoke_keys']), ('remaining', plan['supported_keys'])]:
        scored = all(artifact(root, 'scores', k, plan['plan_id']) is not None for k in keys)
        receipt = artifact(root, 'resume_checks', [stage, journal], plan['plan_id'])
        replay = receipt == dict(stage=stage, journal_sha256=journal,
                                 no_new_generation=True, simulated=report['simulated'])
        checks[stage] = dict(scored=scored, no_new_generation_resume=replay)
    real = not report['simulated'] and report['physical_api_calls'] > 0
    diagnostics = dict(invalid_reasons={}, stop_reasons={}, completed_rounds={},
                       critique_word_counts=[], judge_scores=[], maximum_input_bound=0)
    from .execution import inspect_ledger
    _, state = inspect_ledger(root, plan, simulated=report['simulated'])
    for attempt in state['attempts'].values():
        diagnostics['maximum_input_bound'] = max(diagnostics['maximum_input_bound'], attempt['start']['input_bound'])
    for item in items:
        result = artifact(root, 'results', item['key'], plan['plan_id'])
        if not result or item['benchmark'] not in SUPPORTED:
            continue
        for field, dest in [('reason', 'invalid_reasons'), ('stop_reason', 'stop_reasons'),
                            ('completed_rounds', 'completed_rounds')]:
            if result.get(field) is not None:
                key = str(result[field])
                diagnostics[dest][key] = diagnostics[dest].get(key, 0) + 1
        for row in result['trace']:
            diagnostics['critique_word_counts'].extend(len(m['critique'].split()) for m in row.get('messages', []))
            diagnostics['judge_scores'].extend(row.get('verifier_scores', []))
    return dict(real_generation=real, accounting_reconciled=clean, stages=checks,
        api_ready=real and clean and all(checks['smoke'].values()),
        supported_cohort_complete=real and clean and all(checks['remaining'].values()),
        diagnostics=diagnostics,
        cost_reconciliation='Provider usage at frozen rates; invoice/account balance not verified.')


def compare(root, baseline):
    from . import study
    root, baseline = Path(root), Path(baseline)
    plan, items, _ = check(root/'plan', current=False)
    method = study.report(root)
    single = poc.inspect_run(baseline, current=False)
    if single['plan']['plan_id'] != plan['cohort_plan_id']:
        raise ValueError('Single-agent plan differs from the frozen DySCo cohort.')
    for name in ('questions.jsonl', 'references.jsonl'):
        if digest(baseline/'plan'/name) != digest(root/'plan/cohort'/name):
            raise ValueError('Paired question/reference identities differ.')
    expected = plan['generation']
    if any(single['plan']['config'][k] != expected[k] for k in
           ('model', 'max_output_tokens', 'temperature', 'timeout', 'minimum_request_interval_seconds')):
        raise ValueError('Single-agent generation settings differ.')
    rows = {}
    for name in (*SUPPORTED, 'humaneval'):
        keys = [i['key'] for i in items if i['benchmark'] == name]
        pairs = []
        for key in keys if name in SUPPORTED else []:
            score = artifact(root, 'scores', key, plan['plan_id'])
            if score is not None and key in single['scores']:
                pairs.append(dict(key=key, dysco_correct=score['correct'],
                                  single_correct=single['scores'][key]['correct']))
        n = len(pairs)
        wins = sum(p['dysco_correct'] and not p['single_correct'] for p in pairs)
        losses = sum(p['single_correct'] and not p['dysco_correct'] for p in pairs)
        attempts = [a for a in single['attempts'].values() if a['key'] in keys]
        tokens = dict(input_tokens=0, output_tokens=0, total_tokens=0, cached_input_tokens=0)
        cost = held = 0
        for attempt in attempts:
            usage = (attempt['outcome'] or {}).get('usage')
            if usage is not None:
                cost += poc._cost(single['plan'], usage)
                for k in tokens:
                    tokens[k] += usage[k]
            elif attempt['state'] != 'request_not_dispatched':
                held += attempt['reserved']
        rows[name] = dict(eligible=len(keys), supported=len(keys) if name in SUPPORTED else 0,
            paired=n, missing_pairs=len(keys)-n if name in SUPPORTED else 0,
            dysco_only_correct=wins, single_only_correct=losses,
            both_correct=sum(p['single_correct'] and p['dysco_correct'] for p in pairs),
            both_incorrect=sum(not p['single_correct'] and not p['dysco_correct'] for p in pairs),
            paired_accuracy_difference=(wins-losses)/n if n else None, pairs=pairs,
            dysco=method['benchmarks'][name], single_agent=dict(
                scored=sum(k in single['scores'] for k in keys),
                physical_api_calls=sum(a['state'] not in {'reserved', 'request_not_dispatched'} for a in attempts),
                known_tokens=tokens, known_cost_nano_usd=cost, held_reservation_nano_usd=held))
    baseline_clean = not (single['unknown_usage_attempts'] or single['bound_violations'] or
                          single['unresolved_reservation_nano_usd'])
    return dict(plan_id=plan['plan_id'], baseline_plan_id=single['plan']['plan_id'],
        simulated=method['simulated'], baseline_accounting_reconciled=baseline_clean,
        performance_comparison_valid=not method['simulated'] and baseline_clean and
                                     method['acceptance']['accounting_reconciled'],
        completion=method['acceptance'], benchmarks=rows,
        baseline_evidence={name: digest(baseline/name) for name in
                           ('execution.json', 'generation.jsonl', 'scores.jsonl')},
        caveats=['Paired differences use the intersection of scored outcomes, including invalid answers.',
                 'Missing pairs and unsupported HumanEval are excluded explicitly; no pooled accuracy.',
                 'Synthetic comparisons verify wiring only and provide no performance evidence.'])
