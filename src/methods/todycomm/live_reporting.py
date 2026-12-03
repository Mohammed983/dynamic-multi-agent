"""Keyless scoring of schema-2 real outputs; synthetic journals cannot enter."""
import json
from pathlib import Path

from ...evaluation import exact_match, option_exact_match
from ...method_execution import Ledger
from .aggregation import aggregate
from .plan import cohort, DEFAULT_COHORT, digest
from .schemas import fingerprint
from .profile import load_profile


def report(root):
    root = Path(root)
    manifest = json.loads((root/'plan.json').read_text())
    binding = json.loads((root/'execution.json').read_text())
    if (manifest.get('plan_id') != fingerprint({k:v for k,v in manifest.items() if k!='plan_id'}) or
            manifest.get('kind') != 'evaluation' or manifest.get('simulated') is not False or
            binding.get('schema_version') != 2 or binding.get('simulated') is not False or
            binding.get('identity') != manifest['plan_id']):
        raise ValueError('Expected plan-bound real TodyComm evaluation evidence; fixtures are not accepted.')
    from .live import caller_config
    if (manifest['profile'] != load_profile() or binding['config'] != caller_config(manifest) or
            binding['max_calls'] != manifest['max_calls']):
        raise ValueError('Live report profile/accounting contract mismatch.')
    state = Ledger(root,manifest['plan_id'],binding['config']).inspect()
    unsafe = bool(state['unknown_usage_attempts'] or state['bound_violations'] or state['model_errors'] or
                  any(a['status'] != 'response' for a in state['attempts'].values()) or
                  len(state['attempts'])>manifest['max_calls'] or
                  state['known_cost_nano_usd']+state['reserved_exposure_nano_usd']>manifest['budget_nano_usd'])
    original, public, refs = cohort(DEFAULT_COHORT)
    smoke = {k for k in original['smoke_keys'] if next(t['benchmark'] for t in public if t['key']==k) in {'gsm8k','mmlu'}}
    expected = ([t for t in public if t['key'] in smoke] if manifest['stage']=='original_smoke' else
                [t for t in public if t['benchmark']!='humaneval' and t['key'] not in smoke])
    if manifest['stage']=='final_test':
        from .pools import final_tasks
        expected, final_refs, source_identities = final_tasks()
        if manifest['evaluation_sources'] != source_identities:
            raise ValueError('Final-test source provenance differs from plan.')
    if (manifest['stage'] not in {'original_smoke','remaining_development','final_test'} or manifest['tasks'] != expected or
            manifest['max_calls'] != len(expected)*24):
        raise ValueError('Live report stage membership differs from the frozen development cohort.')
    expected_refs = final_refs if manifest['stage']=='final_test' else {k:r for k,r in refs.items() if k in {t['key'] for t in expected}}
    refs = json.loads((root/'references.json').read_text())
    if digest(root/'references.json') != manifest['references_sha256'] or refs != expected_refs:
        raise ValueError('Offline references differ from frozen plan/source.')
    tasks = {t['key']:t for t in manifest['tasks']}
    episodes = {}
    for path in (root/'results').glob('*.json'):
        result = json.loads(path.read_text())
        key = result['task']['key']
        if (key in episodes or key not in tasks or path.stem != fingerprint(key) or
                result.get('schema_version') != 2 or result.get('simulated') is not False or
                result['task'] != tasks[key] or result['binding']['execution_identity'] != manifest['plan_id'] or
                result['binding']['settings'] != manifest['profile']['settings'] or result.get('stop_reason')!='fixed_horizon'):
            raise ValueError('Invalid or duplicate committed live episode.')
        head = manifest['profile']['support'][tasks[key]['benchmark']]['policy_head']
        if (result['binding']['encoder_identity'] != manifest['encoder_identity'] or
                result['binding']['policy_identity'] != manifest['checkpoints'][head]['identity']):
            raise ValueError('Episode asset provenance differs from plan.')
        slots = result['call_ids']
        expected = {slot for slot in state['responses'] if slot.startswith(key+'/round/')}
        if len(slots) != len(set(slots)) or set(slots) != expected or len(slots) != result['logical_calls']:
            raise ValueError('Episode lacks exact committed provider call evidence.')
        final = aggregate([o['answer'] for o in result['trace'][-1]['outputs']], result['final_potentials'],
                          tau=manifest['profile']['settings']['tau'], answer_format=tasks[key]['answer_format'],
                          option_labels=tasks[key]['option_labels'])
        if final != result['final']:
            raise ValueError('Live prediction differs from committed final weighted vote.')
        from .recovery import _load_states
        snapshots = _load_states(root/'episodes'/fingerprint(key), result['binding'])
        if not snapshots or snapshots[-1]['state']['phase']!='done' or snapshots[-1]['state']['result'] != result:
            raise ValueError('Live result lacks its committed recurrent-state snapshot chain.')
        episodes[key] = result
    metrics = {}
    for name in manifest['profile']['support']:
        group = [t for t in tasks.values() if t['benchmark']==name]
        complete = [t for t in group if t['key'] in episodes]
        correct = sum(exact_match(episodes[t['key']]['final']['prediction'],refs[t['key']])
                      if t['answer_format']=='numeric' else
                      option_exact_match(episodes[t['key']]['final']['prediction'],refs[t['key']],option_labels=t['option_labels'])
                      for t in complete)
        n = len(group)
        metrics[name] = dict(planned=n, completed=len(complete), correct=correct,
                            invalid=sum(episodes[t['key']]['final']['status']!='answered' for t in complete),
                            incomplete=n-len(complete), unsupported=(80 if manifest['stage']=='final_test' else 32) if name=='humaneval' else 0,
                            accuracy=correct/n if n and len(complete)==n else None,
                            correctness_bounds=[correct/n,(correct+n-len(complete))/n] if n else None,
                            communication_edges=sum(len(r['decision']['edges']) for t in complete for r in episodes[t['key']]['trace']))
    training_costs = {}
    for asset in manifest['checkpoints'].values():
        if asset.get('provenance',{}).get('kind') != 'declared_trained' or asset['model'] != manifest['profile']['model']:
            raise ValueError('Live report requires declared trained-policy provenance.')
        training_costs[asset['training_accounting_root']] = asset['training_known_cost_nano_usd']
    accounting = {k:v for k,v in state.items() if k not in {'attempts','responses','latest'}}
    return dict(plan_id=manifest['plan_id'], stage=manifest['stage'], scope=manifest['scope'],
                simulated=False, official_parity=False, benchmark_evidence=bool(episodes), completed=len(episodes), unsafe=unsafe,
                benchmarks=metrics, accounting=accounting, cost_kind='measured_provider_usage_at_frozen_rates',
                training_cost_nano_usd=sum(training_costs.values()), training_costs_by_run=training_costs,
                encoder_setup_cost='local CPU compute; no API tokens; elapsed compute cost not measured',
                checkpoint_identities={h:a['identity'] for h,a in manifest['checkpoints'].items()})
