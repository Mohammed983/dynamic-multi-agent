"""Keyless isolated scoring after code selection commits. Never imports a backend."""
import json
from pathlib import Path
import uuid

from ... import humaneval_data
from ...code_evaluator import ContainerEvaluator, evaluator_source_hash, settings
from . import code
from .plan import digest, ROOT
from .recovery import _load_states, publish
from .schemas import fingerprint, Task

DEFAULT_PREPARED = ROOT / 'data/prepared/humaneval_v2'


def evaluator_task(prepared, task_id, public):
    """Resolve offline test data only here, after a final candidate has committed."""
    prepared = Path(prepared)
    manifest = humaneval_data.check_preparation(prepared)
    if manifest['source_lock_sha256'] != digest(ROOT/'configs/humaneval_sources_v2.yaml'):
        raise ValueError('HumanEval scoring requires the active v2 source/membership lock.')
    found = []
    # Historical 32-task scoring may include the eight now in v2 train. The
    # original question identity and unchanged public scaffold are still checked.
    for split in ('train','validation','test'):
        path = prepared/f'humaneval_{split}_evaluator.jsonl'
        found.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    found = [t for t in found if t['task_id']==task_id]
    if len(found)!=1 or found[0]['prompt'] != public.question:
        raise ValueError('Committed public scaffold does not match the offline HumanEval task identity.')
    # Canonical solutions and other evaluator records never cross even this
    # evaluator boundary. Only the tests needed for isolated scoring are sent.
    task = {k:found[0][k] for k in ('task_id','prompt','test','entry_point')}
    return task, dict(prepared_manifest_sha256=digest(prepared/'manifest.json'),
                      source_lock_sha256=manifest['source_lock_sha256'])


def committed_episode(root, key):
    root = Path(root)
    execution = json.loads((root/'execution.json').read_text())
    if execution.get('schema_version') != 2:
        raise ValueError('Code scoring requires the new committed episode format, never schema-1 journals.')
    directory = root/'episodes'/fingerprint(key)
    first = json.loads((directory/'state_0000.json').read_text())
    states = _load_states(directory,first['binding'])
    state = states[-1]['state']
    if state['phase'] != 'done':
        raise ValueError('Code scoring requires a completed, committed final candidate.')
    result = state['result']
    task = Task.from_dict(result['task'])
    if (task.key != key or task.answer_format != 'code' or result['schema_version'] != 2 or
            result['binding'] != first['binding'] or result['binding'].get('code_adaptation') != code.identity() or
            result['binding']['execution_identity'] != execution['identity'] or
            result['simulated'] is not execution['simulated'] or result['stop_reason'] != 'fixed_horizon'):
        raise ValueError('Committed code candidate identity differs from its execution.')
    from ...method_execution import Ledger
    ledger = Ledger(root,execution['identity'],execution['config'])
    evidence = ledger.inspect()
    slots = result['call_ids']
    expected = {slot for slot in evidence['responses'] if slot.startswith(key+'/round/')}
    if (len(slots)!=len(set(slots)) or set(slots)!=expected or result['logical_calls']!=len(slots) or
            evidence['unknown_usage_attempts'] or evidence['bound_violations'] or evidence['model_errors'] or
            any(a['status']!='response' for a in evidence['attempts'].values())):
        raise ValueError('Code candidate lacks safe committed provider-call evidence.')
    selected = None
    if result['binding']['training']:
        actions = result['decisions'][-1]['actions']
        if len(actions)!=len(result['final_potentials']) or any(a not in (0,1) for a in actions):
            raise ValueError('Invalid committed final participation sample.')
        selected = [i for i,a in enumerate(actions) if a]
    final = code.select(task,[o['answer'] for o in result['trace'][-1]['outputs']],result['final_potentials'],
                        tau=result['binding']['settings']['tau'],selected=selected)
    if final != result['final']:
        raise ValueError('Code candidate differs from the committed public-only selection.')
    return result, task


def score_episode(root, key, task_id, evaluator_config, *, prepared=DEFAULT_PREPARED, evaluator=None):
    """Score exactly one committed continuation. Infrastructure errors remain unknown.

    evaluator injection is for trusted keyless tests; production uses the existing
    immutable-image, network-disabled Docker evaluator. There is no host fallback.
    """
    root = Path(root)
    result, public = committed_episode(root,key)
    isolated, source = evaluator_task(prepared,task_id,public)
    cfg = settings(evaluator_config)
    binding = dict(schema_version=1, key=key, task_id=task_id, result_sha256=fingerprint(result),
                   adaptation=code.identity(), simulated=result['simulated'],
                   evaluator_settings=cfg, evaluator_source_sha256=evaluator_source_hash(), **source)
    path = root/'code_scores'/(fingerprint(key)+'.json')
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('binding') != binding or saved.get('sha256') != fingerprint({k:v for k,v in saved.items() if k!='sha256'}):
            raise ValueError('Cached code score identity changed; preserve evidence.')
        return saved
    prediction = result['final']['prediction']
    if prediction is None:
        evaluation = dict(task_id=task_id,status='no_valid_candidate',passed=False)
    else:
        import hashlib
        expected_program = hashlib.sha256((public.question+prediction).encode()).hexdigest()
        try:
            evaluator = evaluator or ContainerEvaluator(cfg)
        except (OSError,RuntimeError) as exc:
            evaluation = dict(task_id=task_id,program_sha256=expected_program,passed=None,
                              status='infrastructure_error',reason='isolated_evaluator_preflight_failed',
                              category=type(exc).__name__)
        else:
            environment = evaluator.environment
            if (environment['settings'] != cfg or environment['evaluator_source_sha256'] != binding['evaluator_source_sha256']):
                raise ValueError('Isolated evaluator identity differs from the scoring contract.')
            # Evaluate only the committed winner. Cleanup failures propagate so
            # an unresolved container cannot be silently retried or hidden.
            evaluation = evaluator.evaluate(isolated,prediction)
            if evaluation.get('task_id') != task_id or evaluation.get('environment') != environment:
                raise ValueError('Isolated evaluator returned a mismatched task/environment.')
            if evaluation.get('program_sha256') != expected_program:
                raise ValueError('Isolated evaluator returned a mismatched committed program.')
    passed = evaluation.get('passed')
    if passed is not None and type(passed) is not bool:
        raise ValueError('Isolated evaluator returned an invalid correctness state.')
    artifact = dict(binding=binding, correct=passed, evaluation=evaluation,
                    status='scoring_pending' if passed is None else 'scored',
                    benchmark_evidence=not result['simulated'])
    artifact['sha256'] = fingerprint(artifact)
    # Unknown scoring outcomes are retained as attempts, not final failed scores.
    # A later scoring-only retry reuses the exact committed program and calls.
    if passed is None:
        publish(root/'code_scores'/'attempts'/(uuid.uuid4().hex+'.json'),artifact)
    else:
        publish(path,artifact)
    return artifact
